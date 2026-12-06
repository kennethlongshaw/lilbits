"""Context-vector cross-attention with GNN-style aggregation, inside SpaceHNet's main network.

Once per patch (the main network's step), between two main GDN blocks:

    read     r_p = norm(h_b)            the byte encoder's output at the patch's boundary byte b (a read of the input)
    context  c_p = silu(W_c [norm(z_p); r_p])          from the read and the main hidden state z_p
    scan     e_pj = sigmoid(q(c_p) . k(h_j) / sqrt(d) + bias)   for every byte j <= b (causal), per head
    message  m_pj = e_pj * v(h_j)                       an edge-gated message from every input byte
    agg      sum:  a_p = sum_j m_pj
             mean: a_p = sum_j m_pj / (b + 1)            (GNN sum / mean aggregation, not a softmax)
             softmax: a_p = sum_j softmax_j(score) v_j   (plain cross-attention, a reference)
    update   z_p <- z_p + W_o a_p                       (W_o starts at zero: the block starts as the identity)

The gate is a sigmoid per edge, so weights do not compete across bytes (as in a GNN conv); sum keeps the count, mean
divides it out. Keys and values come from the per-byte encoder output, so decode keeps a cache of (k, v) per byte:
the block's state grows with the context, unlike the GDN states. Its MACs per byte grow with the context too, but
only patch steps pay them (about 1 in 5.9 bytes).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from lilbits.models.space_hnet import SpaceHNet, SpaceHNetConfig, _run


@dataclass
class ContextAggConfig(SpaceHNetConfig):
    agg: str = "mean"  # sum | mean | softmax
    agg_at: int = 2  # the block runs after this many main GDN blocks
    agg_heads: int = 4
    agg_dim: int = 64  # total q / k / v width over all heads
    gate_bias: float = -2.0  # initial sigmoid gate bias (sum: sets the starting message mass)


class ContextAgg(nn.Module):
    def __init__(self, d_main: int, d_outer: int, heads: int, dim: int, agg: str, gate_bias: float):
        super().__init__()
        if agg not in ("sum", "mean", "softmax"):
            raise ValueError(f"agg must be sum, mean or softmax, not {agg!r}")
        assert dim % heads == 0
        self.agg, self.H, self.D = agg, heads, dim // heads
        lin = lambda i, o: nn.Linear(i, o, bias=False)
        self.n_z, self.n_r, self.n_kv = nn.RMSNorm(d_main), nn.RMSNorm(d_outer), nn.RMSNorm(d_outer)
        self.ctx = lin(d_main + d_outer, d_main)
        self.q = lin(d_main, dim)
        self.kv = lin(d_outer, 2 * dim)
        self.bias = nn.Parameter(torch.full((heads,), gate_bias))
        self.o = lin(dim, d_main)
        nn.init.zeros_(self.o.weight)

    def keys_values(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, T, d_outer) byte encoder outputs -> k, v: (B, H, T, D)."""
        B, T, _ = h.shape
        k, v = self.kv(self.n_kv(h)).view(B, T, 2, self.H, self.D).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, z: torch.Tensor, r: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor):
        """z: (B, P, d_main) main state per patch; r: (B, P, d_outer) encoder output at each patch's boundary byte;
        k, v: (B, H, T, D) per input byte; pos: (B, P) each patch's boundary byte (it sees bytes <= pos)."""
        B, P, _ = z.shape
        T = k.shape[2]
        c = F.silu(self.ctx(torch.cat([self.n_z(z), self.n_r(r)], -1)))
        q = self.q(c).view(B, P, self.H, self.D).transpose(1, 2)  # (B, H, P, D)
        s = q @ k.transpose(-1, -2) * self.D**-0.5  # (B, H, P, T)
        mask = torch.arange(T, device=z.device) <= pos[:, None, :, None]  # (B, 1, P, T)
        if self.agg == "softmax":
            w = s.masked_fill(~mask, float("-inf")).softmax(-1)
        else:
            w = torch.sigmoid(s + self.bias[:, None, None]) * mask
            if self.agg == "mean":
                w = w / (pos + 1).to(w.dtype)[:, None, :, None]
        a = (w @ v).transpose(1, 2).reshape(B, P, self.H * self.D)
        return z + self.o(a)

    def macs_per_patch(self, context: int) -> int:
        """Score and aggregate MACs for one patch query over `context` bytes (the linears are counted elsewhere)."""
        return 2 * context * self.H * self.D


class ContextAggHNet(SpaceHNet):
    """SpaceHNet with one ContextAgg block in the main network (after `agg_at` main blocks)."""

    def __init__(self, cfg: ContextAggConfig):
        if cfg.main_loops != 1:
            raise ValueError("ContextAggHNet runs the main network once per patch")
        super().__init__(cfg)
        self.agg = ContextAgg(cfg.d_main, cfg.d_outer, cfg.agg_heads, cfg.agg_dim, cfg.agg, cfg.gate_bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, T = x.shape
        cfg = self.cfg
        h, _ = _run(self.encoder, self.embed(x), None)
        b = self.boundaries(x)
        pid = b.long().cumsum(1) - 1
        q = max(16, T // 16)
        n = -(-(int(pid.max()) + 1) // q) * q
        slot = torch.where(b, pid, torch.full_like(pid, n))
        hb = h.new_zeros(B, n + 1, h.shape[-1]).scatter(1, slot[..., None].expand_as(h), h)[:, :n]
        # each patch's boundary byte; padding patches see every byte (they never reach real patches)
        ar = torch.arange(T, device=x.device).expand(B, T)
        pos = torch.full((B, n + 1), T - 1, device=x.device, dtype=torch.long).scatter(1, slot, ar)[:, :n]
        z = self.up(self.n_up(hb))
        z, _ = _run(self.main[: cfg.agg_at], z, None)
        k, v = self.agg.keys_values(h)
        z = self.agg(z, hb, k, v, pos)
        z, _ = _run(self.main[cfg.agg_at :], z, None)
        zd = self.down(self.n_down(z))
        y = zd.gather(1, pid[..., None].expand(B, T, zd.shape[-1])) + self.residual(h)
        y, _ = _run(self.decoder, y, None)
        logits = self.norm(y) @ self.embed.weight.t()
        return logits, {"bytes_per_patch": b.numel() / b.sum().item()}

    def macs_per_byte(self, bytes_per_patch: float, context: int = 256) -> float:
        """Linear MACs per byte (the block's q / ctx / o per patch, its k / v per byte) plus the scan at an average
        context of context / 2 bytes (a window of `context` bytes from its start)."""
        lin = lambda m: sum(x.in_features * x.out_features for x in m.modules() if isinstance(x, nn.Linear))
        a = self.agg
        per_patch = lin(a.ctx) + lin(a.q) + lin(a.o) + a.macs_per_patch(context // 2)
        return super().macs_per_byte(bytes_per_patch) + lin(a.kv) + per_patch / bytes_per_patch


class ContextAggStream:
    """Batch-1 streaming decode for ContextAggHNet (conv_size 1): GDN states plus a growing (k, v) cache per byte."""

    def __init__(self, model: ContextAggHNet):
        from lilbits.models.space_hnet import SpaceHNetStream

        self.base = SpaceHNetStream(model)  # reuses its boundary rule and checks
        self.m = model
        self.enc = self.main_a = self.main_b = self.dec = None
        self.k: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []
        self.zd: torch.Tensor | None = None
        self.n = 0

    def cache_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    @torch.no_grad()
    def feed(self, byte: int) -> torch.Tensor:
        m, cfg = self.m, self.m.cfg
        h, self.enc = _run(m.encoder, m.embed(torch.tensor([[byte]])), self.enc)
        k, v = m.agg.keys_values(h)
        self.k.append(k)
        self.v.append(v)
        if self.base._is_boundary(byte):
            self.base.run = 0
            z, self.main_a = _run(m.main[: cfg.agg_at], m.up(m.n_up(h)), self.main_a)
            K, V = torch.cat(self.k, 2), torch.cat(self.v, 2)
            z = m.agg(z, h, K, V, torch.tensor([[self.n]]))
            z, self.main_b = _run(m.main[cfg.agg_at :], z, self.main_b)
            self.zd = m.down(m.n_down(z))
        else:
            self.base.run += 1
        y, self.dec = _run(m.decoder, self.zd + m.residual(h), self.dec)
        self.n += 1
        return (m.norm(y) @ m.embed.weight.t())[0, 0]
