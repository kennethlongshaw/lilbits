"""Hybrid byte LM: every block runs several sequence mixers side by side and sums their outputs, then a SwiGLU.

    x = x + sum_b gain_b * branch_b(norm(x))      branches: gdn, attn, conv, reread (any subset)
    x = x + mlp(norm(x))

- gdn   Gated DeltaNet (mixers/recurrent.py): a fixed-size recurrent state, good at long-range, decaying memory.
- attn  causal softmax attention with RoPE and QK-norm: exact lookup of any earlier byte (a growing KV cache).
- conv  causal depthwise conv (kernel --conv) between two projections: cheap local n-gram features.
- reread  the hidden state projects a query that reads the input bytes again (attention whose keys and values are
        the byte embeddings, not the hidden state), and the result is added back into the hidden state: each block
        can go back to the raw text with what it now knows.

With gate_reread=True the re-read gets a per-byte gate, sigmoid(w . h + b), that scales its output: soft in training
(with a usage penalty, and optionally a target that says where reading again should help), and below
`gate_threshold` at inference the re-read is skipped for that byte (its keys / values, which are just projections
of the byte embedding, are still cached). That is the one learned switch in the model.

Apart from that gate there is no router: every branch runs on every byte, and each has one learned scalar gain per
block (init 1 / the number of branches). Training decides what each branch is used for. `branches=("attn",)` gives a
plain transformer to compare against.

Decode keeps one cache per block (GDN state, attention and reread keys / values, the conv's last kernel-1 inputs),
so a new byte costs one pass over itself.
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from lilbits.layers.ffn import SwiGLU
from lilbits.mixers.recurrent import GatedDeltaNet

BRANCHES = ("gdn", "attn", "conv", "reread")
Linear = partial(nn.Linear, bias=False)


def rope(x: torch.Tensor, pos0: int) -> torch.Tensor:
    """Rotary position embedding on (B, H, T, D) starting at position pos0."""
    D = x.shape[-1]
    inv = 10_000 ** (-torch.arange(0, D, 2, dtype=torch.float32, device=x.device) / D)
    ang = torch.arange(pos0, pos0 + x.shape[2], dtype=torch.float32, device=x.device)[:, None] * inv
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class CachedAttention(nn.Module):
    """Causal attention; queries from x, keys / values from src (default x: self-attention)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.kv, self.o = Linear(d, d), Linear(d, 2 * d), Linear(d, d)
        self.q_norm, self.k_norm = nn.RMSNorm(d // heads), nn.RMSNorm(d // heads)

    def keys_values(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """src (B, T, d) -> normed keys and values (B, H, T, D), before RoPE."""
        B, T, _ = src.shape
        k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in self.kv(src).chunk(2, -1))
        return self.k_norm(k), v

    def forward(
        self, x: torch.Tensor, cache: dict | None = None, src: torch.Tensor | None = None, kv=None
    ) -> torch.Tensor:
        """kv: precomputed (keys, values) from `keys_values` (or a byte table) instead of projecting src."""
        B, T, C = x.shape
        q = self.q_norm(self.q(x).view(B, T, self.h, -1).transpose(1, 2))
        k, v = kv if kv is not None else self.keys_values(x if src is None else src)
        pos0 = 0 if cache is None or cache.get("k") is None else cache["k"].shape[2]
        q, k = rope(q, pos0), rope(k, pos0)
        if cache is not None:
            if pos0:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        if pos0 and T > 1:  # a chunk after a cached prefix: causal within the chunk, full over the prefix
            mask = torch.ones(T, pos0 + T, dtype=torch.bool, device=x.device).tril(pos0)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=pos0 == 0)
        return self.o(y.transpose(1, 2).reshape(B, T, C))


def append_kv(cache: dict, k: torch.Tensor, v: torch.Tensor) -> None:
    """Cache keys (normed, before RoPE) and values without running the query side (a skipped re-read step)."""
    pos0 = 0 if cache.get("k") is None else cache["k"].shape[2]
    k = rope(k, pos0)
    cache["k"] = k if not pos0 else torch.cat([cache["k"], k], 2)
    cache["v"] = v if not pos0 else torch.cat([cache["v"], v], 2)


class ConvBranch(nn.Module):
    """in-projection -> causal depthwise conv -> SiLU -> out-projection."""

    def __init__(self, d: int, kernel: int):
        super().__init__()
        self.kernel = kernel
        self.inp, self.out = Linear(d, d), Linear(d, d)
        self.conv = nn.Conv1d(d, d, kernel, groups=d, bias=False)

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        u = self.inp(x).transpose(1, 2)  # (B, d, T)
        past = None if cache is None else cache.get("conv")
        if past is None:
            past = u.new_zeros(u.shape[0], u.shape[1], self.kernel - 1)
        u = torch.cat([past, u], 2)
        if cache is not None:
            cache["conv"] = u[:, :, -(self.kernel - 1) :]
        return self.out(F.silu(self.conv(u)).transpose(1, 2))


class HybridBlock(nn.Module):
    def __init__(self, d: int, heads: int, branches, conv: int, gate_reread: bool = False):
        super().__init__()
        self.names = tuple(branches)
        self.read_gate = None
        if gate_reread and "reread" in self.names:
            self.read_gate = nn.Linear(d, 1)
            nn.init.zeros_(self.read_gate.weight)
            nn.init.constant_(self.read_gate.bias, 1.0)  # starts open (0.73), the penalty closes what is not needed
        self.gate_threshold = 0.5
        self.last_gate: torch.Tensor | None = None  # (B, T) gate values of the last forward
        mods = {
            "gdn": lambda: GatedDeltaNet(d, heads, Linear, conv_size=1),
            "attn": lambda: CachedAttention(d, heads),
            "conv": lambda: ConvBranch(d, conv),
            "reread": lambda: CachedAttention(d, heads),
        }
        self.branch = nn.ModuleDict({n: mods[n]() for n in self.names})
        self.gain = nn.Parameter(torch.full((len(self.names),), 1.0 / len(self.names)))
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.mlp = SwiGLU(d, int(d * 8 / 3) // 8 * 8, Linear)

    def forward(self, x: torch.Tensor, inp: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        """x: hidden state, inp: the byte embeddings (what reread reads), cache: this block's decode cache."""
        h = self.n1(x)
        y = 0
        for g, name in zip(self.gain, self.names, strict=True):
            c = None if cache is None else cache.setdefault(name, {})
            if name == "gdn":
                out, s = self.branch[name](h, initial_state=None if c is None else c.get("S"), return_state=True)
                if c is not None:
                    c["S"] = s
            elif name == "reread":
                att = self.branch[name]
                kv = None
                if c is not None and "tab" in c:  # decode: keys / values of a byte come from a 256-row table
                    ids = cache["ids"]
                    kv = (c["tab"][0][ids].transpose(1, 2), c["tab"][1][ids].transpose(1, 2))
                if self.read_gate is None:
                    out = att(h, c, src=inp, kv=kv)
                else:
                    gate = torch.sigmoid(self.read_gate(h)).squeeze(-1)  # (B, T)
                    self.last_gate = gate
                    if not self.training:
                        gate = gate * (gate >= self.gate_threshold)
                    if c is not None and x.shape[1] == 1 and not bool((gate > 0).any()):
                        append_kv(c, *(kv or att.keys_values(inp)))  # skipped: cache the byte's key / value only
                        continue
                    out = gate[..., None] * att(h, c, src=inp, kv=kv)
            else:
                out = self.branch[name](h, c)
            y = y + g * out
        x = x + y
        return x + self.mlp(self.n2(x))


class HybridLM(nn.Module):
    def __init__(
        self, d: int = 96, layers: int = 2, branches=BRANCHES, heads: int = 2, conv: int = 4, gate_reread: bool = False
    ):
        super().__init__()
        self.branches = tuple(branches)
        self.gated = gate_reread and "reread" in self.branches
        self.embed = nn.Embedding(256, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(HybridBlock(d, heads, branches, conv, gate_reread) for _ in range(layers))
        self.norm = nn.RMSNorm(d)

    @torch.no_grad()
    def new_cache(self) -> list[dict]:
        """Per-block decode cache. The re-read's keys / values depend only on the byte (RoPE is applied after), so
        each block gets a 256-row table of them and a decode step looks them up instead of projecting."""
        caches: list[dict] = [{} for _ in self.blocks]
        if "reread" in self.branches:
            for c, blk in zip(caches, self.blocks, strict=True):
                k, v = blk.branch["reread"].keys_values(self.embed.weight[None])  # (1, H, 256, D)
                c["reread"] = {"tab": (k[0].transpose(0, 1), v[0].transpose(0, 1))}  # (256, H, D)
        return caches

    def forward(self, x: torch.Tensor, cache: list[dict] | None = None) -> torch.Tensor:
        """x (B, T) bytes -> logits (B, T, 256). With a cache (new_cache), x continues the cached bytes."""
        h = inp = self.embed(x)
        for i, blk in enumerate(self.blocks):
            if cache is not None:
                cache[i]["ids"] = x
            h = blk(h, inp, None if cache is None else cache[i])
        return self.norm(h) @ self.embed.weight.t()

    def gates(self) -> list[torch.Tensor]:
        """Re-read gate values (B, T) per block from the last forward (empty if the re-read is not gated)."""
        return [b.last_gate for b in self.blocks if b.last_gate is not None]

    def loss(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        gate_target: torch.Tensor | None = None,
        gate_l1: float = 0.0,
        gate_weight: float = 1.0,
    ):
        """Next-byte CE over x (B, T+1), averaged over positions where mask (B, T) is set (all if None).
        Gated re-read: gate_l1 x mean gate (a usage cost), and with gate_target (B, T) in {-1, 0, 1} a BCE that
        pushes the gate open where the target is 1 and shut where it is 0 (-1: no target), x gate_weight; the two
        classes are weighted equally."""
        logits = self(x[:, :-1])
        ce = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten(), reduction="none")
        w = torch.ones_like(ce) if mask is None else mask.flatten().to(ce.dtype)
        loss = (ce * w).sum() / w.sum().clamp_min(1)
        info = {"ce": loss.item()}
        gs = self.gates()
        if gs:
            g = torch.stack(gs)  # (blocks, B, T)
            info["gate_mean"] = g.mean().item()
            if gate_l1:
                loss = loss + gate_l1 * g.mean()
            if gate_target is not None:
                # Balanced: the mean over "open" targets and the mean over "shut" targets count equally, so a few
                # answer bytes are not outweighed by the many bytes of the other rows.
                t = gate_target.expand_as(g)
                terms = [
                    F.binary_cross_entropy(g[t == v].clamp(1e-6, 1 - 1e-6), torch.full_like(g[t == v], float(v)))
                    for v in (0, 1)
                    if (t == v).any()
                ]
                if terms:
                    bce = torch.stack(terms).mean()
                    info["gate_bce"] = bce.item()
                    loss = loss + gate_weight * bce
        return loss, info

    def gains(self) -> dict[str, list[float]]:
        """Learned branch gains per block: how much each technique ended up contributing (|gain|)."""
        return {n: [round(abs(float(b.gain[i])), 3) for b in self.blocks] for i, n in enumerate(self.branches)}

    @torch.no_grad()
    def complete(self, prompt: bytes, max_bytes: int = 40) -> str:
        """Greedy answer up to a newline, with the decode cache."""
        cache = self.new_cache()
        logits = self(torch.tensor(list(prompt))[None], cache)
        out = []
        for _ in range(max_bytes):
            nxt = int(logits[0, -1].argmax())
            if nxt == 10:
                break
            out.append(nxt)
            logits = self(torch.tensor([[nxt]]), cache)
        return bytes(out).decode(errors="replace")


__all__ = ["BRANCHES", "HybridLM"]
