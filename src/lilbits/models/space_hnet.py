"""SpaceHNet: a two-level byte LM for CPUs. H-Net's encoder / main / decoder hierarchy, SpaceByte's patch rule,
Gated DeltaNet everywhere (fixed-size state, no KV cache).

    bytes -> embed (d_outer, tied head) -> ENCODER: n_enc GDN blocks, every byte
          -> at each patch boundary: up(norm(h)) -> MAIN: n_main GDN blocks (d_main), one step per patch
          -> every byte: y = down(norm(z of the byte's patch)) + residual(h)
          -> DECODER: n_dec GDN blocks, every byte -> RMSNorm -> next-byte logits

Patch boundaries come from a fixed rule on the bytes (no router, no ratio loss, no patcher model), so decode knows
whether a byte opens a patch as soon as it has the byte:

    align="end"    the main step runs on the first space-like byte after a word: the step has seen the whole word,
                   and its output is used from that byte on, so the next word's first byte is predicted from it
    align="start"  SpaceByte / example 07: a patch starts right after that byte (on the next word's first byte)

Space-like = not an ASCII letter / digit and not a UTF-8 continuation byte (SpaceByte). Long runs are cut every
max_patch bytes. With ~5-6 bytes per patch on English the main network's weights are read once per word, while the
narrow encoder and decoder run per byte.

`SpaceHNetStream` decodes batch 1, one byte per call, carrying every GDN state; it matches the parallel forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from lilbits.models.byte_latent import DynamicChunker, cap_patches, spacelike
from lilbits.models.decision import StatefulBlock


@dataclass
class SpaceHNetConfig:
    d_outer: int = 128
    d_main: int = 256
    heads_outer: int = 4
    heads_main: int = 4
    n_enc: int = 2
    n_main: int = 6
    n_dec: int = 2
    align: str = "end"  # end | start
    max_patch: int = 16
    conv_size: int = 1  # causal depthwise conv width on every GDN block's q / k / v (1: a per-channel scale)
    # main_loops > 1: the main network runs this many times per patch with shared weights, each pass on the previous
    # pass's output plus the patch input (input injection) and with its own GDN states: hidden-state "thinking" in
    # depth at main_loops x the main network's (per-patch, so ~1/5.9 per byte) cost. Torch only (the Rust engine runs
    # one pass).
    main_loops: int = 1
    main_mlp: int = 0  # the main network's SwiGLU hidden width (0: 8/3 x d_main, rounded to 8)
    # patching="learned": H-Net's dynamic chunking instead of the space rule (torch only; the Rust engine and
    # SpaceHNetStream need patching="space"). A router on the encoder output, p_t = (1 - cos(W_q h_t, W_k h_{t-1})) / 2,
    # boundary where p_t >= 0.5 (still cut every max_patch bytes), H-Net's ratio loss pulling the boundary rate to
    # 1 / target_ratio, and the main network's outputs EMA-smoothed with p over patches and scaled by the boundary
    # confidence (straight-through), so the router gets gradient from the next-byte loss.
    patching: str = "space"  # space | learned
    target_ratio: float = 5.9  # bytes per patch the ratio loss aims for (the space rule gives ~5.9 on English)
    ratio_weight: float = 0.03


def boundaries(x: torch.Tensor, align: str = "end", max_patch: int | None = 16) -> torch.Tensor:
    """(B, T) bytes -> (B, T) bool: True where the main network takes a step. Position 0 always does.
    Depends only on x_{<=t}, so a streaming decoder can decide it on the byte it was just given."""
    sp = spacelike(x)
    b = torch.zeros_like(sp)
    if align == "end":  # first space-like byte after a non-space-like one
        b[:, 1:] = sp[:, 1:] & ~sp[:, :-1]
    elif align == "start":  # the byte after that one
        b[:, 1:] = sp[:, :-1]
        b[:, 2:] &= ~sp[:, :-2]
    else:
        raise ValueError(f"align must be end or start, not {align!r}")
    b[:, 0] = True
    return cap_patches(b, max_patch)


def _gdn_stack(n: int, d: int, heads: int, conv_size: int = 1, mlp_hidden: int | None = None) -> nn.ModuleList:
    lin = lambda i, o: nn.Linear(i, o, bias=False)
    return nn.ModuleList(StatefulBlock(d, heads, lin, "gdn", conv_size=conv_size, mlp_hidden=mlp_hidden)
                         for _ in range(n))  # fmt: skip


def ema_scan(z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """out_c = p_c z_c + (1 - p_c) out_{c-1} along dim 1, as a log2(n)-step parallel scan (no Python loop over
    patches). z (B, n, d), p (B, n); fp32 inside."""
    dt, n = z.dtype, z.shape[1]
    a, u = (1 - p).float()[..., None], p.float()[..., None] * z.float()
    s = 1
    while s < n:  # element c covers (c - 2s, c] after this step: compose with the element s back
        u = torch.cat([u[:, :s], u[:, s:] + a[:, s:] * u[:, :-s]], 1)
        a = torch.cat([a[:, :s], a[:, s:] * a[:, :-s]], 1)
        s *= 2
    return u.to(dt)


def _run(blocks: nn.ModuleList, x: torch.Tensor, states: list | None):
    states = states or [None] * len(blocks)
    new = []
    for blk, s in zip(blocks, states, strict=True):
        x, s = blk(x, s)
        new.append(s)
    return x, new


class SpaceHNet(nn.Module):
    def __init__(self, cfg: SpaceHNetConfig):
        super().__init__()
        self.cfg = cfg
        do, dm = cfg.d_outer, cfg.d_main
        self.embed = nn.Embedding(256, do)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.encoder = _gdn_stack(cfg.n_enc, do, cfg.heads_outer, cfg.conv_size)
        self.n_up = nn.RMSNorm(do)
        self.up = nn.Linear(do, dm, bias=False)
        self.main = _gdn_stack(cfg.n_main, dm, cfg.heads_main, cfg.conv_size, cfg.main_mlp or None)
        self.n_down = nn.RMSNorm(dm)
        self.down = nn.Linear(dm, do, bias=False)
        self.residual = nn.Linear(do, do, bias=False)
        self.decoder = _gdn_stack(cfg.n_dec, do, cfg.heads_outer, cfg.conv_size)
        self.norm = nn.RMSNorm(do)
        if cfg.patching not in ("space", "learned"):
            raise ValueError(f"patching must be space or learned, not {cfg.patching!r}")
        self.router = DynamicChunker(do) if cfg.patching == "learned" else None

    def boundaries(self, x: torch.Tensor) -> torch.Tensor:
        return boundaries(x, self.cfg.align, self.cfg.max_patch)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """(B, T) bytes -> next-byte logits (B, T, 256), stats."""
        B, T = x.shape
        h, _ = _run(self.encoder, self.embed(x), None)
        if self.router is None:
            b, p = self.boundaries(x), None
        else:
            p, b = self.router.route(h.float())
            b = cap_patches(b, self.cfg.max_patch)
        pid = b.long().cumsum(1) - 1  # patch index of every byte
        # patch count rounded up to a multiple of max(16, T / 16): the extra patches are zeros after every row's real
        # patches (the causal main network never lets them reach real ones), and torch.compile sees ~3 shapes per
        # window length, not one per count
        q = max(16, T // 16)
        n = -(-(int(pid.max()) + 1) // q) * q
        # gather each row's boundary positions into (B, n, d_outer); rows with fewer patches are zero-padded at the
        # end (causal main network: padding after a row's last patch never reaches its real patches)
        slot = torch.where(b, pid, torch.full_like(pid, n))
        hb = h.new_zeros(B, n + 1, h.shape[-1]).scatter(1, slot[..., None].expand_as(h), h)[:, :n]
        u = self.up(self.n_up(hb))
        z, _ = _run(self.main, u, None)
        for _ in range(self.cfg.main_loops - 1):
            z, _ = _run(self.main, z + u, None)
        zd = self.down(self.n_down(z))
        st = {"bytes_per_patch": b.numel() / b.sum().item()}
        if p is not None:  # smooth over patches with each patch's boundary prob (padding patches: p 0, after the real)
            pc = p.new_zeros(B, n + 1).scatter(1, slot, p)[:, :n]
            zd = ema_scan(zd, pc)
        y = zd.gather(1, pid[..., None].expand(B, T, zd.shape[-1]))
        if p is not None:
            conf = torch.where(b, p, 1 - p)
            y = y * (conf + (1 - conf).detach()).to(y.dtype)[..., None]  # forward 1, gradient of the confidence
            st["ratio_loss"] = DynamicChunker.ratio_loss(p, b, self.cfg.target_ratio)
        y, _ = _run(self.decoder, y + self.residual(h), None)
        logits = self.norm(y) @ self.embed.weight.t()
        return logits, st

    def loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """x: (B, T+1) bytes -> mean next-byte CE (nats)."""
        logits, st = self(x[:, :-1])
        ce = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        if "ratio_loss" in st:  # adds the ratio loss's gradient, not its value: the returned loss stays pure CE
            r = st["ratio_loss"]
            ce = ce + self.cfg.ratio_weight * (r - r.detach())
        return ce, st

    def macs_per_byte(self, bytes_per_patch: float) -> float:
        """Linear-layer multiply-adds per generated byte (embedding lookup excluded, tied head included)."""

        def lin(mods) -> int:
            return sum(m.in_features * m.out_features for m in mods.modules() if isinstance(m, nn.Linear))

        outer = lin(self.encoder) + lin(self.decoder) + lin(self.residual) + 256 * self.cfg.d_outer
        patch = lin(self.main) * self.cfg.main_loops + lin(self.up) + lin(self.down)
        return outer + patch / bytes_per_patch


def plain_macs_per_byte(model: nn.Module) -> int:
    """LeanLM (no draft heads): every linear once per byte, plus the tied head."""
    lin = sum(m.in_features * m.out_features for m in model.blocks.modules() if isinstance(m, nn.Linear))
    return lin + 256 * model.embed.embedding_dim


class SpaceHNetStream:
    """Batch-1 streaming decode: `feed(byte)` -> next-byte logits (256,). The main network steps only on patch
    boundaries, decided from the bytes seen so far (the same rule as training)."""

    def __init__(self, model: SpaceHNet):
        if model.cfg.patching != "space":
            raise ValueError("SpaceHNetStream decodes the space rule only: use patching='space'")
        if model.cfg.main_loops > 1:
            raise ValueError("SpaceHNetStream runs the main network once per patch: use main_loops=1")
        if model.cfg.conv_size > 1:
            raise ValueError("SpaceHNetStream carries no conv history: use conv_size=1, or the Rust engine (FusedHNet)")
        self.m = model
        self.enc = self.main = self.dec = None
        self.zd: torch.Tensor | None = None
        self.prev_sp: bool | None = None  # was the previous byte space-like
        self.prev2_sp: bool | None = None
        self.run = 0  # bytes since the last boundary
        self.main_steps = self.bytes = 0

    def _is_boundary(self, byte: int) -> bool:
        sp = bool(spacelike(torch.tensor([byte])).item())
        if self.prev_sp is None:
            b = True
        elif self.m.cfg.align == "end":
            b = sp and not self.prev_sp
        else:
            b = bool(self.prev_sp) and not bool(self.prev2_sp)
        if not b and self.m.cfg.max_patch and self.run + 1 >= self.m.cfg.max_patch:
            b = True  # cap_patches: forced start every max_patch bytes after a natural one
        self.prev2_sp, self.prev_sp = self.prev_sp, sp
        return b

    @torch.no_grad()
    def feed(self, byte: int) -> torch.Tensor:
        m = self.m
        x = torch.tensor([[byte]])
        h, self.enc = _run(m.encoder, m.embed(x), self.enc)
        if self._is_boundary(byte):
            self.run = 0
            z, self.main = _run(m.main, m.up(m.n_up(h)), self.main)
            self.zd = m.down(m.n_down(z))
            self.main_steps += 1
        else:
            self.run += 1
        assert self.zd is not None
        y, self.dec = _run(m.decoder, self.zd + m.residual(h), self.dec)
        self.bytes += 1
        return (m.norm(y) @ m.embed.weight.t())[0, 0]
