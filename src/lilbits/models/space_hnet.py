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

from lilbits.layers.ffn import SwiGLU
from lilbits.mixers.grassmann import GrassmannMixer
from lilbits.models.byte_latent import cap_patches, spacelike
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
    # main network mixer: "gdn", or "grassmann" (mixers/grassmann.py: Plücker features of (z_{p-D}, z_p) over patch
    # offsets D, so offset 16 reaches ~16 words back; per-offset projections, see results/grassmann)
    main_mixer: str = "gdn"
    main_rank: int = 10
    main_offsets: tuple[int, ...] = (1, 2, 4, 8, 12, 16)
    main_per_offset: bool = True
    # encoder / decoder mixer (per byte): "gdn" or "grassmann" (byte offsets; per-offset projections)
    outer_mixer: str = "gdn"
    outer_rank: int = 8
    outer_offsets: tuple[int, ...] = (1, 2, 4, 8, 12, 16)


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


class GrassmannBlock(nn.Module):
    """Pre-norm residual block like StatefulBlock, Grassmann mixing instead of GDN: h + (mix(x) - x) with
    x = RMSNorm(h) (the gate's update), then h + SwiGLU(RMSNorm(h)). State: the mixer's fixed z history."""

    def __init__(self, d: int, rank: int, offsets, per_offset: bool, mlp_hidden: int | None = None):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.mixer = GrassmannMixer(d, rank, tuple(offsets), per_offset=per_offset)
        self.mlp = SwiGLU(d, mlp_hidden or int(d * 8 / 3) // 8 * 8, lambda i, o: nn.Linear(i, o, bias=False))

    def forward(self, x: torch.Tensor, state=None):
        n = self.n1(x)
        m, state = self.mixer(n, state, return_state=True)
        x = x + m - n
        return x + self.mlp(self.n2(x)), state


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
        self.encoder = self._outer_stack(cfg.n_enc)
        self.n_up = nn.RMSNorm(do)
        self.up = nn.Linear(do, dm, bias=False)
        if cfg.main_mixer == "grassmann":
            self.main = nn.ModuleList(
                GrassmannBlock(dm, cfg.main_rank, cfg.main_offsets, cfg.main_per_offset, cfg.main_mlp or None)
                for _ in range(cfg.n_main)
            )
        elif cfg.main_mixer == "gdn":
            self.main = _gdn_stack(cfg.n_main, dm, cfg.heads_main, cfg.conv_size, cfg.main_mlp or None)
        else:
            raise ValueError(f"main_mixer must be gdn or grassmann, not {cfg.main_mixer!r}")
        self.n_down = nn.RMSNorm(dm)
        self.down = nn.Linear(dm, do, bias=False)
        self.residual = nn.Linear(do, do, bias=False)
        self.decoder = self._outer_stack(cfg.n_dec)
        self.norm = nn.RMSNorm(do)

    def _outer_stack(self, n: int) -> nn.ModuleList:
        cfg = self.cfg
        if cfg.outer_mixer == "grassmann":
            return nn.ModuleList(GrassmannBlock(cfg.d_outer, cfg.outer_rank, cfg.outer_offsets, True) for _ in range(n))
        if cfg.outer_mixer != "gdn":
            raise ValueError(f"outer_mixer must be gdn or grassmann, not {cfg.outer_mixer!r}")
        return _gdn_stack(n, cfg.d_outer, cfg.heads_outer, cfg.conv_size)

    def boundaries(self, x: torch.Tensor) -> torch.Tensor:
        return boundaries(x, self.cfg.align, self.cfg.max_patch)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """(B, T) bytes -> next-byte logits (B, T, 256), stats."""
        B, T = x.shape
        h, _ = _run(self.encoder, self.embed(x), None)
        b = self.boundaries(x)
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
        y = zd.gather(1, pid[..., None].expand(B, T, zd.shape[-1])) + self.residual(h)
        y, _ = _run(self.decoder, y, None)
        logits = self.norm(y) @ self.embed.weight.t()
        return logits, {"bytes_per_patch": b.numel() / b.sum().item()}

    def loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """x: (B, T+1) bytes -> mean next-byte CE (nats)."""
        logits, st = self(x[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten()), st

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
