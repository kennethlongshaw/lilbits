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
import torch.utils.checkpoint
import torch.nn.functional as F
from torch import nn

from lilbits.layers.ffn import SwiGLU
from lilbits.mixers.grassmann import GrassmannMixer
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
    # recall_heads > 0: main block recall_layer (from 0; negative counts from the end) uses this many GDN heads
    # instead of heads_main, i.e. larger heads and a larger state (d_main^2 / recall_heads) for associative recall.
    # Torch only (the Rust engine assumes one head count per stack).
    recall_heads: int = 0
    recall_layer: int = -1
    # patch_attn > 0: a causal softmax attention layer over patches (this many heads, no position encoding, output
    # projection zero-initialized so it starts as the identity) inserted into the main stack before block
    # patch_attn_pos: an exact path back to every earlier word. Torch only.
    patch_attn: int = 0
    patch_attn_pos: int = 4
    # patching="learned": H-Net's dynamic chunking instead of the space rule (torch only; the Rust engine and
    # SpaceHNetStream need patching="space"). A router on the encoder output, p_t = (1 - cos(W_q h_t, W_k h_{t-1})) / 2,
    # boundary where p_t >= 0.5 (still cut every max_patch bytes), H-Net's ratio loss pulling the boundary rate to
    # 1 / target_ratio, and the main network's outputs EMA-smoothed with p over patches and scaled by the boundary
    # confidence (straight-through), so the router gets gradient from the next-byte loss.
    # inner_layers > 0: a 2-stage hierarchy. The main network becomes an H-Net level of its own over the patches:
    # n_main GDN blocks (d_main) as its encoder, a learned router (H-Net dynamic chunking, ratio loss towards
    # inner_ratio patches per chunk, EMA smoothing, STE confidence) merging patches into chunks, inner_layers GDN
    # blocks (d_inner) once per chunk, then n_main_dec blocks (d_main) as its decoder. Torch only.
    inner_layers: int = 0
    d_inner: int = 512
    heads_inner: int = 8
    n_main_dec: int = 2
    inner_ratio: float = 3.0
    inner_ratio_weight: float = 0.3
    inner_mixer: str = "gdn"  # gdn | grassmann (offsets over chunks; per-offset projections)
    inner_rank: int = 10
    chunk_skip: bool = True  # False: no linear skip from the word encoder around the inner network (words get only
    # their chunk's output, so the chunks carry everything; the byte-level skip stays)
    # patch_pool: the main network's input at a patch start also gets W_pool mean(encoder states of the previous
    # patch) (all before the boundary byte, so causal; W_pool zero-init: starts as the plain model). Torch only.
    patch_pool: bool = False
    # mtp > 0: training-only heads predicting bytes t+2 .. t+1+mtp from the decoder output (RMSNorm(W_k y) through the
    # tied embedding), loss weight mtp_weight; their gradient is added, the returned loss stays next-byte CE
    mtp: int = 0
    mtp_weight: float = 0.3
    # think: latent reasoning in the main network. At the patch holding each row's first think_marker byte (the
    # ASSISTANT byte of a chat), the main network takes `think_k` extra steps (set on the model, 0 = off) whose
    # inputs are its own previous outputs, W_think(RMSNorm(z)) + e_think, before the next real patch. Bytes from the
    # marker on read the last thought until the next real patch, so the answer is decoded after thinking. No byte is
    # emitted for a thought; `decode_thought` can render one through the byte decoder. Torch only.
    think: bool = False
    think_marker: int = 2
    # main_delay = d > 0: the bytes of patch p read the main output of patch p - d (patches 0 .. d-1 read a learned
    # start vector). The main step for patch p then has the whole of patch p's bytes to run in, alongside them on other
    # cores: decode latency ~ max(per-byte work, main step) instead of their sum.
    main_delay: int = 0
    patching: str = "space"  # space | learned
    target_ratio: float = 5.9  # bytes per patch the ratio loss aims for (the space rule gives ~5.9 on English)
    ratio_weight: float = 0.03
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


def _pad_len(n: int, T: int) -> int:
    q = max(16, T // 16)
    return -(-n // q) * q


class ChunkLevel(nn.Module):
    """One learned H-Net level over a (B, n, d) sequence: router on the input, merge each chunk into its first
    position, inner blocks (d_inner) once per chunk, EMA-smoothed outputs copied back over the chunk (STE confidence),
    added to the input. `valid` (B, n) marks real positions (padding after them gets no boundaries)."""

    def __init__(self, d: int, d_inner: int, heads: int, n_inner: int, conv_size: int, target: float,
                 skip: bool = True, inner: nn.ModuleList | None = None):
        super().__init__()
        self.router = DynamicChunker(d)
        self.n_up, self.up = nn.RMSNorm(d), nn.Linear(d, d_inner, bias=False)
        self.inner = inner if inner is not None else _gdn_stack(n_inner, d_inner, heads, conv_size)
        self.n_down, self.down = nn.RMSNorm(d_inner), nn.Linear(d_inner, d, bias=False)
        self.residual = nn.Linear(d, d, bias=False) if skip else None
        self.target = target

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, n, _ = h.shape
        p, b = self.router.route(h.float())
        b = b & valid
        cid = b.long().cumsum(1) - 1
        m = _pad_len(int(cid.max()) + 1, n)
        slot = torch.where(b, cid, torch.full_like(cid, m))
        hc = h.new_zeros(B, m + 1, h.shape[-1]).scatter(1, slot[..., None].expand_as(h), h)[:, :m]
        z, _ = _run(self.inner, self.up(self.n_up(hc)), None)
        zd = ema_scan(self.down(self.n_down(z)), p.new_zeros(B, m + 1).scatter(1, slot, p)[:, :m])
        y = zd.gather(1, cid[..., None].expand(B, n, zd.shape[-1]))
        conf = torch.where(b, p, 1 - p)
        y = y * (conf + (1 - conf).detach()).to(y.dtype)[..., None]
        v = valid.float()
        Fr, G, N = (b.float() * v).sum() / v.sum(), (p * v).sum() / v.sum(), self.target
        ratio = N / (N - 1) * ((N - 1) * Fr * G + (1 - Fr) * (1 - G))
        return (y if self.residual is None else y + self.residual(h)), {"ratio_loss": ratio, "patches_per_chunk": (v.sum() / b.sum()).item()}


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


class PatchAttention(nn.Module):
    """Pre-norm causal multi-head softmax attention over the patch sequence, residual. State: (keys, values) of the
    earlier patches, (B, H, P, dh) each (None: nothing earlier)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        assert d % heads == 0
        self.h, self.n = heads, nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.o.weight)

    def forward(self, x: torch.Tensor, state=None):
        B, T, C = x.shape
        q, k, v = self.qkv(self.n(x)).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        if state is not None and state[0] is not None:
            k, v = torch.cat([state[0].to(k.dtype), k], 2), torch.cat([state[1].to(v.dtype), v], 2)
        p0 = k.shape[2] - T
        if p0 == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask = torch.arange(T, device=x.device)[:, None] + p0 >= torch.arange(p0 + T, device=x.device)[None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x + self.o(y.transpose(1, 2).reshape(B, T, C)), (k, v)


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
            if cfg.patch_attn:
                self.main.insert(cfg.patch_attn_pos, PatchAttention(dm, cfg.patch_attn))
            if cfg.recall_heads:
                lin = lambda i, o: nn.Linear(i, o, bias=False)
                self.main[cfg.recall_layer] = StatefulBlock(dm, cfg.recall_heads, lin, "gdn", conv_size=cfg.conv_size,
                                                            mlp_hidden=cfg.main_mlp or None)  # fmt: skip
        else:
            raise ValueError(f"main_mixer must be gdn or grassmann, not {cfg.main_mixer!r}")
        self.n_down = nn.RMSNorm(dm)
        self.down = nn.Linear(dm, do, bias=False)
        self.residual = nn.Linear(do, do, bias=False)
        self.decoder = self._outer_stack(cfg.n_dec)
        self.norm = nn.RMSNorm(do)
        if cfg.patching not in ("space", "learned"):
            raise ValueError(f"patching must be space or learned, not {cfg.patching!r}")
        self.router = DynamicChunker(do) if cfg.patching == "learned" else None
        self.level2 = None
        if cfg.inner_layers:
            inner = None
            if cfg.inner_mixer == "grassmann":
                inner = nn.ModuleList(GrassmannBlock(cfg.d_inner, cfg.inner_rank, cfg.main_offsets, True)
                                      for _ in range(cfg.inner_layers))  # fmt: skip
            elif cfg.inner_mixer != "gdn":
                raise ValueError(f"inner_mixer must be gdn or grassmann, not {cfg.inner_mixer!r}")
            self.level2 = ChunkLevel(dm, cfg.d_inner, cfg.heads_inner, cfg.inner_layers, cfg.conv_size, cfg.inner_ratio,
                                     cfg.chunk_skip, inner)
            if cfg.main_mixer == "grassmann":  # the word decoder mixes like the word encoder
                self.main_dec = nn.ModuleList(GrassmannBlock(dm, cfg.main_rank, cfg.main_offsets, cfg.main_per_offset,
                                                            cfg.main_mlp or None)
                                              for _ in range(cfg.n_main_dec))  # fmt: skip
            else:
                self.main_dec = _gdn_stack(cfg.n_main_dec, dm, cfg.heads_main, cfg.conv_size, cfg.main_mlp or None)
        self._extras()

    def _extras(self) -> None:
        cfg, do = self.cfg, self.cfg.d_outer
        self.delay_start = nn.Parameter(torch.zeros(do)) if cfg.main_delay else None
        self.think_k = 0
        self.think_pos = None  # (B,) byte positions to think after instead of the first think_marker (T = none)
        self.think_frac = None  # pretraining: every row thinks after patch int(n * think_frac) (compile-friendly)
        if cfg.think and (cfg.patching != "space" or cfg.inner_layers or cfg.main_loops > 1):
            raise ValueError("think needs patching='space', no inner level and main_loops=1")
        if cfg.think:
            dm = cfg.d_main
            self.n_think = nn.RMSNorm(dm)
            self.think_proj = nn.Linear(dm, dm, bias=False)
            self.think_emb = nn.Parameter(torch.randn(dm) * 0.02)
            self.halt = nn.Linear(dm, 1)  # p(stop after this thought)
        self.pool = None
        if cfg.patch_pool:
            self.pool = nn.Linear(do, do, bias=False)
            nn.init.zeros_(self.pool.weight)
        self.mtp_heads = None
        if cfg.mtp:
            self.mtp_heads = nn.ModuleList(nn.Sequential(nn.Linear(do, do, bias=False), nn.RMSNorm(do))
                                           for _ in range(cfg.mtp))  # fmt: skip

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
        if self.pool is not None:  # + W_pool mean of the previous patch's encoder states (all before this boundary)
            idx = pid[..., None].expand_as(h)
            tot = h.new_zeros(B, n, h.shape[-1]).scatter_add(1, idx, h)
            cnt = h.new_zeros(B, n, 1).scatter_add(1, pid[..., None], torch.ones_like(h[..., :1]))
            mean = tot / cnt.clamp_min(1)
            hb = hb + self.pool(F.pad(mean, (0, 0, 1, 0))[:, :n])
        u = self.up(self.n_up(hb))
        Kv = self.think_k if self.cfg.think else 0  # int, or a (B,) tensor of per-row thought counts
        K = (int(Kv.max()) if B else 0) if torch.is_tensor(Kv) else int(Kv)  # an int needs no device sync
        Kv = Kv.to(x.device) if torch.is_tensor(Kv) else torch.full((B,), K, device=x.device)
        think_at = None
        if K:  # insert Kv[b] thought steps after the marker's patch P (rows without a marker: after every patch)
            ar = torch.arange(T, device=x.device)
            P_int = None
            if getattr(self, "think_frac", None) is not None:  # pretraining: every row thinks after patch n * frac
                P_int = min(n - 1, int(n * self.think_frac))  # static shapes (n is bucketed), so it compiles
                P = torch.full((B,), P_int, device=x.device)
                m_pos = (pid >= P_int).float().argmax(1)  # the first byte of patch P reads the last thought
                has = torch.ones(B, dtype=torch.bool, device=x.device)
            elif getattr(self, "think_pos", None) is not None:  # explicit thought points: byte positions
                m_pos = self.think_pos.to(x.device).clamp_max(T)
                has = m_pos < T
            else:
                has = (x == self.cfg.think_marker).any(1)
                m_pos = torch.where(has, torch.where(x == self.cfg.think_marker, ar, T).amin(1), T)  # (B,)
            if P_int is None:
                P = torch.where(has, pid.gather(1, m_pos.clamp_max(T - 1)[:, None])[:, 0], n - 1)  # (B,)
            Pc, Kc = P[:, None], Kv[:, None]
            if self.cfg.main_mixer == "gdn":  # stateful: prompt once, one step per thought, then the answer patches
                z, thoughts = self._think_stateful(u, P, Kv, K, n, P_int)
            else:  # reference path: rerun the main stack over the whole sequence once per thought
                z, thoughts = self._think_rerun(u, P, Kv, K, n)
            n = n + K
            pid = torch.where((ar[None] >= m_pos[:, None]) & (pid == Pc), Pc + Kc,
                              torch.where(pid > Pc, pid + Kc, pid))  # fmt: skip
            think_at = (P, Kv)
        if think_at is None:
            z, _ = _run(self.main, u, None)
            for _ in range(self.cfg.main_loops - 1):
                z, _ = _run(self.main, z + u, None)
        st = {"bytes_per_patch": b.numel() / b.sum().item()}
        if think_at is not None:  # the thoughts' main outputs (B, K, d_main), valid (B, K), and their halt logits
            P, Kv = think_at
            st["thoughts"] = thoughts
            st["thought_valid"] = torch.arange(K, device=x.device)[None] < Kv[:, None]
            st["halt_logits"] = self.halt(self.n_think(st["thoughts"]))[..., 0]
        if self.cfg.think and self.think_frac is None:  # halt before any thought: on the marker patch's own output
            if think_at is None:
                ar = torch.arange(T, device=x.device)
                has = (x == self.cfg.think_marker).any(1)
                m_pos = torch.where(has, torch.where(x == self.cfg.think_marker, ar, T).amin(1), T)
                P = torch.where(has, pid.gather(1, m_pos.clamp_max(T - 1)[:, None])[:, 0], n - 1)
            else:
                has = (x == self.cfg.think_marker).any(1) if getattr(self, "think_pos", None) is None else \
                    self.think_pos.to(x.device) < T
            zP = z.gather(1, P[:, None, None].expand(B, 1, z.shape[-1]))[:, 0]
            st["halt0_logits"] = self.halt(self.n_think(zP))[..., 0]  # (B,): > 0 = answer without thinking
            st["has_marker"] = has
        if self.level2 is not None:  # patches -> learned chunks -> patches
            valid = torch.arange(n, device=x.device)[None] < b.sum(1, keepdim=True)
            z, st2 = self.level2(z, valid)
            z, _ = _run(self.main_dec, z, None)
            st["ratio_loss2"], st["patches_per_chunk"] = st2["ratio_loss"], st2["patches_per_chunk"]
        zd = self.down(self.n_down(z))
        if p is not None:  # smooth over patches with each patch's boundary prob (padding patches: p 0, after the real)
            pc = p.new_zeros(B, n + 1).scatter(1, slot, p)[:, :n]
            zd = ema_scan(zd, pc)
        if self.cfg.main_delay:  # patch p's bytes read patch p - delay's main output (the start vector before that)
            dl = self.cfg.main_delay
            zd = torch.cat([self.delay_start.to(zd.dtype).expand(B, dl, zd.shape[-1]), zd], 1)
        y = zd.gather(1, pid[..., None].expand(B, T, zd.shape[-1]))
        if p is not None:
            conf = torch.where(b, p, 1 - p)
            y = y * (conf + (1 - conf).detach()).to(y.dtype)[..., None]  # forward 1, gradient of the confidence
            st["ratio_loss"] = DynamicChunker.ratio_loss(p, b, self.cfg.target_ratio)
        y, _ = _run(self.decoder, y + self.residual(h), None)
        logits = self.norm(y) @ self.embed.weight.t()
        if self.mtp_heads is not None and self.training:
            st["hidden"] = y
        return logits, st

    def _think_stateful(self, u, P, Kv, K, n, P_int=None):
        """Main stack with thoughts, carrying the GDN state (and conv history) instead of rerunning: the prompt
        patches 0..P (left-padded with zero patches to a common end: zeros pass through the stack unchanged), then
        one step per thought (rows past their own count keep their state), then the answer patches P+1.. from that
        state. Returns the main outputs in the inserted layout (B, n + K, d) and the thoughts (B, K, d)."""
        B, dev = u.shape[0], u.device
        A = int(P.max()) if P_int is None else P_int
        pad = A - P
        i = torch.arange(A + 1, device=dev)[None]
        pre = u.gather(1, (i - pad[:, None]).clamp_min(0)[..., None].expand(B, A + 1, u.shape[-1]))
        pre = torch.where((i >= pad[:, None])[..., None], pre, 0)
        zp, states = _run(self.main, pre, [(None, None, None, None)] * len(self.main))
        prev, outs = zp[:, A], []
        for k in range(K):
            t = (self.think_proj(self.n_think(prev)) + self.think_emb)[:, None].to(pre.dtype)
            zt, new = _run(self.main, t, states)
            act = k < Kv
            states = [tuple(torch.where(act.view(B, *[1] * (a.dim() - 1)), a, o) for a, o in zip(ns, os_, strict=True))
                      for ns, os_ in zip(new, states, strict=True)]  # fmt: skip
            prev = torch.where(act[:, None], zt[:, 0], prev)
            outs.append(zt[:, 0])
        R = n - 1 - P
        Rm = int(R.max()) if P_int is None else n - 1 - P_int
        if Rm > 0:
            i = torch.arange(Rm, device=dev)[None]
            ans = u.gather(1, (P[:, None] + 1 + i).clamp_max(n - 1)[..., None].expand(B, Rm, u.shape[-1]))
            za, _ = _run(self.main, torch.where((i < R[:, None])[..., None], ans, 0), states)
        else:
            za = zp[:, :1]
        th = torch.stack(outs, 1)
        j = torch.arange(n + K, device=dev)[None]
        Pc, Kc = P[:, None], Kv[:, None]
        d = zp.shape[-1]
        from_pre = zp.gather(1, (j + pad[:, None]).clamp_max(A)[..., None].expand(B, n + K, d))
        from_th = th.gather(1, (j - Pc - 1).clamp(0, K - 1)[..., None].expand(B, n + K, d))
        from_ans = za.gather(1, (j - Pc - Kc - 1).clamp(0, za.shape[1] - 1)[..., None].expand(B, n + K, d))
        z = torch.where((j <= Pc)[..., None], from_pre, torch.where((j <= Pc + Kc)[..., None], from_th, from_ans))
        return z, th

    def _think_rerun(self, u, P, Kv, K, n):
        B = u.shape[0]
        Pc, Kc = P[:, None], Kv[:, None]
        j = torch.arange(n + K, device=u.device)[None]
        src = torch.where(j <= Pc, j, torch.where(j > Pc + Kc, j - Kc, 0)).clamp_max(n - 1)
        seq = u.gather(1, src[..., None].expand(B, n + K, u.shape[-1]))
        seq = torch.where(((j > Pc + Kc) & (j - Kc >= n))[..., None], 0, seq)  # the tail of shorter rows
        slot = (j > Pc) & (j <= Pc + Kc)
        seq = torch.where(slot[..., None], self.think_emb.to(seq.dtype), seq)
        for k in range(K):  # thought k's input = W_think(RMSNorm(main output at P + k)) + e_think
            if torch.is_grad_enabled():  # K + 1 main passes: keep one pass of activations, recompute the rest
                z = torch.utils.checkpoint.checkpoint(lambda s_: _run(self.main, s_, None)[0], seq,
                                                      use_reentrant=False)  # fmt: skip
            else:
                z, _ = _run(self.main, seq, None)
            prev = z.gather(1, (P + k)[:, None, None].expand(B, 1, z.shape[-1]))
            t = self.think_proj(self.n_think(prev)) + self.think_emb
            new = seq.scatter(1, (P + 1 + k)[:, None, None].expand(B, 1, seq.shape[-1]), t.to(seq.dtype))
            seq = torch.where((k < Kv)[:, None, None], new, seq)
        z, _ = _run(self.main, seq, None)
        idx = (P[:, None] + 1 + torch.arange(K, device=u.device)[None]).clamp_max(n + K - 1)
        return z, z.gather(1, idx[..., None].expand(B, K, z.shape[-1]))

    def render_logits(self, thoughts: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
        """Decode thoughts (N, d_main) as bytes through the byte encoder / decoder from a fresh state: the stream is
        the marker byte then `words` (N, L); every byte reads down(rms(thought)). -> next-byte logits (N, L + 1, 256)
        for the targets words[:, 0], ..., words[:, L - 1], then one more."""
        x = torch.cat([words.new_full((words.shape[0], 1), self.cfg.think_marker), words], 1)
        h, _ = _run(self.encoder, self.embed(x), None)
        zd = self.down(self.n_down(thoughts))[:, None]
        y, _ = _run(self.decoder, zd + self.residual(h), None)
        return self.norm(y) @ self.embed.weight.t()

    @torch.no_grad()
    def render(self, thoughts: torch.Tensor, max_len: int = 32, stop: int = 32) -> list[bytes]:
        """Greedy bytes from each thought (N, d_main), up to the `stop` byte (space)."""
        N = thoughts.shape[0]
        w = torch.zeros(N, 0, dtype=torch.long, device=thoughts.device)
        done = torch.zeros(N, dtype=torch.bool, device=thoughts.device)
        for _ in range(max_len):
            nxt = self.render_logits(thoughts, w)[:, -1].argmax(-1)
            done = done | (nxt == stop)
            w = torch.cat([w, nxt[:, None]], 1)
            if done.all():
                break
        out = []
        for row in w.tolist():
            b = bytes(row)
            out.append(b[: b.index(bytes([stop]))] if bytes([stop]) in b else b)
        return out

    def loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """x: (B, T+1) bytes -> mean next-byte CE (nats)."""
        logits, st = self(x[:, :-1])
        ce = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        if "ratio_loss" in st:  # adds the ratio loss's gradient, not its value: the returned loss stays pure CE
            r = st["ratio_loss"]
            ce = ce + self.cfg.ratio_weight * (r - r.detach())
        if "ratio_loss2" in st:
            r = st["ratio_loss2"]
            ce = ce + self.cfg.inner_ratio_weight * (r - r.detach())
        if "hidden" in st:  # multi-byte prediction: head k predicts byte t+1+k (training only)
            y, aux = st.pop("hidden"), 0.0
            for k, head in enumerate(self.mtp_heads, 1):
                lk = head(y[:, :-k]) @ self.embed.weight.t()
                aux = aux + F.cross_entropy(lk.flatten(0, 1), x[:, 1 + k :].flatten())
            aux = aux / len(self.mtp_heads)
            ce = ce + self.cfg.mtp_weight * (aux - aux.detach())
        return ce, st

    def macs_per_byte(self, bytes_per_patch: float) -> float:
        """Linear-layer multiply-adds per generated byte (embedding lookup excluded, tied head included)."""

        def lin(mods) -> int:
            return sum(m.in_features * m.out_features for m in mods.modules() if isinstance(m, nn.Linear))

        outer = lin(self.encoder) + lin(self.decoder) + lin(self.residual) + 256 * self.cfg.d_outer
        patch = lin(self.main) * self.cfg.main_loops + lin(self.up) + lin(self.down)
        if self.level2 is not None:  # inner network per chunk at inner_ratio patches per chunk (the ratio-loss target)
            l2 = self.level2
            patch += lin(self.main_dec) + lin(l2.router) + (lin(l2.residual) if l2.residual is not None else 0)
            patch += (lin(l2.inner) + lin(l2.up) + lin(l2.down)) / self.cfg.inner_ratio
        return outer + patch / bytes_per_patch


def plain_macs_per_byte(model: nn.Module) -> int:
    """LeanLM (no draft heads): every linear once per byte, plus the tied head."""
    lin = sum(m.in_features * m.out_features for m in model.blocks.modules() if isinstance(m, nn.Linear))
    return lin + 256 * model.embed.embedding_dim


class SpaceHNetStream:
    """Batch-1 streaming decode: `feed(byte)` -> next-byte logits (256,). The main network steps only on patch
    boundaries, decided from the bytes seen so far (the same rule as training)."""

    def __init__(self, model: SpaceHNet):
        if model.cfg.patching != "space" or model.cfg.inner_layers:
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
