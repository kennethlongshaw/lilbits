"""PointerSortLM: a pointer network reorders each finished block of bytes before the patch-level network reads it.

A two-level byte LM in SpaceHNet's shape (encoder / main / decoder, Gated DeltaNet everywhere), but the encoder that
summarizes a block does not read the block's bytes in text order. A pointer network first decides the order:

    bytes -> embed (+ a tag for each byte's position in its block, so a reordering loses nothing)
          -> per block of K bytes: POINTER picks a permutation of the K elements (slot j points at one byte)
          -> ENCODER: n_enc GDN blocks over the reordered stream (blocks stay in place, only bytes inside move)
          -> encoder state at each block's last element: up(norm(.)) -> MAIN: n_main GDN blocks, one step per block
          -> every byte t (text order): y = embed(x_t) + down(norm(z of the last block finished at t))
          -> DECODER: n_dec GDN blocks, every byte -> RMSNorm -> next-byte logits (tied head)

Causality: a block is reordered only once all of its bytes are known, and its main output is used from the block's
last byte on (that byte predicts the next block's first byte), so nothing reads a byte it has not seen yet.

Orders (`order=`):
    none     text order (the same model without a pointer: the baseline)
    sort     sorted by byte value (a fixed, non-learned sort)
    reverse  the block's bytes back to front (a fixed control)
    ptr      learned pointer network (Vinyals et al. 2015 pointer attention, made a permutation by Sinkhorn): slot j's
             query = slot embedding + block context; logits over the block's elements; Sinkhorn normalization gives a
             doubly-stochastic soft permutation; the forward pass always uses the hard one (greedy pointer decoding:
             slot by slot, argmax over the elements not yet taken), gradients flow through the soft one
             (straight-through), so training and inference use the same order

`PointerSortStream` decodes batch 1, one byte per call, carrying every GDN state; it matches the parallel forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from lilbits.mixers.recurrent import MIXERS
from lilbits.models.space_hnet import SpaceHNetStream, _gdn_stack, _run

ORDERS = ("none", "sort", "reverse", "ptr", "softsort")


@dataclass
class PointerSortConfig:
    d_outer: int = 64
    d_main: int = 96
    heads: int = 4
    n_enc: int = 1
    n_main: int = 4
    n_dec: int = 3
    block: int = 8  # K: bytes per block (the unit the pointer reorders and the main network steps on)
    order: str = "ptr"  # none | sort | reverse | ptr | softsort
    reader: str = "mean"  # ptr / softsort: how the pointer reads the block, mean | twopass (see PointerNet)
    pos_tags: bool = True  # add an in-block position embedding before reordering (lossless reordering)
    d_ptr: int = 32
    sinkhorn_iters: int = 8
    tau: float = 0.5
    gumbel: float = 0.0  # > 0: Gumbel noise scale on the pointer logits while training (exploration)


def sinkhorn(log_alpha: torch.Tensor, iters: int) -> torch.Tensor:
    """(..., K, K) logits -> log of a (nearly) doubly-stochastic matrix (rows = slots, cols = elements)."""
    for _ in range(iters):
        log_alpha = log_alpha - log_alpha.logsumexp(-1, keepdim=True)
        log_alpha = log_alpha - log_alpha.logsumexp(-2, keepdim=True)
    return log_alpha


def greedy_pointer(scores: torch.Tensor) -> torch.Tensor:
    """(..., K slots, K elems) -> (..., K) element index per slot: slot by slot, argmax over the elements left."""
    K = scores.shape[-1]
    taken = torch.zeros(scores.shape[:-1], dtype=torch.bool, device=scores.device)  # (..., K elems)
    out = []
    for j in range(K):
        s = scores[..., j, :].masked_fill(taken, float("-inf"))
        idx = s.argmax(-1)
        out.append(idx)
        taken = taken | F.one_hot(idx, K).bool()
    return torch.stack(out, -1)


class PointerNet(nn.Module):
    """Reads a block of K elements and scores it, (..., K, d) -> pointer logits (..., K slots, K elements) or, with
    scores=True, one sort score per element (..., K).

    reader="mean"     each element's key sees itself plus the block mean (through the slot queries)
    reader="twopass"  a small GDN (width dp) reads the block once, then reads it again starting from the state the
                      first read ended in, so every element's key has seen the whole block: a bidirectional view of
                      the block for 2 causal passes (Just Read Twice), with no attention and no backward pass
    """

    def __init__(self, d: int, K: int, dp: int, reader: str = "mean", scores: bool = False):
        super().__init__()
        if reader not in ("mean", "twopass"):
            raise ValueError(f"reader must be mean or twopass, not {reader!r}")
        self.norm = nn.RMSNorm(d)
        self.key = nn.Linear(d, dp, bias=False)
        self.reader = reader
        self.gdn = MIXERS["gdn"](dp, max(1, dp // 16), lambda i, o: nn.Linear(i, o, bias=False), conv_size=1) \
            if reader == "twopass" else None  # fmt: skip
        self.scores = scores
        if scores:
            self.score = nn.Linear(dp, 1, bias=False)
        else:
            self.ctx = nn.Linear(d, dp, bias=False)
            self.slot = nn.Parameter(torch.randn(K, dp) * dp**-0.5)
        self.dp = dp

    def features(self, e: torch.Tensor) -> torch.Tensor:
        k = self.key(e)  # (..., K, dp)
        if self.gdn is None:
            return k
        lead, K = k.shape[:-2], k.shape[-2]
        flat = k.reshape(-1, K, self.dp)
        _, state = self.gdn(flat, return_state=True)  # pass 1: read the block
        y, _ = self.gdn(flat, initial_state=state, return_state=True)  # pass 2: reread it, knowing the whole block
        return k + y.reshape(*lead, K, self.dp)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        e = self.norm(e)
        f = self.features(e)
        if self.scores:
            return self.score(f).squeeze(-1)
        q = self.slot + self.ctx(e.mean(-2, keepdim=True))  # (..., K, dp): slot query, shifted by the block's content
        return q @ f.transpose(-1, -2) / self.dp**0.5

    def macs_per_block(self, K: int) -> int:
        d = self.key.in_features
        m = K * d * self.dp
        if self.gdn is not None:
            m += 2 * K * sum(x.in_features * x.out_features for x in self.gdn.modules() if isinstance(x, nn.Linear))
        if self.scores:
            return m + K * self.dp
        return m + d * self.dp + K * K * self.dp


def softsort(scores: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
    """SoftSort (Prillo & Eisenschlos 2020): scores (..., K) -> (hard perm (..., K), soft permutation (..., K, K)),
    descending: slot j holds the element with the j-th highest score."""
    perm = scores.argsort(dim=-1, descending=True)
    srt = scores.gather(-1, perm)
    soft = (-(srt[..., :, None] - scores[..., None, :]).abs() / tau).softmax(-1)
    return perm, soft


def apply_order(
    order: str, e: torch.Tensor, sort_key: torch.Tensor | None, pointer: PointerNet | None, cfg, training: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """e (..., K, d) elements -> (reordered elements, perm (..., K): element index per slot). `sort_key` (..., K) is
    what order="sort" sorts by. cfg supplies tau, sinkhorn_iters, gumbel for order="ptr"."""
    K = e.shape[-2]
    lead = e.shape[:-1]
    if order == "none":
        perm = torch.arange(K, device=e.device).expand(lead)
    elif order == "reverse":
        perm = torch.arange(K - 1, -1, -1, device=e.device).expand(lead)
    elif order == "sort":
        assert sort_key is not None
        perm = torch.argsort(sort_key, dim=-1, stable=True)
    elif order == "ptr":
        assert pointer is not None
        logits = pointer(e)
        if training and cfg.gumbel > 0:
            g = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-9)).clamp_min(1e-9))
            logits = logits + cfg.gumbel * g
        log_p = sinkhorn(logits / cfg.tau, cfg.sinkhorn_iters)
        perm = greedy_pointer(log_p.detach())
        if torch.is_grad_enabled():
            soft = log_p.exp()
            hard = F.one_hot(perm, K).to(soft.dtype)
            P = hard + soft - soft.detach()  # straight-through: hard order forward, soft gradient back
            return P @ e, perm
    elif order == "softsort":
        assert pointer is not None
        sc = pointer(e)
        if training and cfg.gumbel > 0:
            sc = sc + cfg.gumbel * -torch.log(-torch.log(torch.rand_like(sc).clamp_min(1e-9)).clamp_min(1e-9))
        perm, soft = softsort(sc, cfg.tau)
        if torch.is_grad_enabled():
            hard = F.one_hot(perm, K).to(soft.dtype)
            return (hard + soft - soft.detach()) @ e, perm
    else:
        raise ValueError(order)
    return e.gather(-2, perm[..., None].expand_as(e)), perm


class PointerSortLM(nn.Module):
    def __init__(self, cfg: PointerSortConfig):
        super().__init__()
        if cfg.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, not {cfg.order!r}")
        self.cfg = cfg
        do, dm, K = cfg.d_outer, cfg.d_main, cfg.block
        self.embed = nn.Embedding(256, do)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.tag = nn.Embedding(K, do) if cfg.pos_tags else None
        if self.tag is not None:
            nn.init.normal_(self.tag.weight, std=0.02)
        self.pointer = PointerNet(do, K, cfg.d_ptr, cfg.reader, cfg.order == "softsort") \
            if cfg.order in ("ptr", "softsort") else None  # fmt: skip
        self.encoder = _gdn_stack(cfg.n_enc, do, cfg.heads)
        self.n_up = nn.RMSNorm(do)
        self.up = nn.Linear(do, dm, bias=False)
        self.main = _gdn_stack(cfg.n_main, dm, cfg.heads)
        self.n_down = nn.RMSNorm(dm)
        self.down = nn.Linear(dm, do, bias=False)
        self.decoder = _gdn_stack(cfg.n_dec, do, cfg.heads)
        self.norm = nn.RMSNorm(do)

    # -- the reordering ---------------------------------------------------------------------------------------------

    def elements(self, xb: torch.Tensor) -> torch.Tensor:
        """(..., K) block bytes -> (..., K, d) elements to reorder (byte embedding + in-block position tag)."""
        e = self.embed(xb)
        return e + self.tag.weight if self.tag is not None else e

    def reorder(self, xb: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """xb (..., K) bytes, e (..., K, d) -> (reordered elements (..., K, d), perm (..., K): element per slot)."""
        return apply_order(self.cfg.order, e, xb, self.pointer, self.cfg, self.training)

    # -- forward ----------------------------------------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """(B, T) bytes -> next-byte logits (B, T, 256), stats."""
        B, T = x.shape
        K = self.cfg.block
        pad = (-T) % K  # a trailing partial block is never summarized before T, so padding it cannot leak
        xp = F.pad(x, (0, pad))
        nb = xp.shape[1] // K
        xb = xp.view(B, nb, K)
        e, perm = self.reorder(xb, self.elements(xb))
        h, _ = _run(self.encoder, e.reshape(B, nb * K, -1), None)
        hb = h.view(B, nb, K, -1)[:, :, -1]  # encoder state after each block's last (reordered) element
        z, _ = _run(self.main, self.up(self.n_up(hb)), None)
        zd = F.pad(self.down(self.n_down(z)), (0, 0, 1, 0))  # row 0: nothing finished yet
        idx = (torch.arange(T, device=x.device) + 1) // K  # last block finished at byte t, + 1
        y, _ = _run(self.decoder, self.embed(x) + zd[:, idx], None)
        logits = self.norm(y) @ self.embed.weight.t()
        return logits, {"perm": perm}

    def loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """x: (B, T+1) bytes -> mean next-byte CE (nats), stats (order statistics of the permutations used)."""
        logits, st = self(x[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten()), perm_stats(st["perm"])

    def macs_per_byte(self) -> float:
        """Linear multiply-adds per byte (embedding lookups excluded, tied head included; Sinkhorn's K x K x iters
        adds per block are not MACs and are left out)."""

        def lin(mods) -> int:
            return sum(m.in_features * m.out_features for m in mods.modules() if isinstance(m, nn.Linear))

        K = self.cfg.block
        outer = lin(self.encoder) + lin(self.decoder) + 256 * self.cfg.d_outer
        block = lin(self.main) + lin(self.up) + lin(self.down)
        if self.pointer is not None:
            block += self.pointer.macs_per_block(K)
        return outer + block / K


@torch.no_grad()
def perm_stats(perm: torch.Tensor) -> dict:
    """How far the chosen orders are from text order: identity share, mean |slot - element| displacement, and the
    share of slots whose element is the same in every block (a fixed, content-blind order)."""
    K = perm.shape[-1]
    ar = torch.arange(K, device=perm.device)
    flat = perm.reshape(-1, K)
    mode = flat.mode(0).values
    return {
        "identity_frac": (flat == ar).all(-1).float().mean().item(),
        "mean_displacement": (flat - ar).abs().float().mean().item(),
        "fixed_slot_frac": (flat == mode).float().mean().item(),
    }


class PointerSortStream:
    """Batch-1 streaming decode: `feed(byte)` -> next-byte logits (256,). When a block's K-th byte arrives the pointer
    reorders the block, the encoder reads it (K GDN steps), and the main network takes one step."""

    def __init__(self, model: PointerSortLM):
        self.m = model
        self.enc = self.main = self.dec = None
        self.buf: list[int] = []
        self.zd = torch.zeros(1, 1, model.cfg.d_outer)
        self.main_steps = self.bytes = 0

    @torch.no_grad()
    def feed(self, byte: int) -> torch.Tensor:
        m = self.m
        self.buf.append(byte)
        if len(self.buf) == m.cfg.block:
            xb = torch.tensor([self.buf])
            e, _ = m.reorder(xb, m.elements(xb))
            h, self.enc = _run(m.encoder, e, self.enc)
            z, self.main = _run(m.main, m.up(m.n_up(h[:, -1:])), self.main)
            self.zd = m.down(m.n_down(z))
            self.buf = []
            self.main_steps += 1
        y, self.dec = _run(m.decoder, m.embed(torch.tensor([[byte]])) + self.zd, self.dec)
        self.bytes += 1
        return (m.norm(y) @ m.embed.weight.t())[0, 0]


# -- reordering merged chunks -------------------------------------------------------------------------------------


@dataclass
class ChunkPointerConfig:
    """Two H-Net levels: bytes -> word chunks (space rule) -> groups of `group` chunks, reordered by the pointer."""

    d_outer: int = 64
    d_main: int = 96
    heads: int = 4
    n_enc: int = 1
    n_chunk: int = 2  # level 1: GDN blocks over the chunks in text order (one step per chunk)
    n_enc2: int = 1  # level 2: GDN blocks over each group's chunks in the pointer's order
    n_main2: int = 1  # level 2: GDN blocks, one step per group
    n_dec: int = 3
    group: int = 4  # chunks per group (what the pointer reorders)
    align: str = "start"
    max_patch: int = 16
    order: str = "ptr"  # none | reverse | ptr | softsort
    reader: str = "mean"
    pos_tags: bool = True
    d_ptr: int = 32
    sinkhorn_iters: int = 8
    tau: float = 0.5
    gumbel: float = 0.0


class ChunkPointerLM(nn.Module):
    """bytes -> embed -> ENCODER (every byte) -> chunk vectors at space-rule boundaries (SpaceHNet's patches)
          -> CHUNK net: n_chunk GDN blocks, one step per chunk, text order          (level 1, like SpaceHNet's main)
          -> per group of G finished chunks: POINTER reorders them (each carries its in-group position tag)
          -> ENC2 over the reordered chunks -> state after each group's last element -> MAIN2, one step per group
          -> every byte: y = residual(h) + down(z1 of the byte's chunk) + down2(z2 of the last group finished)
          -> DECODER (every byte) -> next-byte logits

    A group is finished once its last chunk has stepped (that chunk's boundary byte), and level 2's output is used from
    that byte on, so no byte sees a chunk it has not finished reading. `none` is the same model in text order."""

    def __init__(self, cfg: ChunkPointerConfig):
        super().__init__()
        if cfg.order not in ("none", "reverse", "ptr", "softsort"):
            raise ValueError(f"chunk order must be none | reverse | ptr | softsort, not {cfg.order!r}")
        self.cfg = cfg
        do, dm, G = cfg.d_outer, cfg.d_main, cfg.group
        self.embed = nn.Embedding(256, do)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.encoder = _gdn_stack(cfg.n_enc, do, cfg.heads)
        self.n_up = nn.RMSNorm(do)
        self.up = nn.Linear(do, dm, bias=False)
        self.chunk = _gdn_stack(cfg.n_chunk, dm, cfg.heads)
        self.n_down = nn.RMSNorm(dm)
        self.down = nn.Linear(dm, do, bias=False)
        self.tag = nn.Embedding(G, dm) if cfg.pos_tags else None
        if self.tag is not None:
            nn.init.normal_(self.tag.weight, std=0.02)
        self.pointer = PointerNet(dm, G, cfg.d_ptr, cfg.reader, cfg.order == "softsort") \
            if cfg.order in ("ptr", "softsort") else None  # fmt: skip
        self.enc2 = _gdn_stack(cfg.n_enc2, dm, cfg.heads)
        self.main2 = _gdn_stack(cfg.n_main2, dm, cfg.heads)
        self.n_down2 = nn.RMSNorm(dm)
        self.down2 = nn.Linear(dm, do, bias=False)
        self.residual = nn.Linear(do, do, bias=False)
        self.decoder = _gdn_stack(cfg.n_dec, do, cfg.heads)
        self.norm = nn.RMSNorm(do)

    def boundaries(self, x: torch.Tensor) -> torch.Tensor:
        from lilbits.models.space_hnet import boundaries

        return boundaries(x, self.cfg.align, self.cfg.max_patch)

    def group_elements(self, z1: torch.Tensor) -> torch.Tensor:
        """(..., G, d_main) chunk outputs of one group -> elements to reorder."""
        return z1 + self.tag.weight if self.tag is not None else z1

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, T = x.shape
        G = self.cfg.group
        h, _ = _run(self.encoder, self.embed(x), None)
        b = self.boundaries(x)
        pid = b.long().cumsum(1) - 1
        n = -(-(int(pid.max()) + 1) // G) * G  # chunk slots, a multiple of G; shorter rows are zero-padded at the end
        slot = torch.where(b, pid, torch.full_like(pid, n))
        hb = h.new_zeros(B, n + 1, h.shape[-1]).scatter(1, slot[..., None].expand_as(h), h)[:, :n]
        z1, _ = _run(self.chunk, self.up(self.n_up(hb)), None)
        e = self.group_elements(z1.view(B, n // G, G, -1))
        e, perm = apply_order(self.cfg.order, e, None, self.pointer, self.cfg, self.training)
        h2, _ = _run(self.enc2, e.reshape(B, n, -1), None)
        z2, _ = _run(self.main2, h2.view(B, n // G, G, -1)[:, :, -1], None)
        zd1 = self.down(self.n_down(z1))
        zd2 = F.pad(self.down2(self.n_down2(z2)), (0, 0, 1, 0))  # row 0: no group finished yet
        idx = lambda t: t[..., None].expand(B, T, zd1.shape[-1])
        y = self.residual(h) + zd1.gather(1, idx(pid)) + zd2.gather(1, idx((pid + 1) // G))
        y, _ = _run(self.decoder, y, None)
        logits = self.norm(y) @ self.embed.weight.t()
        return logits, {"perm": perm, "bytes_per_patch": b.numel() / b.sum().item()}

    def loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        logits, st = self(x[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        return loss, {"bytes_per_patch": st["bytes_per_patch"], **perm_stats(st["perm"])}

    def macs_per_byte(self, bytes_per_patch: float) -> float:
        def lin(mods) -> int:
            return sum(m.in_features * m.out_features for m in mods.modules() if isinstance(m, nn.Linear))

        G = self.cfg.group
        outer = lin(self.encoder) + lin(self.decoder) + lin(self.residual) + 256 * self.cfg.d_outer
        chunk = lin(self.up) + lin(self.chunk) + lin(self.down) + lin(self.enc2)
        group = lin(self.main2) + lin(self.down2) + (self.pointer.macs_per_block(G) if self.pointer else 0)
        return outer + (chunk + group / G) / bytes_per_patch


class _BoundaryTracker:
    """SpaceHNetStream's boundary rule (the same as `boundaries`), one byte at a time."""

    def __init__(self, cfg):
        self.m = type("M", (), {"cfg": cfg})()
        self.prev_sp = self.prev2_sp = None
        self.run = 0

    def step(self, byte: int) -> bool:
        b = SpaceHNetStream._is_boundary(self, byte)  # type: ignore[arg-type]
        self.run = 0 if b else self.run + 1
        return b


class ChunkPointerStream:
    """Batch-1 streaming decode for ChunkPointerLM: `feed(byte)` -> next-byte logits (256,)."""

    def __init__(self, model: ChunkPointerLM):
        self.m = model
        self.enc = self.chunk = self.enc2 = self.main2 = self.dec = None
        self.buf: list[torch.Tensor] = []
        self.bt = _BoundaryTracker(model.cfg)
        self.zd1 = self.zd2 = torch.zeros(1, 1, model.cfg.d_outer)
        self.chunks = self.groups = 0

    @torch.no_grad()
    def feed(self, byte: int) -> torch.Tensor:
        m = self.m
        h, self.enc = _run(m.encoder, m.embed(torch.tensor([[byte]])), self.enc)
        if self.bt.step(byte):
            z1, self.chunk = _run(m.chunk, m.up(m.n_up(h)), self.chunk)
            self.zd1 = m.down(m.n_down(z1))
            self.buf.append(z1)
            self.chunks += 1
            if len(self.buf) == m.cfg.group:
                e = m.group_elements(torch.cat(self.buf, 1))
                e, _ = apply_order(m.cfg.order, e, None, m.pointer, m.cfg, False)
                h2, self.enc2 = _run(m.enc2, e, self.enc2)
                z2, self.main2 = _run(m.main2, h2[:, -1:], self.main2)
                self.zd2 = m.down2(m.n_down2(z2))
                self.buf = []
                self.groups += 1
        y, self.dec = _run(m.decoder, m.residual(h) + self.zd1 + self.zd2, self.dec)
        return (m.norm(y) @ m.embed.weight.t())[0, 0]
