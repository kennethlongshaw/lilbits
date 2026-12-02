"""Qwen Sparse Attention (QSA) at byte scale, and two byte LMs that use it.

QSA is the sparse attention of Qwen3.8-Flash-Next (the Qwen4 architecture preview, Aug 2026; "On the Design of
Qwen3.8-Next Architecture", arXiv 2608.30320). It replaces the full-attention layers of a 3 GDN : 1 attention hybrid.
What sets it apart from MiniMax Sparse Attention (MSA, example 17) and DeepSeek Sparse Attention (DSA):

- Micro-blocks: the selection unit is a block of r = 4 tokens (MSA: 128-token blocks; DSA: single tokens).
- Compress keys, not scores: the indexer's keys are mean-pooled per block BEFORE scoring, so the indexer reads one key
  per r tokens (cost O(n^2 / r), and its decode cache is 1/r of a per-token one). MSA scores every token and max-pools
  the scores, so its indexer still reads n keys.
- MQA indexer: H_idx query heads, each RMSNorm(W_q^h x) with partial RoPE, one shared key head W_k x. Block key:
  RMSNorm(mean of the r raw keys), RoPE at the block's first position. Score I(i, b) = sum_h ReLU(<q_i^h, k_b>).
- One block set per query for all heads (MSA: one per GQA group). Only complete blocks are candidates
  (block-causal); the query's own micro-block is always attended (the paper's "final incomplete block").
- Indexer training: KL from the main attention, summed over heads, L1-normalized, MAX-pooled per block and
  renormalized, to softmax(I) over complete blocks. Dense phase first (the paper's dense distillation stage),
  then sparse attention with the KL on the selected blocks.

Byte-scale settings used here: r = 4 (the paper's value), 15 selected blocks + the own block = at most 64 attended
bytes per query, the same budget as example 17's MSA (4 blocks of 16, own block included). Index heads 2 x 32 dims,
RoPE on half of them (the paper: 128 dims, RoPE on 64). Two choices the paper leaves open: scores are scaled by
1/sqrt(d_idx), and the indexer reads detached inputs (stop-gradient, as in example 17) so its loss never reaches the
backbone.

Models:
    QwenStackLM     the Qwen3.8-Next layout at flagship size: [3 x GDN block, 1 x attention block] x n_groups, the
                    attention block being dense softmax, MSA (MSACore) or QSA, each with its own SwiGLU
    QSAHybridLoopLM example 17's best looped model (one GDN + attention + SwiGLU block looped 1..R times, the K/V cache
                    written once per byte at loop 0) with QSA in place of MSA
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from lilbits.layers.ffn import SwiGLU
from lilbits.models.decision import StatefulBlock
from lilbits.models.looped_msa import HybridLoopLM, MSACore, rope


def partial_rope(x: torch.Tensor, pos: torch.Tensor, n_rot: int) -> torch.Tensor:
    """RoPE on the first n_rot dims of the last axis, the rest left as is."""
    if n_rot >= x.shape[-1]:
        return rope(x, pos)
    return torch.cat([rope(x[..., :n_rot], pos), x[..., n_rot:]], -1)


def _recency(nb: int, device=None) -> torch.Tensor:
    """Tie-break for top-k: ReLU scores are often exactly 0, so ties go to the more recent block (the same order in
    the parallel and the decode form)."""
    return torch.arange(nb, device=device) * 1e-6


@dataclass
class QSACache:
    """Decode cache, batch 1. K, V per byte; the indexer keeps ONE pooled key per complete r-byte block plus the raw
    keys of the current block (at most r), so its memory is d_idx / r per byte."""

    K: torch.Tensor  # (1, G, cap, D)
    V: torch.Tensor  # (1, G, cap, D)
    KB: torch.Tensor  # (cap // r + 1, d_idx) pooled, normed, roped block keys
    tail: torch.Tensor  # (r, d_idx) raw index keys of the current block


class QSACore(nn.Module):
    """QSA attention (pre-norm residual) over a GQA K/V cache, optionally followed by its own SwiGLU."""

    def __init__(
        self,
        d: int,
        n_heads: int = 4,
        n_groups: int = 2,
        idx_heads: int = 2,
        d_idx: int = 32,
        block: int = 4,
        n_blocks: int = 15,
        mlp: bool = True,
    ):
        super().__init__()
        assert d % n_heads == 0 and n_heads % n_groups == 0
        self.H, self.G, self.D = n_heads, n_groups, d // n_heads
        self.Hi, self.d_idx, self.r, self.kb = idx_heads, d_idx, block, n_blocks
        self.n_rot = d_idx // 2
        self.n1, self.n_kv, self.n_idx = nn.RMSNorm(d), nn.RMSNorm(d), nn.RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, n_groups * self.D, bias=False)
        self.v = nn.Linear(d, n_groups * self.D, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.D), nn.RMSNorm(self.D)
        # indexer: MQA, H_idx normed query heads, one key head (normed after pooling)
        self.q_idx = nn.Linear(d, idx_heads * d_idx, bias=False)
        self.qi_norm = nn.RMSNorm(d_idx)
        self.k_idx = nn.Linear(d, d_idx, bias=False)
        self.kb_norm = nn.RMSNorm(d_idx)
        if mlp:
            self.n2 = nn.RMSNorm(d)
            self.mlp = SwiGLU(d, int(d * 8 / 3) // 8 * 8, lambda i, o: nn.Linear(i, o, bias=False))
        else:
            self.mlp = None

    # --- cache entries -----------------------------------------------------------------------------------------
    def kv(self, h: torch.Tensor, pos: torch.Tensor):
        B, T, _ = h.shape
        hn = self.n_kv(h)
        k = self.k_norm(self.k(hn).view(B, T, self.G, self.D).transpose(1, 2))
        v = self.v(hn).view(B, T, self.G, self.D).transpose(1, 2)
        return rope(k, pos), v

    def raw_idx_keys(self, h: torch.Tensor) -> torch.Tensor:
        return self.k_idx(self.n_idx(h.detach()))  # stop-gradient: the indexer never trains the backbone

    def pool(self, raw: torch.Tensor, first_block: int = 0) -> torch.Tensor:
        """raw (..., nb * r, d_idx) -> pooled block keys (..., nb, d_idx), normed, RoPE at each block's first byte."""
        nb = raw.shape[-2] // self.r
        kb = self.kb_norm(raw[..., : nb * self.r, :].unflatten(-2, (nb, self.r)).mean(-2))
        pos = (torch.arange(nb, device=raw.device) + first_block) * self.r
        return partial_rope(kb, pos, self.n_rot)

    def cache_entries(self, h: torch.Tensor, pos: torch.Tensor):
        """Parallel form. h: (B, T, d), positions 0..T-1 -> K, V (B, G, T, D), pooled block keys (B, T // r, d_idx)."""
        k, v = self.kv(h, pos)
        return k, v, self.pool(self.raw_idx_keys(h))

    def index_queries(self, xn: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        B, T, _ = xn.shape
        qi = self.qi_norm(self.q_idx(xn.detach()).view(B, T, self.Hi, self.d_idx).transpose(1, 2))
        return partial_rope(qi, pos, self.n_rot)  # (B, Hi, T, d_idx)

    # --- parallel form -----------------------------------------------------------------------------------------
    def attn(self, x, cache, pos: torch.Tensor, sparse: bool, kl: bool = False):
        """x: (B, Tq, d) queries at positions pos; cache from cache_entries over positions 0..Tk-1.
        -> (x + attention, kl loss or None, mean attended keys per query)."""
        k, v, kb = cache
        B, Tq, d = x.shape
        Tk, nb = k.shape[2], kb.shape[1]
        r = self.r
        xn = self.n1(x)
        j = torch.arange(Tk, device=x.device)
        causal = j[None, :] <= pos[:, None]  # (Tq, Tk)
        own = (j[None, :] // r) == (pos[:, None] // r)  # own micro-block (complete or not), always attended
        cand = torch.arange(nb, device=x.device)[None, :] < (pos[:, None] // r)  # complete blocks before the own one
        q = rope(self.q_norm(self.q(xn).view(B, Tq, self.H, self.D).transpose(1, 2)), pos)
        rep = self.H // self.G
        kh, vh = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        score = None
        if sparse or kl:
            qi = self.index_queries(xn, pos)
            score = F.relu(qi @ kb.unsqueeze(1).transpose(-1, -2)).sum(1) / math.sqrt(self.d_idx)  # (B, Tq, nb)
            score = score.masked_fill(~cand, float("-inf"))
        if sparse:
            assert score is not None
            n = min(self.kb, nb)
            keep = torch.zeros_like(score, dtype=torch.bool)
            if n:
                keep.scatter_(-1, (score + _recency(nb, x.device)).topk(n, -1).indices, True)
            keep &= cand
            sel = keep  # (B, Tq, nb) selected candidate blocks
            pad = torch.zeros(B, Tq, Tk - nb * r, dtype=torch.bool, device=x.device)
            mask = torch.cat([keep.repeat_interleave(r, -1), pad], -1) | (own & causal)
        else:
            sel = cand.expand(B, Tq, nb)
            mask = causal.expand(B, Tq, Tk)
        att = (q @ kh.transpose(-1, -2)) / math.sqrt(self.D)
        att = att.masked_fill(~mask[:, None], float("-inf")).softmax(-1)
        x = x + self.o((att @ vh).transpose(1, 2).reshape(B, Tq, d))
        kl_loss = None
        if kl:
            assert score is not None
            # teacher: main attention summed over heads, L1-normalized, max-pooled per block over the kept set
            p = att.detach().mean(1)[..., : nb * r].unflatten(-1, (nb, r)).amax(-1)
            p = p.masked_fill(~sel, 0.0)
            z = p.sum(-1, keepdim=True)
            ok = (z[..., 0] > 0) & sel.any(-1)  # queries with at least one complete candidate block
            p = p / z.clamp_min(1e-12)
            logq = score.masked_fill(~sel, float("-inf")).log_softmax(-1)
            term = torch.where(p > 0, p * (p.clamp_min(1e-12).log() - logq), torch.zeros_like(p)).sum(-1)
            kl_loss = (term * ok).sum() / ok.sum().clamp_min(1)
        return x, kl_loss, mask.sum(-1).float().mean()

    def forward(self, x, cache, pos, sparse: bool, kl: bool = False):
        x, kl_loss, a = self.attn(x, cache, pos, sparse, kl)
        if self.mlp is not None:
            x = x + self.mlp(self.n2(x))
        return x, kl_loss, a

    # --- decode ------------------------------------------------------------------------------------------------
    def new_cache(self, cap: int) -> QSACache:
        return QSACache(
            torch.zeros(1, self.G, cap, self.D),
            torch.zeros(1, self.G, cap, self.D),
            torch.zeros(cap // self.r + 1, self.d_idx),
            torch.zeros(self.r, self.d_idx),
        )

    def prefill_cache(self, c: QSACache, h: torch.Tensor) -> tuple:
        """Fill positions 0..T0-1 from the prompt's h (1, T0, d); -> the parallel-form cache over the prompt."""
        T0 = h.shape[1]
        k, v, kb = self.cache_entries(h, torch.arange(T0))
        c.K[:, :, :T0], c.V[:, :, :T0] = k, v
        nb = kb.shape[1]
        c.KB[:nb] = kb[0]
        rest = T0 - nb * self.r
        if rest:
            c.tail[:rest] = self.raw_idx_keys(h[:, nb * self.r :])[0]
        return k, v, kb

    @torch.no_grad()
    def write(self, c: QSACache, h: torch.Tensor, t: int) -> None:
        """Cache byte t from h (1, 1, d): K, V, and the block key once byte t completes a block."""
        k, v = self.kv(h, torch.tensor([t]))
        c.K[:, :, t : t + 1], c.V[:, :, t : t + 1] = k, v
        c.tail[t % self.r] = self.raw_idx_keys(h)[0, 0]
        if (t + 1) % self.r == 0:
            b = t // self.r
            c.KB[b] = self.pool(c.tail[None], first_block=b)[0, 0]

    @torch.no_grad()
    def step_attn(self, x: torch.Tensor, c: QSACache, t: int, sparse: bool):
        """Attention for one byte at position t (batch 1), a real gather of the selected blocks. -> x, keys read."""
        n, r = t + 1, self.r
        xn = self.n1(x)
        pos = torch.tensor([t])
        q = rope(self.q_norm(self.q(xn).view(1, 1, self.H, self.D).transpose(1, 2)), pos)
        rep = self.H // self.G
        q = q.view(self.G, rep, self.D)
        own = t // r
        if sparse and own > self.kb:  # more complete blocks than the budget: select
            qi = self.index_queries(xn, pos)[0, :, 0]  # (Hi, d_idx)
            s = F.relu(qi @ c.KB[:own].t()).sum(0) / math.sqrt(self.d_idx) + _recency(own, x.device)  # (own,)
            blocks = s.topk(self.kb).indices
            idx = torch.cat([(blocks[:, None] * r + torch.arange(r)).flatten(), torch.arange(own * r, n)])
            kg, vg = c.K[0][:, idx], c.V[0][:, idx]  # (G, m, D)
            m = idx.numel()
        else:
            kg, vg = c.K[0, :, :n], c.V[0, :, :n]
            m = n
        att = ((q @ kg.transpose(-1, -2)) / math.sqrt(self.D)).softmax(-1)
        return x + self.o((att @ vg).reshape(1, 1, -1)), m

    @torch.no_grad()
    def step(self, x, c: QSACache, t: int, sparse: bool):
        x, m = self.step_attn(x, c, t, sparse)
        if self.mlp is not None:
            x = x + self.mlp(self.n2(x))
        return x, m

    def cache_bytes(self, T: int, dtype_bytes: int = 2) -> int:
        """K + V per byte plus one pooled index key per block and the current block's raw keys."""
        return (T * 2 * self.G * self.D + (T // self.r + self.r) * self.d_idx) * dtype_bytes


# --- MSA / dense adapters with the same decode interface ----------------------------------------------------------


@dataclass
class MSADecodeCache:
    K: torch.Tensor
    V: torch.Tensor
    KI: torch.Tensor


def _msa_new_cache(c: MSACore, cap: int) -> MSADecodeCache:
    return MSADecodeCache(torch.zeros(1, c.G, cap, c.D), torch.zeros(1, c.G, cap, c.D), torch.zeros(1, cap, c.d_idx))


def _msa_prefill(c: MSACore, cache: MSADecodeCache, h: torch.Tensor, sparse: bool) -> tuple:
    T0 = h.shape[1]
    k, v, ki = c.cache_entries(h, torch.arange(T0))
    cache.K[:, :, :T0], cache.V[:, :, :T0] = k, v
    if sparse:  # dense attention never reads index keys
        cache.KI[:, :T0] = ki
    return k, v, ki


def _msa_write(c: MSACore, cache: MSADecodeCache, h: torch.Tensor, t: int, sparse: bool) -> None:
    pos = torch.tensor([t])
    hn = c.n_kv(h)
    k = c.k_norm(c.k(hn).view(1, 1, c.G, c.D).transpose(1, 2))
    cache.K[:, :, t : t + 1] = rope(k, pos)
    cache.V[:, :, t : t + 1] = c.v(hn).view(1, 1, c.G, c.D).transpose(1, 2)
    if sparse:
        cache.KI[:, t : t + 1] = c.k_idx(c.n_idx(h))


def attn_cache_bytes(core: nn.Module, T: int, sparse: bool, dtype_bytes: int = 2) -> int:
    """Memory that grows with context: K + V, plus the index keys only when the layer is sparse."""
    if isinstance(core, QSACore):
        return core.cache_bytes(T, dtype_bytes) if sparse else T * 2 * core.G * core.D * dtype_bytes
    assert isinstance(core, MSACore)
    return T * (2 * core.G * core.D + (core.d_idx if sparse else 0)) * dtype_bytes


# --- the Qwen3.8-Next layout at flagship size ----------------------------------------------------------------------


class QwenStackLM(nn.Module):
    """bytes -> embed -> [GDN block x gdn_per_attn, attention block] x n_groups -> RMSNorm -> tied head.

    GDN blocks are the flagship's (GDN + SwiGLU, optional q/k/v short conv). The attention block is QSA (`kind`
    "qsa"), MSA ("msa", example 17's MSACore) or dense ("dense": MSACore with sparse off), each with its own SwiGLU,
    reading a K/V cache written from its own input."""

    def __init__(
        self,
        d: int = 96,
        gdn_heads: int = 4,
        gdn_per_attn: int = 3,
        n_groups: int = 1,
        kind: str = "qsa",
        attn_heads: int = 4,
        kv_groups: int = 2,
        d_idx: int = 32,
        msa_block: int = 16,
        msa_topk: int = 4,
        qsa_block: int = 4,
        qsa_blocks: int = 15,
        idx_heads: int = 2,
        conv_size: int = 4,
        vocab: int = 256,
    ):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(vocab, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        lin = lambda i, o: nn.Linear(i, o, bias=False)
        layers: list[nn.Module] = []
        for _ in range(n_groups):
            layers += [StatefulBlock(d, gdn_heads, lin, "gdn", conv_size=conv_size) for _ in range(gdn_per_attn)]
            if kind == "qsa":
                layers.append(QSACore(d, attn_heads, kv_groups, idx_heads, d_idx, qsa_block, qsa_blocks))
            else:
                layers.append(MSACore(d, attn_heads, kv_groups, d_idx, msa_block, msa_topk))
        self.layers = nn.ModuleList(layers)
        self.norm = nn.RMSNorm(d)
        self.sparse = kind != "dense"

    def _is_attn(self, layer) -> bool:
        return isinstance(layer, (QSACore, MSACore))

    def forward(self, tokens: torch.Tensor, kl: bool = False):
        """-> logits, mean KL over attention layers or None, mean attended keys per query."""
        x = self.embed(tokens)
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        kls, att = [], []
        for layer in self.layers:
            if self._is_attn(layer):
                x, k, a = layer(x, layer.cache_entries(x, pos), pos, self.sparse, kl)
                att.append(a)
                if k is not None:
                    kls.append(k)
            else:
                x, _ = layer(x, None)
        logits = self.norm(x) @ self.embed.weight.t()
        return logits, (torch.stack(kls).mean() if kls else None), torch.stack(att).mean()

    def loss(self, x: torch.Tensor, kl_weight: float = 1.0):
        logits, kl, att = self(x[:, :-1], kl=kl_weight > 0)
        ce = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        info = {"ce": ce.item(), "attended": att.item()}
        if kl is None:
            return ce, info
        info["index_kl"] = kl.item()
        return ce + kl_weight * kl, info

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, n_new: int):
        """Greedy, batch 1: a parallel prefill that fills each attention layer's cache, then one GDN step / cache write
        / gathered sparse step per layer and byte. The GDN short conv's history is not carried between PyTorch decode
        calls (as in LeanLM.generate): the cost matches the engine's, the text is not the model's exact output."""
        T0, cap = prompt.shape[1], prompt.shape[1] + n_new
        caches: dict[int, object] = {}
        states: dict[int, object] = {}
        x = self.embed(prompt)
        pos = torch.arange(T0)
        for i, layer in enumerate(self.layers):
            if isinstance(layer, QSACore):
                caches[i] = c = layer.new_cache(cap)
                x, _, _ = layer(x, layer.prefill_cache(c, x), pos, self.sparse)
            elif isinstance(layer, MSACore):
                caches[i] = c = _msa_new_cache(layer, cap)
                x, _, _ = layer(x, _msa_prefill(layer, c, x, self.sparse), pos, self.sparse)
            else:
                x, states[i] = layer(x, None)
        logits = self.norm(x[:, -1:]) @ self.embed.weight.t()
        out, attended, n_att = [], 0, 0
        for step in range(n_new):
            tok = logits.argmax(-1)
            out.append(tok)
            if step == n_new - 1:
                break
            t = T0 + step
            x = self.embed(tok)
            for i, layer in enumerate(self.layers):
                if isinstance(layer, QSACore):
                    c = caches[i]
                    layer.write(c, x, t)
                    x, m = layer.step(x, c, t, self.sparse)
                elif isinstance(layer, MSACore):
                    c = caches[i]
                    _msa_write(layer, c, x, t, self.sparse)
                    x, m = layer.step(x, (c.K, c.V, c.KI), t, self.sparse)
                else:
                    x, states[i] = layer(x, states[i])
                    continue
                attended, n_att = attended + m, n_att + 1
            logits = self.norm(x) @ self.embed.weight.t()
        return torch.cat(out, 1), {"attended_keys_per_step": attended / max(1, n_att), "cache_len": cap}

    def gdn_states(self, prompt: torch.Tensor) -> list:
        x, states = self.embed(prompt), []
        pos = torch.arange(prompt.shape[1])
        for layer in self.layers:
            if self._is_attn(layer):
                x, _, _ = layer(x, layer.cache_entries(x, pos), pos, False)
            else:
                x, s = layer(x, None)
                states.append(s)
        return states

    def cache_bytes(self, T: int, dtype_bytes: int = 2) -> int:
        return sum(attn_cache_bytes(m, T, self.sparse, dtype_bytes) for m in self.layers if self._is_attn(m))


# --- example 17's looped hybrid with QSA ---------------------------------------------------------------------------


class QSAHybridLoopLM(HybridLoopLM):
    """HybridLoopLM (one GDN + attention + SwiGLU block looped 1..R times, K/V written once per byte at loop 0) with
    QSA in place of MSA. Only the attention sublayer and its cache differ."""

    def __init__(
        self,
        d: int = 128,
        gdn_heads: int = 4,
        loops: int = 6,
        attn_heads: int = 4,
        groups: int = 2,
        idx_heads: int = 2,
        d_idx: int = 32,
        block: int = 4,
        n_blocks: int = 15,
        vocab: int = 256,
    ):
        super().__init__(d, gdn_heads, loops, True, attn_heads, groups, d_idx, 16, 4, vocab)
        self.core = QSACore(d, attn_heads, groups, idx_heads, d_idx, block, n_blocks, mlp=False)

    def _attn(self, x, cache, pos, kl):
        return self.core.attn(x, cache, pos, self.sparse, kl)

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, n_new: int, loops: int | None = None):
        R = loops or self.loops
        T0, cap = prompt.shape[1], prompt.shape[1] + n_new
        c = self.core
        cache = c.new_cache(cap)
        e = self.embed(prompt)
        pos = torch.arange(T0)
        x, states, par = e, [], None
        for l in range(R):
            x = self._loop_in(x, e, l)
            x, s = self._gdn(x, None)
            states.append(s)
            if par is None:
                par = c.prefill_cache(cache, x)
            x, _, _ = c.attn(x, par, pos, self.sparse)
            x = self._mlp(x)
        logits = self.norm(x[:, -1:]) @ self.embed.weight.t()
        out, attended = [], 0
        for i in range(n_new):
            tok = logits.argmax(-1)
            out.append(tok)
            if i == n_new - 1:
                break
            t = T0 + i
            e = self.embed(tok)
            x = e
            for l in range(R):
                x = self._loop_in(x, e, l)
                x, states[l] = self._gdn(x, states[l])
                if l == 0:
                    c.write(cache, x, t)
                x, m = c.step_attn(x, cache, t, self.sparse)
                attended += m
                x = self._mlp(x)
            logits = self.norm(x) @ self.embed.weight.t()
        return torch.cat(out, 1), {"attended_keys_per_loop": attended / max(1, (n_new - 1) * R), "cache_len": cap}

    def cache_bytes(self, T: int, dtype_bytes: int = 2) -> int:
        return attn_cache_bytes(self.core, T, self.sparse, dtype_bytes)
