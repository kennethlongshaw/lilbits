"""Byte LMs for the Causal Grassmann vs attention comparison (examples/20_grassmann_lm.py).

Both follow the paper's backbone (arXiv:2512.19428, sec. 3): tied byte embedding + learned absolute positions, N
post-LayerNorm layers with a GELU FFN of width 4d, final LayerNorm, tied head. Only the mixing step differs:

    grassmann   h_hat = LN(GrassmannMixer(h))          (the gate keeps alpha * h, so no separate residual)
    attention   h_hat = LN(h + MHA(h))                 (standard post-LN decoder layer)
    both        h'    = LN(h_hat + FFN(h_hat))

Inference state per layer: Grassmann keeps the last max(offsets) reduced vectors (fixed size); attention keeps a
growing K/V cache. `forward(tokens, states)` covers prefill (states None) and cached decode.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from lilbits.mixers.grassmann import PAPER_OFFSETS, GrassmannMixer


def ffn(d: int, mult: int = 4) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Linear(mult * d, d))


class CachedAttention(nn.Module):
    """Causal multi-head attention with a K/V cache: prefill from empty, or any T with a cache (bottom-right mask)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0
        self.h = n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, cache=None):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in self.qkv(x).split(C, -1))
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        S = k.shape[2]
        if S == T:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k, v)
        else:  # query i sits at absolute position S - T + i
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(B, T, C)), (k, v)


class GrassmannLayer(nn.Module):
    """prenorm=False: the paper's post-LN layer. prenorm=True: a pre-norm residual layer, h + (mix(x) - x) with
    x = LN(h) (the gate's update (1 - alpha)(g - x) is added to the residual stream), then h + FFN(LN(h))."""

    def __init__(self, d: int, rank: int, offsets, dropout=0.0, future=False, prenorm=False, per_offset=False):
        super().__init__()
        self.mix = GrassmannMixer(d, rank, offsets, future=future, per_offset=per_offset)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = ffn(d)
        self.drop = nn.Dropout(dropout)
        self.prenorm = prenorm

    def forward(self, h, state=None):
        if self.prenorm:
            x = self.ln1(h)
            m, state = self.mix(x, state, return_state=True)
            h = h + self.drop(m - x)
            return h + self.drop(self.ffn(self.ln2(h))), state
        m, state = self.mix(h, state, return_state=True)
        hh = self.drop(self.ln1(m))
        return self.ln2(hh + self.drop(self.ffn(hh))), state


class AttentionLayer(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float = 0.0, prenorm: bool = False):
        super().__init__()
        self.attn = CachedAttention(d, n_heads)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = ffn(d)
        self.drop = nn.Dropout(dropout)
        self.prenorm = prenorm

    def forward(self, h, cache=None):
        if self.prenorm:
            a, cache = self.attn(self.ln1(h), cache)
            h = h + self.drop(a)
            return h + self.drop(self.ffn(self.ln2(h))), cache
        a, cache = self.attn(h, cache)
        hh = self.ln1(h + self.drop(a))
        return self.ln2(hh + self.drop(self.ffn(hh))), cache


class ByteLM(nn.Module):
    """mixer: "grassmann" or "attention"; prenorm: pre-norm residual layers instead of the paper's post-LN;
    per_offset: one Plücker projection per offset. states: (start position, per-layer states) or None."""

    def __init__(
        self,
        mixer: str = "grassmann",
        d: int = 128,
        n_layers: int = 6,
        n_heads: int = 4,
        rank: int = 32,
        offsets=PAPER_OFFSETS,
        max_len: int = 1024,
        vocab: int = 256,
        dropout: float = 0.0,
        future: bool = False,
        prenorm: bool = False,
        per_offset: bool = False,
    ):
        super().__init__()
        self.mixer = mixer
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        if mixer == "grassmann":
            # offsets: one tuple for every layer, or a list of tuples (one per layer, the paper's deep schedule)
            per = offsets if isinstance(offsets, list) else [tuple(offsets)] * n_layers
            self.layers = nn.ModuleList(GrassmannLayer(d, rank, o, dropout, future, prenorm, per_offset) for o in per)
        elif mixer == "attention":
            self.layers = nn.ModuleList(AttentionLayer(d, n_heads, dropout, prenorm) for _ in range(n_layers))
        else:
            raise ValueError(f"unknown mixer {mixer!r}")
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens: torch.Tensor, states=None):
        start, per = states if states is not None else (0, [None] * len(self.layers))
        T = tokens.shape[1]
        h = self.embed(tokens) + self.pos(torch.arange(start, start + T, device=tokens.device))
        new = []
        for layer, s in zip(self.layers, per, strict=True):
            h, s = layer(h, s)
            new.append(s)
        return self.norm(h) @ self.embed.weight.t(), (start + T, new)

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T+1) bytes -> mean next-byte cross-entropy (nats)."""
        logits, _ = self(x[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, n_new: int) -> torch.Tensor:
        logits, st = self(prompt)
        out = []
        for _ in range(n_new):
            tok = logits[:, -1:].argmax(-1)
            out.append(tok)
            logits, st = self(tok, st)
        return torch.cat(out, 1)


def state_bytes(states) -> int:
    """Bytes held by an inference state (Grassmann z history or attention K/V cache)."""
    total = 0
    for s in states[1]:
        for t in s:
            if isinstance(t, torch.Tensor):
                total += t.numel() * t.element_size()
    return total
