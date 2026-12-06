"""Causal Grassmann mixing (Zhang Chong 2025, "Attention Is Not What You Need", arXiv:2512.19428).

Attention-free token mixing. Each token's hidden state is reduced to z_t in R^r; for every offset D in a fixed set
the 2-D subspace span(z_{t-D}, z_t) (a point on the Grassmannian Gr(2, r)) is encoded by its Plücker coordinates
p_ij = z_{t-D,i} z_{t,j} - z_{t-D,j} z_{t,i} (i < j, C(r, 2) of them), L2-normalized, averaged over the valid
offsets, projected back to R^d and fused with h_t by a learned sigmoid gate:

    g_t = W_plu mean_D( p_hat_t(D) ) + b         alpha_t = sigmoid(W_gate [h_t; g_t])
    out_t = alpha_t * h_t + (1 - alpha_t) * g_t

Causality: the paper pairs z_t with z_{t+D} (positions to the right) and still calls it causal. For next-token LM
that reads the future, so here every pair looks back: (z_{t-D}, z_t). `future=True` reproduces the paper's pairing
(tests/test_grassmann.py shows it leaks).

W_plu is shared across offsets (as in the paper), so the projection of the mean equals the mean of the projections.
The default `fused` path goes further and never forms a Plücker vector per offset (see GrassmannMixer.fused): the
result is the same up to float rounding, and training is ~6x faster on CPU than the explicit path (reference=True).

Decode state: the last max(offsets) reduced vectors z per layer, (B, K, r), plus how many of them are real. It has a
fixed size like a recurrent state, and the receptive field is n_layers x max(offsets) tokens.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

PAPER_OFFSETS = (1, 2, 4, 8, 12, 16)


def plucker(u: torch.Tensor, v: torch.Tensor, iu: torch.Tensor, ju: torch.Tensor) -> torch.Tensor:
    """(..., r), (..., r) -> (..., C(r,2)): the 2x2 minors u_i v_j - u_j v_i for i < j (iu, ju from triu_indices)."""
    return u[..., iu] * v[..., ju] - u[..., ju] * v[..., iu]


class GrassmannMixer(nn.Module):
    """x (B, T, d) -> mixed (B, T, d), the gated fusion of x with its local Grassmann features (no residual added:
    the gate already keeps alpha * x). state: (z history (B, K, r), number of real entries) or None."""

    def __init__(
        self,
        d_model: int,
        rank: int = 32,
        offsets: tuple[int, ...] = PAPER_OFFSETS,
        eps: float = 1e-6,
        rel_eps: float = 1e-3,
        future: bool = False,
        reference: bool = False,
        per_offset: bool = False,
    ):
        super().__init__()
        assert rank >= 2 and offsets and min(offsets) >= 1
        self.rank, self.offsets, self.eps, self.future = rank, tuple(offsets), eps, future
        # |p| is normalized by max(|p|, rel_eps |u| |v|, eps): the paper's plain eps makes nearly parallel pairs
        # (repeated bytes give identical z) ill-conditioned, so float rounding picks a random unit Plücker vector.
        # With rel_eps, pairs within ~rel_eps radians of parallel fade to 0 instead.
        self.rel_eps = rel_eps
        self.reference = reference  # True: the paper's explicit per-offset Plücker vectors (slow, for checking)
        self.K = max(self.offsets)
        self.red = nn.Linear(d_model, rank)
        C = rank * (rank - 1) // 2
        # per_offset: one W_plu per offset (not in the paper). With the paper's shared W_plu, mean_D W p_D =
        # W p(u_t, z_t) for a single weighted sum u_t of the past z's: the layer cannot tell which offset said what.
        self.per_offset = per_offset
        self.plu = nn.Linear(C, d_model)
        if per_offset:
            self.plu_extra = nn.Parameter(torch.randn(len(self.offsets) - 1, d_model, C) / C**0.5)
        self.gate = nn.Linear(2 * d_model, d_model)
        iu, ju = torch.triu_indices(rank, rank, 1)
        self.register_buffer("iu", iu, persistent=False)
        self.register_buffer("ju", ju, persistent=False)
        self.register_buffer("D", torch.tensor(self.offsets), persistent=False)

    def _partners(self, z: torch.Tensor, state):
        """-> list of (partner (B, T, r), valid (T,)) per offset, and the new state."""
        B, T, r = z.shape
        K = self.K
        hist, seen = state if state is not None else (z.new_zeros(B, K, r), 0)
        full = torch.cat([hist, z], 1)  # index K + t is position t of this call
        t = torch.arange(T, device=z.device)
        out = []
        for D in self.offsets:
            if self.future:  # the paper's (z_t, z_{t+D}): reads ahead. Only for the leakage test.
                out.append((F.pad(z[:, D:], (0, 0, 0, D)), (t + D < T).to(z.dtype)))
            else:  # partner must be a real token, not the zero padding before the start
                out.append((full[:, K - D : K - D + T], (t - D >= -min(seen, K)).to(z.dtype)))
        return out, (full[:, -K:], seen + T)

    def features(self, z: torch.Tensor, state=None) -> tuple[torch.Tensor, tuple]:
        """Reference path, as written in the paper: z (B, T, r) -> g (B, T, d), the projected mean of the normalized
        Plücker vectors over the valid offsets, new state. (Future mode pairs (z_t, z_{t+D}); past mode
        (z_{t-D}, z_t).)"""
        pairs, new_state = self._partners(z, state)
        ps, cnt = [], z.new_zeros(z.shape[1])
        for other, valid in pairs:
            p = plucker(z, other, self.iu, self.ju) if self.future else plucker(other, z, self.iu, self.ju)
            floor = (self.rel_eps * other.norm(dim=-1, keepdim=True) * z.norm(dim=-1, keepdim=True)).clamp_min(self.eps)
            ps.append(p / torch.maximum(p.norm(dim=-1, keepdim=True), floor) * valid[:, None])
            cnt = cnt + valid
        if self.per_offset:  # project each offset with its own W, average, one bias
            Ws = [self.plu.weight, *self.plu_extra]
            g = sum(p @ W.t() for p, W in zip(ps, Ws, strict=True))
            return g / cnt.clamp_min(1)[:, None] + self.plu.bias, new_state
        return self.plu(sum(ps) / cnt.clamp_min(1)[:, None]), new_state

    def _bilinear(self) -> torch.Tensor:
        """W_plu as the antisymmetric bilinear form, (d, n_W * r * r). Cached outside training (decode calls it per
        byte); the cache key is the weights' version counters, so an in-place update rebuilds it."""
        ws = [self.plu.weight, self.plu_extra] if self.per_offset else [self.plu.weight]
        key = tuple((w.data_ptr(), w._version) for w in ws)
        if not self.training and not torch.is_grad_enabled() and getattr(self, "_A_key", None) == key:
            return self._A
        r, d = self.rank, self.plu.out_features
        W = torch.cat([self.plu.weight[None], self.plu_extra]) if self.per_offset else self.plu.weight[None]
        A = W.new_zeros(W.shape[0], d, r, r)
        A[..., self.iu, self.ju] = W
        A = (A - A.transpose(-1, -2)).transpose(0, 1).flatten(1)
        if not self.training and not torch.is_grad_enabled():
            self._A, self._A_key = A, key
        return A

    def fused(self, z: torch.Tensor, state=None) -> tuple[torch.Tensor, tuple]:
        """Same g_t as features(z) without materializing a Plücker vector per offset. Every pair shares z_t, so
        mean_D c_D p(z_{t-D}, z_t) = p(u_t, z_t) with u_t = sum_D c_D w_D, c_D = valid / (|p_D| n_t) and w_D the part
        of z_{t-D} orthogonal to z_t (the same plane, so the same p; it keeps near-parallel pairs from cancelling
        catastrophically), and |p_D| = |w_D| |z_t|. Then W_plu p(u, z) = the bilinear
        form u^T A z with A the antisymmetric (r, r, d) expansion of W_plu: one (r^2 x d) matmul per token.
        per_offset: one u per offset and one A per offset, (n_offsets r^2 x d)."""
        other, valid, new_state = self._stacked(z, state)  # (B, T, m, r), (T, m)
        zz = (z * z).sum(-1, keepdim=True)  # (B, T, 1)
        proj = torch.einsum("btmr,btr->btm", other, z) / zz.clamp_min(self.eps**2)
        w = other - proj[..., None] * z[..., None, :]  # component orthogonal to z_t
        zn = zz.sqrt()
        pn = w.norm(dim=-1) * zn  # |p(z_{t-D}, z_t)|
        floor = (self.rel_eps * other.norm(dim=-1) * zn).clamp_min(self.eps)
        c = valid / valid.sum(-1, keepdim=True).clamp_min(1) / torch.maximum(pn, floor)
        u = w * (-c if self.future else c)[..., None]  # p(z, w) = -p(w, z)
        if not self.per_offset:
            u = u.sum(-2, keepdim=True)
        g = (u.unsqueeze(-1) * z[..., None, None, :]).flatten(-3) @ self._bilinear().t() + self.plu.bias
        return g, new_state

    def _stacked(self, z: torch.Tensor, state):
        """All offsets' partners in one gather: (B, T, m, r), valid (T, m), new state."""
        B, T, r = z.shape
        K = self.K
        t = torch.arange(T, device=z.device)[:, None]
        hist, seen = state if state is not None else (z.new_zeros(B, K, r), 0)
        full = torch.cat([hist, z], 1)  # index K + t is position t of this call
        if self.future:  # the paper's (z_t, z_{t+D}), for the leakage test: index z padded with K zeros at the end
            idx = t + self.D
            other, valid = F.pad(z, (0, 0, 0, K))[:, idx], (idx < T).to(z.dtype)
        else:  # partner must be a real token, not the zero padding before the start
            other, valid = full[:, K + t - self.D], (t - self.D >= -min(seen, K)).to(z.dtype)
        return other, valid, (full[:, -K:], seen + T)

    def forward(self, x: torch.Tensor, state=None, return_state: bool = False):
        z = self.red(x)
        if self.reference:
            g, new_state = self.features(z, state)
        else:
            g, new_state = self.fused(z, state)
        alpha = torch.sigmoid(self.gate(torch.cat([x, g], -1)))
        out = alpha * x + (1 - alpha) * g
        return (out, new_state) if return_state else out
