"""Looped MoE with a FiLM hypernetwork: unique first / last blocks, one shared GDN + MoE block looped in the middle.

    e = first_block(embed(bytes))                             unique GDN + SwiGLU
    x = e
    for l in 0..R-1:                                          R random in 1..max_loops while training
        x = norm_in_l(x) + e                       (l > 0)   loop-boundary norm + input re-injection
        x = x + post1(GDN_l(pre1 x))                          shared weights, its own recurrent state per loop
        x = x + post2(MoE(pre2 x | l))                        sandwich norms around both sublayers
    x = last_block(x) -> RMSNorm -> tied head                 unique GDN + SwiGLU

MoE (per loop l): the router reads pre2(x) + loop_emb[l] in FP32, picks top-k experts by softmax score + a per-loop
balancing bias (DeepSeek's aux-loss-free balancing, kept separately for every loop), weights them by their
renormalized softmax scores, and adds a router z-loss. Expert e is a SwiGLU

    y = W_down,e · diag(1 + s) · (silu(W_gate,e x) * W_up,e x)        i.e. W = U · diag(1 + s_t) · V

where s = 0.5 · tanh(H2 silu(H1 x + h_loop[l])) is the hypernetwork's FiLM vector (one entry per expert hidden
unit, shared by the token's experts). H2 is zero-initialized, so s = 0 at the start and the model is exactly a
looped MoE; |s| < 0.5, so no token's weights move more than ±50% from the stored ones.

The same class builds the baselines:
    n_exp = 1                 a dense SwiGLU FFN in the middle (no router)
    n_mid > 1, max_loops = 1  a plain (unlooped) MoE stack
    recipe = False            naive looping: no boundary norm, no re-injection, no sandwich norms
    loop_in = "adapter"       (v2) x = A[norm(x); e] + loop_emb[l] at every pass instead of norm(x) + e
    per_expert = True         (v2) the hypernetwork emits a separate FiLM vector for every expert

Training-time knobs set from outside: `hyper_on` (stage 3 turns the hypernetwork on) and `forward(..., bptt=k)`
(only the last k loops keep gradients). `collect=True` returns the monitoring signals: residual RMS after every
loop, expert load per loop, top-k routing overlap between consecutive loops, |s| and its tanh saturation.
"""

from __future__ import annotations

import itertools
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from lilbits.models.decision import StatefulBlock


def _lin(i: int, o: int) -> nn.Linear:
    return nn.Linear(i, o, bias=False)


def _uniform(*shape: int, fan_in: int) -> nn.Parameter:
    b = 1 / math.sqrt(fan_in)
    return nn.Parameter(torch.empty(*shape).uniform_(-b, b))


class LoopMoE(nn.Module):
    """Top-k MoE of SwiGLU experts (n_exp = 1: a dense SwiGLU), per-loop router bias, optional FiLM hypernetwork."""

    def __init__(
        self, d: int, n_exp: int, hidden: int, k: int, max_loops: int, hyper: int = 0, per_expert: bool = False
    ):
        super().__init__()
        self.E, self.f, self.k = n_exp, hidden, min(k, n_exp)
        self.w_gate = _uniform(n_exp, d, hidden, fan_in=d)
        self.w_up = _uniform(n_exp, d, hidden, fan_in=d)
        self.w_down = _uniform(n_exp, hidden, d, fan_in=hidden)
        if n_exp > 1:
            self.router = _lin(d, n_exp)
            self.router_loop = nn.Parameter(torch.zeros(max_loops, d))  # tells the router which pass it is on
            self.register_buffer("bias", torch.zeros(max_loops, n_exp))  # aux-loss-free balancing, per loop
        self.hyper, self.per_expert = hyper, per_expert and n_exp > 1
        if hyper:
            self.hyp1 = _lin(d, hyper)
            self.hyp_loop = nn.Parameter(torch.randn(max_loops, hyper) * 0.5)
            self.hyp2 = _lin(hyper, hidden * (n_exp if self.per_expert else 1))  # per_expert: one s per expert
            nn.init.zeros_(self.hyp2.weight)  # s = 0 at init: the hypernetwork starts as a no-op
        self.loads: dict[int, torch.Tensor] = {}  # loop -> tokens per expert, from the last forward
        self.keep_probs, self.probs = False, []  # router probabilities per loop, for the diversity loss

    def film(self, x: torch.Tensor, l: int) -> torch.Tensor:
        return 0.5 * torch.tanh(self.hyp2(F.silu(self.hyp1(x) + self.hyp_loop[l])))

    def route(self, x: torch.Tensor, l: int):
        logits = (x.float() + self.router_loop[l].float()) @ self.router.weight.float().t()  # FP32 router
        p = logits.softmax(-1)
        idx = (p + self.bias[l]).topk(self.k, -1).indices  # the bias picks experts, it never weights them
        w = p.gather(-1, idx)
        w = w / w.sum(-1, keepdim=True)
        z = torch.logsumexp(logits, -1).pow(2).mean()
        if self.keep_probs and torch.is_grad_enabled():
            self.probs.append(p)
        return idx, w.to(x.dtype), z

    def forward(self, x: torch.Tensor, l: int, hyper_on: bool, stats: dict | None = None):
        """x: (N, d) normalized. Returns (y, z_loss)."""
        s = self.film(x, l) if (self.hyper and hyper_on) else None
        if stats is not None and s is not None:
            stats.setdefault("s_abs", []).append(s.abs().mean().item())
            stats.setdefault("s_sat", []).append((s.abs() > 0.45).float().mean().item())
        if self.E == 1:
            h = F.silu(x @ self.w_gate[0]) * (x @ self.w_up[0])
            if s is not None:
                h = h * (1 + s)
            return h @ self.w_down[0], x.new_zeros(())
        idx, w, z = self.route(x, l)
        y = torch.zeros_like(x)
        flat = idx.flatten()
        tok = torch.arange(x.shape[0], device=x.device).repeat_interleave(self.k)
        wf = w.flatten()
        counts = torch.bincount(flat, minlength=self.E)
        self.loads[l] = self.loads.get(l, 0) + counts.detach().float()
        order = flat.argsort(stable=True)
        for e, sl in enumerate(torch.split(order, counts.tolist())):
            if not len(sl):
                continue
            t = tok[sl]
            xe = x[t]
            h = F.silu(xe @ self.w_gate[e]) * (xe @ self.w_up[e])
            if s is not None:
                h = h * (1 + (s[t].view(len(t), self.E, self.f)[:, e] if self.per_expert else s[t]))
            y.index_add_(0, t, (h @ self.w_down[e]) * wf[sl, None])
        if stats is not None:
            stats.setdefault("topk", []).append(idx.detach())
            stats.setdefault("load", []).append((counts.float() / counts.sum()).tolist())
        return y, z

    @torch.no_grad()
    def update_bias(self, gamma: float = 1e-3):
        """DeepSeek-V3 aux-loss-free balancing, done per loop: push each loop's bias toward its mean load."""
        if self.E > 1:
            for l, c in self.loads.items():
                self.bias[l] += gamma * torch.sign(c.mean() - c)
        self.loads = {}


class MidBlock(nn.Module):
    """GDN + MoE. recipe=True: sandwich norms (pre and post each sublayer)."""

    def __init__(self, d, heads, n_exp, hidden, k, max_loops, hyper, recipe, per_expert=False, unique_mixers=False):
        super().__init__()
        self.blk = StatefulBlock(d, heads, _lin, "gdn")
        del self.blk.mlp
        # unique_mixers: every loop has its own GDN token mixer; only the MoE FFN is shared across loops
        self.mixers = (
            nn.ModuleList(StatefulBlock(d, heads, _lin, "gdn").mixer for _ in range(max_loops - 1))
            if unique_mixers
            else None
        )
        self.moe = LoopMoE(d, n_exp, hidden, k, max_loops, hyper, per_expert)
        self.recipe = recipe
        if recipe:
            self.post1, self.post2 = nn.RMSNorm(d), nn.RMSNorm(d)

    def forward(self, x, state, l, hyper_on, stats):
        mixer = self.blk.mixer if (self.mixers is None or l == 0) else self.mixers[l - 1]
        y, state = mixer(self.blk.n1(x), initial_state=state, return_state=True)
        x = x + (self.post1(y) if self.recipe else y)
        B, T, d = x.shape
        y, z = self.moe(self.blk.n2(x).reshape(B * T, d), l, hyper_on, stats)
        y = y.view(B, T, d)
        return x + (self.post2(y) if self.recipe else y), state, z


class LoopedMoELM(nn.Module):
    def __init__(
        self,
        d: int = 96,
        heads: int = 4,
        n_exp: int = 8,
        exp_hidden: int = 128,
        k: int = 2,
        max_loops: int = 4,
        n_mid: int = 1,
        hyper: int = 0,
        recipe: bool = True,
        vocab: int = 256,
        loop_in: str = "norm_add",
        per_expert: bool = False,
        unique_mixers: bool = False,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.first = StatefulBlock(d, heads, _lin, "gdn")
        self.mids = nn.ModuleList(
            MidBlock(d, heads, n_exp, exp_hidden, k, max_loops, hyper, recipe, per_expert, unique_mixers)
            for _ in range(n_mid)
        )
        self.last = StatefulBlock(d, heads, _lin, "gdn")
        self.norm = nn.RMSNorm(d)
        self.max_loops, self.recipe = max_loops, recipe
        self.loop_in = loop_in if (recipe and max_loops > 1) else "none"
        if self.loop_in == "norm_add":
            self.norm_in = nn.ModuleList(nn.RMSNorm(d) for _ in range(max_loops - 1))
        elif self.loop_in == "adapter":
            # Huginn-style: every pass (loop 0 too) reads [norm(state); e] through one learned adapter, initialized
            # to state + e, plus a per-loop embedding on the hidden state so each pass runs a different function
            self.norm_in = nn.RMSNorm(d)
            self.adapter = _lin(2 * d, d)
            with torch.no_grad():
                self.adapter.weight.copy_(torch.cat([torch.eye(d), torch.eye(d)], 1))
            self.loop_emb = nn.Parameter(torch.zeros(max_loops, d))
        self.hyper_on = hyper > 0

    def forward(
        self,
        tokens: torch.Tensor,
        states: list | None = None,
        loops: int | None = None,
        bptt: int | None = None,
        collect: bool = False,
    ):
        """Returns (logits, states, z_loss, stats). states = [first, [[mid states] per loop], last]."""
        R = loops or self.max_loops
        st = states or [None, [None] * R, None]
        stats: dict | None = {"resid_rms": []} if collect else None
        x, s_first = self.first(self.embed(tokens), st[0])
        e = x
        loop_states, zs = [], []
        n_free = R - bptt if (bptt and self.training) else 0  # earlier loops run without gradients
        for l in range(R):
            with torch.no_grad() if l < n_free else nullcontext():
                lm = min(l, self.max_loops - 1)
                if self.loop_in == "adapter":
                    x = self.adapter(torch.cat([self.norm_in(x) if l else torch.zeros_like(x), e], -1))
                    x = x + self.loop_emb[lm]
                elif l and self.loop_in == "norm_add":
                    x = self.norm_in[lm - 1](x) + e
                ls = (st[1][l] if l < len(st[1]) else None) or [None] * len(self.mids)
                new = []
                for blk, s in zip(self.mids, ls, strict=True):
                    x, s, z = blk(x, s, lm, self.hyper_on, stats)
                    new.append(s)
                    zs.append(z)
                loop_states.append(new)
                if stats is not None:
                    stats["resid_rms"].append(x.pow(2).mean().sqrt().item())
        x, s_last = self.last(x, st[2])
        logits = self.norm(x) @ self.embed.weight.t()
        z = torch.stack(zs).mean() if zs else x.new_zeros(())
        return logits, [s_first, loop_states, s_last], z, stats

    def loss(
        self,
        x: torch.Tensor,
        loops: int | None = None,
        bptt: int | None = None,
        z_weight: float = 1e-3,
        div_weight: float = 0.0,
    ):
        """div_weight > 0: penalize router agreement between consecutive loops, mean_t sum_e p_l(e) p_l+1(e)
        (uniform routing scores 1 / n_exp), over the loops that keep gradients."""
        moes = self.moes() if div_weight > 0 else []
        for m in moes:
            m.keep_probs, m.probs = True, []
        logits, _, z, _ = self(x[:, :-1], loops=loops, bptt=bptt)
        ce = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        loss, info = ce + z_weight * z, {"ce": ce.item(), "z": z.item()}
        pairs = [(a * b).sum(-1).mean() for m in moes for a, b in itertools.pairwise(m.probs)]
        for m in moes:
            m.keep_probs, m.probs = False, []
        if pairs:
            div = torch.stack(pairs).mean()
            loss = loss + div_weight * div
            info["route_agree"] = div.item()
        return loss, info

    def moes(self) -> list[LoopMoE]:
        return [b.moe for b in self.mids]

    def active_params_per_byte(self, loops: int | None = None) -> int:
        """Weights read per byte (matmul MACs per byte): embed head, first, last, and R x (GDN + k active experts)."""
        R = loops or self.max_loops
        n = lambda m: sum(p.numel() for p in m.parameters())
        mid = 0
        for b in self.mids:
            m = b.moe
            mid += n(b.blk) + m.k * 3 * m.w_gate.shape[1] * m.f
            if m.E > 1:
                mid += m.router.weight.numel()
            if m.hyper and self.hyper_on:
                mid += m.hyp1.weight.numel() + m.hyp2.weight.numel()
            if self.loop_in == "adapter":
                mid += self.adapter.weight.numel()
        return self.embed.weight.numel() + n(self.first) + n(self.last) + R * mid

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, n_new: int, loops: int | None = None):
        logits, states, _, _ = self(prompt, loops=loops)
        out = []
        for _ in range(n_new):
            tok = logits[:, -1:].argmax(-1)
            out.append(tok)
            logits, states, _, _ = self(tok, states, loops=loops)
        return torch.cat([prompt, *out], 1), states


@torch.no_grad()
def tie_into_loop(src: LoopedMoELM, dst: LoopedMoELM) -> None:
    """Stage-A conversion: a plain MoE with n_mid unique GDN + MoE blocks (n_exp / n_mid experts each) becomes the
    shared looped block. Embedding, first and last blocks are copied; the GDN mixer and norms are averaged over the
    unique blocks; the experts (and their router rows) are concatenated, so no expert's weights are lost. The
    looped model's new parts (adapter, loop embeddings, sandwich post-norms, hypernetwork) keep their no-op init."""
    dst.embed.load_state_dict(src.embed.state_dict())
    dst.first.load_state_dict(src.first.state_dict())
    dst.last.load_state_dict(src.last.state_dict())
    dst.norm.load_state_dict(src.norm.state_dict())
    blk = dst.mids[0]
    for name, p in blk.named_parameters():
        if not name.startswith("moe."):  # GDN mixer, pre / post norms
            p.copy_(torch.stack([dict(b.named_parameters())[name] for b in src.mids]).mean(0))
    m = blk.moe
    m.router_loop.copy_(torch.stack([b.moe.router_loop[0] for b in src.mids]).mean(0).expand_as(m.router_loop))
    for w in ("w_gate", "w_up", "w_down"):
        getattr(m, w).copy_(torch.cat([getattr(b.moe, w) for b in src.mids]))
    m.router.weight.copy_(torch.cat([b.moe.router.weight for b in src.mids]))
    m.bias.zero_()


def routing_overlap(topk: list[torch.Tensor], n_mid: int) -> list[float]:
    """Mean |experts(loop l) ∩ experts(loop l+1)| / k per token, for each consecutive loop pair (first mid block)."""
    per_loop = topk[::n_mid]
    out = []
    for a, b in itertools.pairwise(per_loop):
        k = a.shape[-1]
        out.append(((a[:, :, None] == b[:, None, :]).any(-1).float().sum(-1) / k).mean().item())
    return out
