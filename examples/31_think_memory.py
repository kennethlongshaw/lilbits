"""One memory read per latent thought, with a halt head choosing how many thoughts (hops) to take.

Example 28 read the memory inside a fixed depth loop that every patch pays for, and did not chain two hops (3%). Here
the reads go into the latent thinking steps of SpaceHNetConfig.think: at the answer marker the main network takes K
extra steps whose inputs are its own previous outputs; each thought's input also gets a memory read queried by the
previous output (`think_read_fn`), so thought 1 can fetch "Ross friend -> Ana" and thought 2 "Ana adores -> pandas".
The halt head is supervised to stop once a question's hops are done (one-hop / link: 1 thought, two-hop: 2), and
evaluation compares fixed K = 0..3 against K chosen by the halt head.

Memory: example 28's encoded keys and values (byte encoder, up-projected), top-k reads, fresh world every step,
evaluation on known names (single-vector values cannot spell unseen names, example 28 / 30).

    uv run --extra fast python examples/31_think_memory.py runs/par/h8/s12.pt runs/thinkmem/a
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location("ex28", Path(__file__).with_name("28_looped_memory.py"))
ex28 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex28)
ex25, ex20, ex26 = ex28.ex25, ex28.ex20, ex28.ex26

HOPS = {"hop1": 1, "link": 1, "hop2": 2}


def attach(model, keys: list[str], vals: list[str], reads: list | None, topk: int):
    K = F.normalize(model.rd.k(ex25.encode_values(model, [k.encode() for k in keys])).float(), dim=-1)
    V = ex25.encode_values(model, [v.encode() for v in vals])

    def read(q):
        q = q.float()
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)
        lg = model.rd.scale * q @ K.T
        if reads is not None:
            reads.append(torch.log_softmax(lg, -1))  # the retrieval loss sees every key
        if topk and topk < K.shape[0]:
            kth = lg.topk(topk, -1).values[..., -1:]
            lg = lg.masked_fill(lg < kth, float("-inf"))
        return torch.softmax(lg, -1) @ V

    def fin(x, pid, n, u):
        pad = (u == 0).all(-1, keepdim=True)
        return read(model.rd.q_in(torch.where(pad, u.detach(), u).float()))

    fin.wants_u = True
    model.fact_fn = fin
    model.think_read_fn = lambda prev: read(model.rd.q_loop(prev.float()))


def batch_tensors(qs, dev):
    eps = [ex26.episode(p, ans) for _, p, ans, _ in qs]
    L = max(len(b) for b, _ in eps)
    x = torch.zeros(len(eps), L, dtype=torch.long)
    msk = torch.zeros(len(eps), L - 1)
    for i, (b, mk) in enumerate(eps):
        x[i, : len(b)] = torch.tensor(list(b))
        msk[i, : len(b) - 1] = torch.tensor(mk[1:], dtype=torch.float)
    return x.to(dev), msk.to(dev)


@torch.no_grad()
def halt_choice(model, qs, kmax: int, dev) -> list[int]:
    """Thoughts per question: the first j in 0..kmax whose halt logit (after j thoughts) is > 0, else kmax."""
    out = []
    for c in range(0, len(qs), 64):
        part = qs[c : c + 64]
        x, _ = batch_tensors(part, dev)
        model.think_k = kmax
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            _, st = model(x[:, :-1])
        hl = torch.cat([st["halt0_logits"][:, None], st["halt_logits"]], 1).float()  # (B, kmax + 1)
        stop = hl > 0
        j = torch.where(stop.any(1), stop.float().argmax(1), torch.full_like(stop[:, 0], kmax, dtype=torch.long))
        out += j.tolist()
    return out


@torch.no_grad()
def accuracy(model, qs, ks: list[int], dev) -> list[bool]:
    ok = [False] * len(qs)
    for K in sorted(set(ks)):
        idx = [i for i, k in enumerate(ks) if k == K]
        model.think_k = K
        got = ex26.generate(model, [qs[i][1] for i in idx], 16)
        for i, g in zip(idx, got):
            ok[i] = g == qs[i][2]
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--negatives", type=int, default=256)
    ap.add_argument("--kmax", type=int, default=3)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--aux", type=float, default=0.1)
    ap.add_argument("--halt-w", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-eval", type=int, default=600)
    ap.add_argument("--eval-table", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=250)
    a = ap.parse_args()
    from reasoning_gym.cognition import needle_data as d

    r = random.Random(0)
    names = r.sample([n for n in d.NAMES if " " not in n and n.isalpha()], 1200)[:1000]
    verbs = [v for v in d.VERBS if " " not in v]
    things = [s for s in d.SUBJECTS if " " not in s]
    dev = ex20.device()
    ck = torch.load(a.src, weights_only=False, map_location="cpu")
    model = ex20.build({**ck["cfg"], "think": True, "fact_memory": True})
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected, unexpected
    model.rd = ex28.Reader(model.cfg.d_main)
    model = model.to(dev)
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    rng = random.Random(1)
    t0, log = time.perf_counter(), []
    model.train()
    for step in range(1, a.steps + 1):
        qs, ents = ex28.world(rng, names, verbs, things, a.rows)
        _, noise = ex28.world(rng, names, verbs, things, a.negatives)
        for k, v in noise.items():
            ents.setdefault(k, v)
        keys = list(ents)
        kid = {k: i for i, k in enumerate(keys)}
        reads: list[torch.Tensor] = []
        attach(model, keys, [ents[k] for k in keys], reads, a.topk)
        x, msk = batch_tensors(qs, dev)
        model.think_k = a.kmax
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits, st = model(x[:, :-1])
        ce = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
        lm = (ce * msk).sum() / msk.sum()
        # retrieval: every needed entry should be the best match of some read (input read at any patch, or a thought)
        B = len(qs)
        lp = [r_.flatten(1, -2) if r_.dim() == 3 else r_[:, None] for r_ in reads]  # (B, *, E)
        lp = torch.cat(lp, 1)
        rows_, ents_ = zip(*[(i, kid[k]) for i, q in enumerate(qs) for k in q[3]])
        sel = lp[torch.tensor(rows_, device=dev), :, torch.tensor(ents_, device=dev)]
        aux = -torch.logsumexp(sel, 1).mean()
        # halt: after j thoughts, stop iff j >= the question's hops
        need = torch.tensor([HOPS[q[0]] for q in qs], device=dev)
        hl = torch.cat([st["halt0_logits"][:, None], st["halt_logits"]], 1).float()
        tgt = (torch.arange(a.kmax + 1, device=dev)[None] >= need[:, None]).float()
        halt = F.binary_cross_entropy_with_logits(hl, tgt)
        loss = lm + a.aux * aux + a.halt_w * halt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 100) * max(0.1, 1 - step / a.steps)
        opt.step()
        if step % a.log_every == 0:
            row = {"step": step, "lm": round(lm.item(), 4), "aux": round(aux.item(), 3), "halt": round(halt.item(), 3),
                   "s": round(time.perf_counter() - t0)}  # fmt: skip
            log.append(row)
            print(json.dumps(row), flush=True)

    model.eval()
    re = random.Random(2)
    qs, ents = ex28.world(re, names, verbs, things, a.n_eval)
    _, noise = ex28.world(re, names, verbs, things, a.eval_table)
    for k, v in noise.items():
        ents.setdefault(k, v)
    keys = list(ents)
    res = {"entries": len(keys)}
    with torch.no_grad():
        attach(model, keys, [ents[k] for k in keys], None, a.topk)
        for K in range(a.kmax + 1):
            ok = accuracy(model, qs, [K] * len(qs), dev)
            for kind in HOPS:
                idx = [i for i, q in enumerate(qs) if q[0] == kind]
                res[f"K{K}_{kind}"] = round(sum(ok[i] for i in idx) / max(1, len(idx)), 4)
        ks = halt_choice(model, qs, a.kmax, dev)
        ok = accuracy(model, qs, ks, dev)
        for kind in HOPS:
            idx = [i for i, q in enumerate(qs) if q[0] == kind]
            res[f"halt_{kind}"] = round(sum(ok[i] for i in idx) / max(1, len(idx)), 4)
            res[f"halt_{kind}_mean_thoughts"] = round(sum(ks[i] for i in idx) / max(1, len(idx)), 3)
        model.fact_fn = model.think_read_fn = None
        ok = accuracy(model, qs, [a.kmax] * len(qs), dev)
        idx = [i for i, q in enumerate(qs) if q[0] == "hop2"]
        res["hop2_no_table"] = round(sum(ok[i] for i in idx) / max(1, len(idx)), 4)
    print(json.dumps(res), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "result.json").write_text(json.dumps({"args": vars(a), "result": res, "log": log}, indent=1))


if __name__ == "__main__":
    main()
