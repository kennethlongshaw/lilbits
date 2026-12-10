"""Looped lookup: the space H-Net's main network loops, and every loop reads the key-value store again.

Two-hop facts must be answered with no written intermediate step:

    entries   "Ross friend" -> "Ana"        "Ana adores" -> "pandas"
    question  "Complete: the friend of Ross adores"  ->  "pandas"

Keys and values are text, encoded by the model (examples/27_encoded_keys.py): a key is projected to a key vector, a
value is the byte encoder's state after reading it, up-projected like a main input. Reads are attention over all keys:
    input read   query from the main input u (SpaceHNetConfig.fact_memory, as in example 27)
    loop reads   with main_loops > 1, before every extra pass the query comes from the previous pass's output z
                 (SpaceHNetConfig.loop_memory), so pass 2 can look up "Ana adores" after pass 1 read "Ana".
Every training step draws a fresh world (who is whose friend, who adores what), so nothing can be memorized; a
retrieval loss asks some read of each row to attend to each entry it needs. Arms:
    loops1          main_loops 1: one read at the input
    loops3_noread   main_loops 3, the loops do not read (depth alone)
    loops3_read     main_loops 3, every loop reads
Evaluated on a fresh world of names never trained on: two-hop, one-hop, and link ("the friend of Ross is" -> Ana).

    uv run --extra fast python examples/28_looped_memory.py runs/par/h8/s12.pt runs/loopmem/a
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
from torch import nn

_spec = importlib.util.spec_from_file_location("ex26", Path(__file__).with_name("26_transition_memory.py"))
ex26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex26)
ex25, ex20 = ex26.ex25, ex26.ex20

RELS = ["friend", "boss", "sister", "neighbor"]


class Reader(nn.Module):
    """`heads` independent lookups per read (parallel), each with its own query. Like multi-head attention, head h's
    value is projected to d / heads and the heads are concatenated, so the parameter count does not grow with heads."""

    def __init__(self, d: int, dk: int = 128, heads: int = 1):
        super().__init__()
        self.h, self.dk = heads, dk
        self.k = nn.Linear(d, dk, bias=False)
        self.q_in = nn.Linear(d, dk * heads, bias=False)  # from the main input u
        self.q_loop = nn.Linear(d, dk * heads, bias=False)  # from a main pass's output z
        self.scale = nn.Parameter(torch.tensor(10.0))
        self.mix = nn.Parameter(torch.randn(heads, d, d // heads) * d**-0.5) if heads > 1 else None


def attach(model, keys: list[str], vals: list[str], reads: list | None):
    """Set the model's input and loop reads over these entries. Every read's attention is appended to `reads`."""
    K = F.normalize(model.rd.k(ex25.encode_values(model, [k.encode() for k in keys])), dim=-1)
    V = ex25.encode_values(model, [v.encode() for v in vals])

    def read(q):
        q = q.float().unflatten(-1, (model.rd.h, model.rd.dk))  # (B, n, H, dk)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)  # (F.normalize's gradient is NaN at 0: padding)
        lg = model.rd.scale * q @ K.T
        att = torch.softmax(lg, -1)
        if reads is not None:
            reads.append(att)  # (B, n, H, E): the retrieval loss sees every key, so a missed key still gets gradient
        if model.topk and model.topk < K.shape[0]:  # read only the k best keys per head
            kth = lg.topk(model.topk, -1).values[..., -1:]
            att = torch.softmax(lg.masked_fill(lg < kth, float("-inf")), -1)
        v = att @ V  # (B, n, H, d)
        if model.rd.mix is None:
            return v[..., 0, :]
        return torch.einsum("bnhd,hde->bnhe", v, model.rd.mix).flatten(-2)

    def fin(x, pid, n, u):
        return read(model.rd.q_in(u.float()))

    fin.wants_u = True
    model.fact_fn = fin
    def floop(z):
        pad = (z == 0).all(-1, keepdim=True)  # padding patches stay exactly zero through the stack: no gradient there
        return read(model.rd.q_loop(torch.where(pad, z.detach(), z).float()))

    model.loop_fn = floop if model.loop_reads else None


MIX = {"hop2": 0.5, "hop1": 0.25, "link": 0.25}


def world(rng: random.Random, names: list[str], verbs: list[str], things: list[str], rows: int, compare=False):
    """`rows` questions (prompt, answer, needed entry ids) over a fresh world, and its entries (key, value)."""
    entries: dict[str, str] = {}
    qs = []
    for _ in range(rows):
        a, b = rng.sample(names, 2)
        r, v, t = rng.choice(RELS), rng.choice(verbs), rng.choice(things)
        kind = rng.choices(list(MIX), weights=list(MIX.values()))[0]
        if kind == "hop2":  # two-hop
            entries[f"{a} {r}"] = b
            entries[f"{b} {v}"] = t
            qs.append(("hop2", f"Complete: the {r} of {a} {v}", t, [f"{a} {r}", f"{b} {v}"]))
        elif kind == "hop1":  # one-hop
            entries[f"{a} {v}"] = t
            qs.append(("hop1", f"Complete: {a} {v}", t, [f"{a} {v}"]))
        elif kind == "link":
            entries[f"{a} {r}"] = b
            qs.append(("link", f"Complete: the {r} of {a} is", b, [f"{a} {r}"]))
        if compare and rng.random() < 0.5:  # compare: two facts needed at the same point
            c, e = rng.sample(names, 2)
            t2 = t if rng.random() < 0.5 else rng.choice([x for x in things if x != t])
            entries[f"{c} {v}"], entries[f"{e} {v}"] = t, t2
            qs.append(("cmp", f"Complete: {c} {v} and {e} {v}, same or different", "same" if t2 == t else
                       "different", [f"{c} {v}", f"{e} {v}"]))
    # a key written twice keeps its last value: drop questions whose entries were overwritten
    qs = [q for q in qs if all(entries.get(k) is not None for k in q[3])]
    ok = []
    for kind, p, ans, need in qs:
        if kind == "hop2":
            if entries[need[0]] != need[1].split()[0] or entries[need[1]] != ans:
                continue
        elif kind == "cmp":
            if ("same" if entries[need[0]] == entries[need[1]] else "different") != ans:
                continue
        elif entries[need[0]] != ans:
            continue
        ok.append((kind, p, ans, need))
    return ok, entries


def run(a, ck, arm: str, names, new_names, verbs, things):
    heads = int(arm.rsplit("_h", 1)[1]) if "_h" in arm else 1
    base_arm = arm.rsplit("_h", 1)[0] if "_h" in arm else arm
    loops = 1 if base_arm == "loops1" else a.loops
    dev = ex20.device()
    model = ex20.build({**ck["cfg"], "fact_memory": True, "loop_memory": True, "main_loops": loops})
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected and all(k.startswith(("fact_", "loop_")) for k in missing), (missing, unexpected)
    model.rd = Reader(model.cfg.d_main, heads=heads)
    model.loop_reads = base_arm == "loops3_read"
    model.topk = a.topk
    model = model.to(dev)
    dev = next(model.parameters()).device
    rng = random.Random(1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0, log = time.perf_counter(), []
    model.train()
    for step in range(1, a.steps + 1):
        qs, ents = world(rng, names, verbs, things, a.rows, a.compare)
        _, noise = world(rng, names, verbs, things, a.negatives)
        for k, v in noise.items():
            ents.setdefault(k, v)
        keys = list(ents)
        kid = {k: i for i, k in enumerate(keys)}
        reads: list[torch.Tensor] = []
        attach(model, keys, [ents[k] for k in keys], reads)
        eps = [ex26.episode(p, ans) for _, p, ans, _ in qs]
        L = max(len(b) for b, _ in eps)
        x = torch.zeros(len(eps), L, dtype=torch.long)
        msk = torch.zeros(len(eps), L - 1)
        for i, (b, mk) in enumerate(eps):
            x[i, : len(b)] = torch.tensor(list(b))
            msk[i, : len(b) - 1] = torch.tensor(mk[1:], dtype=torch.float)
        x, msk = x.to(dev), msk.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(x[:, :-1])[0]
        ce = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
        loss = (ce * msk).sum() / msk.sum()
        # retrieval loss: for every entry a row needs, its best read (any pass, any patch) attends to it
        la = torch.stack(reads, 1).float().clamp_min(1e-9).log()  # (B, reads, n, H, E)
        rows_, ents_ = zip(*[(i, kid[k]) for i, q in enumerate(qs) for k in q[3]])
        sel = la[torch.tensor(rows_, device=dev), :, :, :, torch.tensor(ents_, device=dev)]  # (M, reads, n, H)
        aux = -torch.logsumexp(sel.flatten(1), 1).mean()
        loss = loss + a.aux * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 100) * max(0.1, 1 - step / a.steps)
        opt.step()
        if step % a.log_every == 0 or not torch.isfinite(loss):
            row = {"arm": arm, "step": step, "loss": round(loss.item(), 4), "aux": round(aux.item(), 3),
                   "s": round(time.perf_counter() - t0)}  # fmt: skip
            log.append(row)
            print(json.dumps(row), flush=True)

    model.eval()
    res = {}
    with torch.no_grad():
        re = random.Random(2)
        ev = new_names if a.eval_names == "new" else names  # "train": known names, every fact new (fresh world)
        qs, ents = world(re, ev, verbs, things, a.n_eval, a.compare)
        _, noise = world(re, ev, verbs, things, 2000)
        for k, v in noise.items():
            ents.setdefault(k, v)
        keys = list(ents)
        attach(model, keys, [ents[k] for k in keys], None)
        got = ex26.generate(model, [p for _, p, _, _ in qs], 16)
        for kind in ("hop2", "hop1", "link", "cmp"):
            idx = [i for i, q in enumerate(qs) if q[0] == kind]
            res[kind] = round(sum(got[i] == qs[i][2] for i in idx) / max(1, len(idx)), 4)
        res["entries"] = len(keys)
        model.fact_fn = model.loop_fn = None
        got = ex26.generate(model, [p for _, p, _, _ in qs], 16)
        res["hop2_no_table"] = round(sum(g == q[2] for g, q in zip(got, qs) if q[0] == "hop2")
                                     / max(1, sum(q[0] == "hop2" for q in qs)), 4)  # fmt: skip
    print(json.dumps({"arm": arm, **res}), flush=True)
    return {"result": res, "log": log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--arms", default="loops3_read,loops1,loops3_noread")
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--compare", action="store_true", help="add questions that need two facts at once")
    ap.add_argument("--eval-names", default="train", choices=["train", "new"],
                    help="names in the eval world: trained ones (the facts are still all new) or never seen")
    ap.add_argument("--topk", type=int, default=0, help="> 0: each head reads only its k best keys")
    ap.add_argument("--mix", default="hop2:0.5,hop1:0.25,link:0.25", help="question kinds and their weights")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--negatives", type=int, default=256)
    ap.add_argument("--aux", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-eval", type=int, default=600)
    ap.add_argument("--log-every", type=int, default=250)
    a = ap.parse_args()
    MIX.clear()
    MIX.update({k: float(w) for k, w in (kv.split(":") for kv in a.mix.split(","))})
    from reasoning_gym.cognition import needle_data as d

    r = random.Random(0)
    all_names = r.sample([n for n in d.NAMES if " " not in n and n.isalpha()], 1200)
    names, new_names = all_names[:1000], all_names[1000:]
    verbs = [v for v in d.VERBS if " " not in v]
    things = [s for s in d.SUBJECTS if " " not in s]
    ck = torch.load(a.src, weights_only=False, map_location="cpu")
    out = {"args": vars(a)}
    for arm in a.arms.split(","):
        out[arm] = run(a, ck, arm, names, new_names, verbs, things)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Path(a.out, "result.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
