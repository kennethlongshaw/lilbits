"""Encoded keys: fact lookup by a learned query over keys the model encodes itself, so paraphrased questions match.

examples/25_fact_memory.py keys facts by the exact word pair (name, verb): only "Complete: Ross adores" fires the
lookup. Here a key is text too ("Ross adores"), encoded the same way as values (byte encoder state, up-projected),
then projected to a key vector. At every patch the model's main input (which carries the recent bytes through the
causal byte encoder) is projected to a query; attention over all keys reads a mix of the values, added gated to the
main input as before. Nothing has to match exactly, so different wordings can find the same entry.

Questions come in four templates; SFT uses three, the fourth is held out:
    T0 "Complete: Ross adores"     T1 "What does Ross adore?"     T2 "Ross adores what?"
    T3 "Which thing does Ross adore?"  (held out)
T1 and T3 never contain "Ross adores" as adjacent words, so exact keys cannot fire on them. Each step's facts get fresh
random answers (the name / verb pairs are fixed, the thing is redrawn), so memorizing facts in the weights cannot
work and the only way to answer is to read the table. The encoded mode also gets a retrieval loss: some patch of each
row must attend to that row's key.
Evaluated on trained and new facts (written into the table after training), per template, against the exact-key
lookup of example 25 trained on the same data (which can only fire where "Ross adores" appears as two adjacent words).

    uv run --extra fast python examples/27_encoded_keys.py runs/par/h8/s12.pt runs/keys/a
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

TEMPLATES = [
    lambda n, v: f"Complete: {n} {v}",
    lambda n, v: f"What does {n} {base(v)}?",
    lambda n, v: f"{n} {v} what?",
    lambda n, v: f"Which thing does {n} {base(v)}?",
]
HELD_OUT = 3


def base(verb: str) -> str:
    return verb[:-1] if verb.endswith("s") else verb


class EncodedKeys(nn.Module):
    def __init__(self, d: int, dk: int = 128):
        super().__init__()
        self.q = nn.Linear(d, dk, bias=False)
        self.k = nn.Linear(d, dk, bias=False)
        self.scale = nn.Parameter(torch.tensor(10.0))  # cosine logits


def enc_fn_for(model, keys: list[str], vals: list[str]):
    """Attention over every (key, value) entry; keys and values are encoded from text with the current weights."""

    def fn(x, pid, n, u):
        K = model.ek.k(ex25.encode_values(model, [k.encode() for k in keys]))  # (E, dk)
        V = ex25.encode_values(model, [v.encode() for v in vals])  # (E, d)
        q = model.ek.q(u.float())  # (B, n, dk)
        att = torch.softmax(model.ek.scale * F.normalize(q, dim=-1) @ F.normalize(K, dim=-1).T, -1)
        model.ek.last_att = att
        return att @ V

    fn.wants_u = True
    return fn


def run(a, dev, ck, mode: str, facts, new_facts, things):
    model = ex20.build({**ck["cfg"], "fact_memory": True})
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected and all(k.startswith("fact_") for k in missing)
    model.ek = EncodedKeys(model.cfg.d_main)
    model = model.to(dev)
    dev = next(model.parameters()).device

    def table_fn(fs):
        if mode == "encoded":
            return enc_fn_for(model, [f"{n} {v}" for n, v, _ in fs], [t for _, _, t in fs])
        t = ex26.KVTable()
        for n, v, th in fs:
            t.set((n, v), th)
        return ex26.kv_fn_for(model, t)

    rng = random.Random(1)
    train_t = [i for i in range(len(TEMPLATES)) if i != HELD_OUT]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0, log = time.perf_counter(), []
    model.train()
    for step in range(1, a.steps + 1):
        batch = [((n, v, rng.choice(things)), rng.choice(train_t)) for (n, v, _) in rng.sample(facts, a.rows)]
        # the table seen this step: the batch's facts plus random others (all of it would be slow to encode)
        inb = {(n, v) for (n, v, _), _ in batch}
        others = [(n, v, rng.choice(things)) for n, v, _ in rng.sample(facts, min(a.negatives, len(facts)))
                  if (n, v) not in inb]
        model.fact_fn = table_fn([f for f, _ in batch] + others)
        eps = [ex26.episode(TEMPLATES[ti](n, v), th) for (n, v, th), ti in batch]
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
        if mode == "encoded":  # retrieval loss: the best patch of row i should attend to entry i
            la = model.ek.last_att.float().clamp_min(1e-9).log()[torch.arange(len(eps)), :, torch.arange(len(eps))]
            loss = loss - a.aux * torch.logsumexp(la, 1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 100) * max(0.1, 1 - step / a.steps)
        opt.step()
        if step % 250 == 0:
            row = {"mode": mode, "step": step, "loss": round(loss.item(), 4), "s": round(time.perf_counter() - t0)}
            log.append(row)
            print(json.dumps(row), flush=True)

    model.eval()
    re = random.Random(2)
    res = {}
    with torch.no_grad():
        full = table_fn(facts + new_facts)
        if mode == "encoded":  # encode the whole table once for evaluation
            K = model.ek.k(ex25.encode_values(model, [f"{n} {v}".encode() for n, v, _ in facts + new_facts]))
            V = ex25.encode_values(model, [t.encode() for _, _, t in facts + new_facts])

            def full(x, pid, n, u):
                q = model.ek.q(u.float())
                att = torch.softmax(model.ek.scale * F.normalize(q, dim=-1) @ F.normalize(K, dim=-1).T, -1)
                return att @ V

            full.wants_u = True
        sets = {"train": re.sample(facts, min(a.n_eval, len(facts))), "new": re.sample(new_facts, min(a.n_eval, len(new_facts)))}
        for name, fs in sets.items():
            for ti in range(len(TEMPLATES)):
                model.fact_fn = full
                got = ex26.generate(model, [TEMPLATES[ti](n, v) for n, v, _ in fs], 16)
                res[f"{name}_T{ti}{'_heldout' if ti == HELD_OUT else ''}"] = round(
                    sum(g == t for g, (_, _, t) in zip(got, fs)) / len(fs), 4)
        model.fact_fn = None
        got = ex26.generate(model, [TEMPLATES[1](n, v) for n, v, _ in sets["train"]], 16)
        res["train_T1_no_table"] = round(sum(g == t for g, (_, _, t) in zip(got, sets["train"])) / len(got), 4)
    print(json.dumps({"mode": mode, **res}), flush=True)
    return {"result": res, "log": log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-new", type=int, default=200)
    ap.add_argument("--negatives", type=int, default=512)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--modes", default="encoded,exact")
    ap.add_argument("--aux", type=float, default=0.1, help="weight of the retrieval loss (encoded mode)")
    a = ap.parse_args()
    dev = ex20.device()
    ck = torch.load(a.src, weights_only=False, map_location=dev)
    facts, new_facts, things = ex25.make_facts(0, a.n_train, a.n_new)
    out = {"args": vars(a)}
    for mode in a.modes.split(","):
        out[mode] = run(a, dev, ck, mode, facts, new_facts, things)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "result.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
