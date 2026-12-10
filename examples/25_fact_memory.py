"""Fact memory: facts live only in an editable text table, and the model learns to read them.

Facts are synthetic (name, verb, thing) triples from Reasoning Gym's needle vocabulary, e.g. ("Ross", "adores",
"pandas"). The table is keyed by the exact word pair (name, verb) (lilbits.models.ngram hashes) and stores the
answer as text. Its value vectors are the model's own encoding of that text, recomputed from the current weights
(the byte encoder's state after reading " pandas", up-projected like a main-network input), so a fact added or edited
after training is readable with no new parameters. At the word boundary right after "name verb", the matching value is
added, gated, to the main network's input (SpaceHNetConfig.fact_memory).

Question: "Complete: Ross adores" -> answer "pandas". The facts never appear in any training text: the only way to
answer is to read the table. Evaluated on
    train facts    (seen in SFT)
    new facts      (names never trained on, written into the table after training)
    edited facts   (trained facts whose answers are changed in the table after training)
against the same model fine-tuned without the table (chance ~1 / 247 things).

    uv run --extra fast python examples/25_fact_memory.py runs/par/h8/s12.pt runs/facts/a
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.argv_backup = sys.argv
_spec = importlib.util.spec_from_file_location("ex20", Path(__file__).with_name("20_wikitext_reasoning_gym.py"))
sys.argv = [sys.argv[0]]
ex20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex20)
sys.argv = sys.argv_backup

from lilbits import agent_world as W  # noqa: E402
from lilbits.models.ngram import pair_hash, pair_hashes, patch_word_hashes, word_hash  # noqa: E402
from lilbits.models.space_hnet import _run  # noqa: E402


def make_facts(seed: int, n_train: int, n_new: int, per_name: int = 3):
    from reasoning_gym.cognition import needle_data as d

    rng = random.Random(seed)
    verbs = [v for v in d.VERBS if " " not in v]
    things = [s for s in d.SUBJECTS if " " not in s]
    names = rng.sample([n for n in d.NAMES if " " not in n and n.isalpha()], n_train + n_new)

    def facts(ns):
        return [(nm, v, rng.choice(things)) for nm in ns for v in rng.sample(verbs, per_name)]

    return facts(names[:n_train]), facts(names[n_train:]), things


class FactTable:
    """(name, verb) -> answer text; editable. Keys are exact word-pair hashes."""

    def __init__(self, facts):
        self.val: dict[int, bytes] = {}
        for nm, v, th in facts:
            self.set(nm, v, th)

    def set(self, name: str, verb: str, thing: str) -> None:
        self.val[pair_hash(word_hash(name.encode()), word_hash(verb.encode()))] = thing.encode()


def encode_values(model, texts: list[bytes]) -> torch.Tensor:
    """The model's own encoding of each answer: byte encoder over " text ", state after the last byte, up-projected
    like a main-network input. (U, d_main)."""
    dev = next(model.parameters()).device
    seqs = [b" " + t + b" " for t in texts]
    L = max(map(len, seqs))
    x = torch.zeros(len(seqs), L, dtype=torch.long, device=dev)
    last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(list(s), device=dev)
    h, _ = _run(model.encoder, model._embed(x), None)
    hb = h[torch.arange(len(seqs), device=dev), last]
    return model.up(model.n_up(hb))


def fact_fn_for(model, table: FactTable):
    keys = torch.tensor(sorted(table.val), dtype=torch.long)
    texts = [table.val[k] for k in keys.tolist()]

    def fn(x, pid, n):
        dev = x.device
        wh = patch_word_hashes(x, pid, n)
        p1 = F.pad(wh, (1, 0))[:, :-1]
        p2 = F.pad(wh, (2, 0))[:, :-2]
        k = pair_hashes(p2, p1)
        kk = keys.to(dev)
        i = torch.searchsorted(kk, k).clamp_max(len(kk) - 1)
        hit = (kk[i] == k) & (p1 != 0) & (p2 != 0)
        out = torch.zeros(*wh.shape, model.cfg.d_main, device=dev)
        if hit.any():
            idx = i[hit]
            uniq, inv = idx.unique(return_inverse=True)
            vals = encode_values(model, [texts[j] for j in uniq.tolist()])
            out[hit] = vals[inv].to(out.dtype)
        return out

    return fn


def episode(name: str, verb: str, thing: str) -> tuple[bytes, list[bool]]:
    return W._turns([(W.USER + f"Complete: {name} {verb}" + W.END, False), (W.ASSISTANT + thing + W.END, True)])


@torch.no_grad()
def answer(model, name: str, verb: str, max_new: int = 16) -> str:
    dev = next(model.parameters()).device
    x = torch.tensor([list((W.USER + f"Complete: {name} {verb}" + W.END + W.ASSISTANT).encode())], device=dev)
    out = bytearray()
    for _ in range(max_new):
        b = int(model(x)[0][0, -1].argmax())
        if b == ord(W.END):
            break
        out.append(b)
        x = torch.cat([x, torch.tensor([[b]], device=dev)], 1)
    return out.decode(errors="replace")


def accuracy(model, table, facts) -> float:
    model.fact_fn = fact_fn_for(model, table) if table is not None else None
    return sum(answer(model, nm, v) == th for nm, v, th in facts) / len(facts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-new", type=int, default=200)
    ap.add_argument("--no-table", action="store_true", help="control: the same SFT without the fact memory")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    dev = ex20.device()
    ck = torch.load(a.src, weights_only=False, map_location=dev)
    cfg = {**ck["cfg"], "fact_memory": True}
    model = ex20.build(cfg)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected and all(k.startswith("fact_") for k in missing), (missing, unexpected)
    model = model.to(dev)
    train, new, things = make_facts(0, a.n_train, a.n_new)
    table = None if a.no_table else FactTable(train)
    eps = [episode(*f) for f in train]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    rng = random.Random(1)
    t0, log = time.perf_counter(), []
    model.train()
    for step in range(1, a.steps + 1):
        model.fact_fn = fact_fn_for(model, table) if table is not None else None
        batch = rng.sample(eps, a.rows)
        L = max(len(b) for b, _ in batch)
        x = torch.zeros(len(batch), L, dtype=torch.long)
        m = torch.zeros(len(batch), L - 1)
        for i, (b, mk) in enumerate(batch):
            x[i, : len(b)] = torch.tensor(list(b))
            m[i, : len(b) - 1] = torch.tensor(mk[1:], dtype=torch.float)
        x, m = x.to(dev), m.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = model(x[:, :-1])[0]
        ce = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
        loss = (ce * m).sum() / m.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 100) * max(0.1, 1 - step / a.steps)
        opt.step()
        if step % 200 == 0:
            row = {"step": step, "loss": round(loss.item(), 4), "s": round(time.perf_counter() - t0)}
            log.append(row)
            print(json.dumps(row), flush=True)
    model.eval()
    rng_e = random.Random(2)
    sample_train = rng_e.sample(train, min(300, len(train)))
    res = {"train_facts": accuracy(model, table, sample_train)}
    if table is not None:
        full = FactTable(train + new)  # new facts written into the table after training
        res["new_facts"] = accuracy(model, full, new)
        # edit trained facts: the table now says something else than what SFT saw (and may have memorized)
        before = rng_e.sample(train, min(200, len(train)))
        edited = [(nm, v, rng_e.choice([t for t in things if t != th])) for nm, v, th in before]
        etab = FactTable(train + new)
        for f in edited:
            etab.set(*f)
        res["edited_facts"] = accuracy(model, etab, edited)
        res["edited_old_answer"] = accuracy(model, etab, before)  # still answering the pre-edit value
        res["train_facts_no_table"] = accuracy(model, None, sample_train)
    else:
        res["new_facts"] = accuracy(model, None, new)
    print(json.dumps(res), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "result.json").write_text(json.dumps({"args": vars(a), "result": res, "log": log}, indent=1))


if __name__ == "__main__":
    main()
