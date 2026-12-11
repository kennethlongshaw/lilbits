"""Table-SFT rounds: does fine-tuning teach the model to READ its table (generalize to new data) or to memorize?

Data: lilbits.fact_folds (5 training folds + validation + test; no name or answer word shared between groups). Every
fact (name, verb) -> answer is a bigram entry of the pretrained text n-gram table (example 34); only the active
group's entries hold text, the rest are cleared (no text, zero value).

Each round r (fold order rotated by --seed):
    pre     load fold r into the table, accuracy before any training on it (main metric: reading new data)
    train   SFT on fold r's train names, answers redrawn every step from fold r's answer pool (example 34), fresh
            optimizer and the same lr schedule every round; every --eval-every steps load the validation group and
            measure it; stop at --target or --max-steps
    after   validation, fold r's held-out names, every earlier fold (forgetting), WikiText bpb
End: the test group (by answer-frequency band) and with its entries cleared (table off), stratified over all folds.
Encoder and up-projection are frozen (the table's codec stays valid). --shuffle-table is the control: every loaded
entry gets another entry's answer, so the table carries no information. --wide: one round on every fold's train names
with answers redrawn from the whole pretraining word list (about 29K words) minus the validation and test answer words,
so a closed answer set cannot be learned; validation / test answer words stay unseen.

    uv run --extra fast python examples/35_table_rounds.py runs/ngtext/full/s12.pt runs/tablerounds/s0 --seed 0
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


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, [sys.argv[0]]
    spec.loader.exec_module(mod)
    sys.argv = argv
    return mod


ex34 = _load("ex34", "34_table_sft.py")
ex20, ex22, ex26 = ex34.ex20, ex34.ex22, ex34.ex26

from lilbits.corpus import CorpusBytes  # noqa: E402
from lilbits.fact_folds import FactFolds  # noqa: E402

LN2 = 0.6931471805599453


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--folds", default="datasets/factfolds/k5_s0.json")
    ap.add_argument("--seed", type=int, default=0, help="fold order rotation and sampling")
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--target", type=float, default=0.9, help="stop a round at this validation accuracy")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--replay", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--shuffle-table", action="store_true", help="control: loaded entries hold other entries' answers")
    ap.add_argument("--wide", action="store_true", help="one round, answers from the whole word list (minus val/test)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ff = FactFolds.load(a.folds)
    model, ck = ex20.load(a.src)
    model = model.to(dev)
    ng = model.ngram
    assert ng is not None and ng.text
    groups = {f"fold{x.k}": x for x in ff.folds} | {"val": ff.val, "test": ff.test}
    all_facts = [f for g in groups.values() for f in g.facts]
    rows = dict(zip([(f.name, f.verb) for f in all_facts],
                    ex34.add_facts(ng, [(f.name, f.verb, f.answer) for f in all_facts]), strict=True))
    fact_rows = torch.tensor(sorted(rows.values()), device=dev)
    model = model.to(dev)
    for mod in (model.encoder, model.n_up, model.up):
        for q in mod.parameters():
            q.requires_grad_(False)

    rng = random.Random(a.seed)
    wiki = CorpusBytes("train", source=ex20.CORPUS).data
    wtest = CorpusBytes("test", source=ex20.CORPUS).data
    g = torch.Generator().manual_seed(a.seed)

    def clear():
        for i in fact_rows.tolist():
            ng.t2.next_word[i - 1] = b""
        ng.v2[fact_rows] = 0
        if ng.d2 is not None:
            ng.d2.data[fact_rows] = 0

    def load(facts, answers=None):
        """Clear every fact entry, then write these facts (optionally with other answers)."""
        clear()
        ans = [f.answer for f in facts] if answers is None else answers
        if a.shuffle_table:
            ans = ans[:]
            random.Random(len(ans)).shuffle(ans)
        ex34.write(model, ng, [rows[(f.name, f.verb)] for f in facts], ans)

    def acc(facts, n=None, seed=0):
        """Load these facts and ask n of them (greedy exact match), stratified by answer band."""
        if n is not None and n < len(facts):
            r = random.Random(seed)
            by = {}
            for f in facts:
                by.setdefault(f.band, []).append(f)
            facts_ev = [f for b in sorted(by) for f in r.sample(by[b], min(len(by[b]), n // len(by)))]
        else:
            facts_ev = facts
        was = model.training
        model.eval()
        load(facts_ev)
        got = ex26.generate(model, [f"Complete: {f.name} {f.verb}" for f in facts_ev], 16)
        model.train(was)
        ok = [gg == f.answer for gg, f in zip(got, facts_ev, strict=True)]
        bands = {b: round(sum(o for o, f in zip(ok, facts_ev, strict=True) if f.band == b)
                          / max(1, sum(f.band == b for f in facts_ev)), 3) for b in range(4)}
        return round(sum(ok) / len(ok), 4), bands

    @torch.no_grad()
    def wiki_bpb(n=64):
        was = model.training
        model.eval()
        clear()
        gg = torch.Generator().manual_seed(123)
        ix = torch.randint(0, len(wtest) - 1025, (n, 1), generator=gg)
        w = wtest[ix + torch.arange(1025)].long().to(dev)
        tot = 0.0
        for c in range(0, n, 16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot += F.cross_entropy(model(w[c:c + 16, :-1])[0].float().flatten(0, 1), w[c:c + 16, 1:].flatten()).item()
        model.train(was)
        return round(tot / (n // 16) / LN2, 4)

    order = [(a.seed + i) % len(ff.folds) for i in range(len(ff.folds))]
    if a.wide:
        from lilbits.fact_folds import Fold

        held = set(ff.val.answers) | set(ff.test.answers)
        pool = sorted({s for (w,) in ng.t1.keys if w.isascii() and w.isalpha() and len(w) <= 12
                       and (s := w.decode()) not in held})
        merged = Fold(-3, [n for f in ff.folds for n in f.names], pool, [x for f in ff.folds for x in f.facts])
        order = [-3]
        res_pool = len(pool)
    res = {"order": order, "answer_pool": res_pool if a.wide else None, "start": {"val": acc(ff.val.facts, a.n_eval)[0], "wiki_bpb": wiki_bpb()}}
    print(json.dumps(res), flush=True)
    rounds, t0 = [], time.perf_counter()
    for rnd, k in enumerate(order):
        fold = merged if k == -3 else ff.fold(k)
        rec = {"round": rnd, "fold": k}
        rec["pre"], rec["pre_bands"] = acc(fold.facts, a.n_eval, seed=rnd)
        rec["pre_val"] = acc(ff.val.facts, a.n_eval)[0]
        train = fold.train
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, betas=(0.9, 0.95),
                                weight_decay=0.01)
        curve, steps = [], a.max_steps
        load(train)
        model.train()
        for step in range(1, a.max_steps + 1):
            pick = rng.sample(range(len(train)), a.rows)
            ans = [rng.choice(fold.answers) for _ in pick]
            # the batch's entries get the redrawn answers (the control shuffles them among the batch)
            ex34.write(model, ng, [rows[(train[j].name, train[j].verb)] for j in pick],
                       random.Random(step).sample(ans, len(ans)) if a.shuffle_table else ans)
            eps = [ex26.episode(f"Complete: {train[j].name} {train[j].verb}", th) for j, th in zip(pick, ans, strict=True)]
            L = max(len(b) for b, _ in eps)
            x = torch.zeros(len(eps), L, dtype=torch.long)
            msk = torch.zeros(len(eps), L - 1)
            for i, (b, mk) in enumerate(eps):
                x[i, : len(b)] = torch.tensor(list(b))
                msk[i, : len(b) - 1] = torch.tensor(mk[1:], dtype=torch.float)
            x, msk = x.to(dev), msk.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce = F.cross_entropy(model(x[:, :-1])[0].float().transpose(1, 2), x[:, 1:], reduction="none")
                loss = (ce * msk).sum() / msk.sum()
                ix = torch.randint(0, len(wiki) - 513, (a.replay, 1), generator=g)
                w = wiki[ix + torch.arange(513)].long().to(dev)
                lm = F.cross_entropy(model(w[:, :-1])[0].float().flatten(0, 1), w[:, 1:].flatten())
            opt.zero_grad(set_to_none=True)
            (loss + lm).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for gr in opt.param_groups:  # same schedule every round, by step (not by when it stops)
                gr["lr"] = a.lr * min(1.0, step / 50) * max(0.1, 1 - step / a.max_steps)
            opt.step()
            if step % a.eval_every == 0:
                v = acc(ff.val.facts, a.n_eval)[0]
                curve.append({"step": step, "val": v, "fact_loss": round(loss.item(), 4),
                              "replay_bpb": round(lm.item() / LN2, 4), "s": round(time.perf_counter() - t0)})
                print(json.dumps({"round": rnd, **curve[-1]}), flush=True)
                load(train)
                if v >= a.target:
                    steps = step
                    break
        rec["steps"] = steps if curve and curve[-1]["val"] >= a.target else None
        rec["curve"] = curve
        rec["val"], rec["val_bands"] = acc(ff.val.facts)
        rec["holdout_names"] = acc(fold.holdout)[0]
        rec["earlier"] = {f"fold{j}": acc(ff.fold(j).facts, a.n_eval)[0] for j in order[:rnd]}
        rec["wiki_bpb"] = wiki_bpb()
        rounds.append(rec)
        print(json.dumps({x: y for x, y in rec.items() if x != "curve"}), flush=True)
        (out / "result.json").write_text(json.dumps({"args": vars(a), **res, "rounds": rounds}, indent=1))

    model.eval()
    res["test"], res["test_bands"] = acc(ff.test.facts)
    clear()
    got = ex26.generate(model, [f"Complete: {f.name} {f.verb}" for f in ff.test.facts[:a.n_eval]], 16)
    res["test_table_off"] = round(sum(gg == f.answer for gg, f in zip(got, ff.test.facts, strict=False)) / len(got), 4)
    res["all_folds_stratified"] = {f"fold{k}": acc(ff.fold(k).facts, a.n_eval, seed=99)[0] for k in range(len(ff.folds))}
    res["wiki_bpb_end"] = wiki_bpb()
    print(json.dumps(res), flush=True)
    (out / "result.json").write_text(json.dumps({"args": vars(a), **res, "rounds": rounds}, indent=1))
    clear()  # fact entries kept (empty), so the state's table buffers match the saved table
    torch.save({"t1": ng.t1, "t2": ng.t2}, out / "table.pt")
    torch.save({**ck, "cfg": {**ck["cfg"], "ngram_table": str(out / "table.pt")}, "state": model.state_dict()},
               out / "sft.pt")


if __name__ == "__main__":
    main()
