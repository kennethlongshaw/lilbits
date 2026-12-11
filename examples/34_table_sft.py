"""Fine-tuning a text-table model to trust its table: facts go into the same n-gram text table it was pretrained with.

Starts from a checkpoint pretrained with a text-valued n-gram table (SpaceHNetConfig.ngram_text; 22_agent_pipeline.py
pretrain --set ngram_text=true ...). Synthetic facts (name, verb) -> thing (example 25's needle vocabulary) are added
as bigram entries of that table: key (name, verb), stored text = the thing, value = the model's own encoding of it.
Every step redraws the batch's answers and re-encodes those entries, so memorizing answers in the weights cannot work
(example 27's lesson): the model learns to answer "Complete: Ross adores" from the table. A share of each batch is
WikiText replay (plain next-byte loss) so the language model is kept.

Evaluated (greedy exact match):
    train facts     trained names, answers redrawn after training (every answer is an edit)
    new facts       names never trained on, written into the table after training
    table off       trained facts with their table entries emptied
    natural edits   the pretraining edit test: 512 ordinary bigram entries get another next word; log-prob change of
                    the new and old word after "The w1 w2 ", before / after this SFT
    WikiText test bpb after SFT (the table with the facts in it, saved next to the checkpoint)
Before evaluation the whole table is re-encoded with the final weights (an edit = re-encode, so values must match
the current encoder); --freeze-enc keeps the encoder fixed, --refresh-every re-encodes the table during SFT.

    uv run --extra fast python examples/34_table_sft.py runs/ngtext/full/s12.pt runs/tablesft/a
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


ex20 = _load("ex20", "20_wikitext_reasoning_gym.py")
ex22 = _load("ex22", "22_agent_pipeline.py")
ex25 = _load("ex25", "25_fact_memory.py")
ex26 = _load("ex26", "26_transition_memory.py")

from lilbits.corpus import CorpusBytes  # noqa: E402


def add_facts(ng, facts) -> list[int]:
    """Bigram entries (name, verb) -> thing; returns their row ids (1-based). Grows the value rows (sync)."""
    t2, idx, rows = ng.t2, ng.t2.index(), []
    for nm, v, th in facts:
        k = (nm.encode(), v.encode())
        if k in idx:
            i = idx[k]
            t2.next_word[i - 1] = th.encode()
        else:
            t2.keys.append(k), t2.next_word.append(th.encode()), t2.next_count.append(0)
            i = idx[k] = len(t2.keys)
        rows.append(i)
    ng.sync()
    return rows


@torch.no_grad()
def write(model, ng, rows: list[int], texts: list[str]) -> None:
    """Set entries' text, re-encode them with the current weights, zero their corrections."""
    for i, t in zip(rows, texts, strict=True):
        ng.t2.next_word[i - 1] = t.encode()
    r = torch.tensor(rows, device=ng.v2.device)
    was = model.training
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ng.v2[r] = ex22.encode_text(model, [t.encode() for t in texts]).float()
    model.train(was)
    if ng.d2 is not None:
        ng.d2.data[r] = 0


def accuracy(model, facts) -> float:
    got = ex26.generate(model, [f"Complete: {nm} {v}" for nm, v, _ in facts], 16)
    return round(sum(g == th for g, (_, _, th) in zip(got, facts, strict=True)) / len(facts), 4)


def natural_edit_test(model, seed: int = 0, n: int = 512) -> dict:
    """The pretraining edit test on ordinary bigram entries (restores the entries afterwards)."""
    ng, t2 = model.ngram, model.ngram.t2
    rng = random.Random(seed)
    rows = [i for i, (k, w) in enumerate(zip(t2.keys, t2.next_word)) if w and (k[0] + k[1] + w).isalpha()
            and t2.next_count[i] >= 5]
    rows = rng.sample(rows, n)
    news = []
    for i in rows:
        while (w := t2.next_word[rng.choice(rows)]) == t2.next_word[i]:
            pass
        news.append(w)
    prompts = [b"The " + t2.keys[i][0] + b" " + t2.keys[i][1] + b" " for i in rows]
    olds = [t2.next_word[i] for i in rows]

    def score(words):
        seqs = [p + w + b" " for p, w in zip(prompts, words, strict=True)]
        x = torch.full((len(seqs), max(map(len, seqs))), 32, dtype=torch.long, device="cuda")
        for j, s in enumerate(seqs):
            x[j, : len(s)] = torch.tensor(list(s))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lp = F.log_softmax(model(x[:, :-1])[0].float(), -1)
        return torch.tensor([lp[j, len(p) - 1 : len(p) + len(w)].gather(-1, x[j, len(p) : len(p) + len(w) + 1, None]).sum().item()
                             for j, (p, w) in enumerate(zip(prompts, words, strict=True))])

    r = [i + 1 for i in rows]
    v_old = ng.v2[torch.tensor(r)].clone()
    d_old = ng.d2.data[torch.tensor(r)].clone() if ng.d2 is not None else None
    o0, n0 = score(olds), score(news)
    write(model, ng, r, [w.decode() for w in news])
    o1, n1 = score(olds), score(news)
    for i, w in zip(r, olds, strict=True):  # restore
        t2.next_word[i - 1] = w
    ng.v2[torch.tensor(r)] = v_old
    if d_old is not None:
        ng.d2.data[torch.tensor(r)] = d_old
    ln2 = 0.6931471805599453
    return {"new_word_bits_gain": round(float((n1 - n0).mean()) / ln2, 2),
            "old_word_bits_change": round(float((o1 - o0).mean()) / ln2, 2),
            "new_beats_old_before": round(float((n0 > o0).float().mean()), 3),
            "new_beats_old_after": round(float((n1 > o1).float().mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-new", type=int, default=200)
    ap.add_argument("--rows", type=int, default=64, help="fact rows per step")
    ap.add_argument("--replay", type=int, default=32, help="WikiText rows per step (512 bytes, plain LM loss)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--enc-grad", action="store_true", help="train the encoder through the batch's table values")
    ap.add_argument("--freeze-enc", action="store_true", help="freeze the byte encoder and up-projection (the codec)")
    ap.add_argument("--refresh-every", type=int, default=0, help="re-encode the whole table every N steps (0: never)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model, ck = ex20.load(a.src)
    model = model.to(dev)
    ng = model.ngram
    assert ng is not None and ng.text, "needs a checkpoint pretrained with ngram_text=true"
    res = {"natural_edits_before_sft": natural_edit_test(model.eval())}
    print(json.dumps(res), flush=True)

    train, new, things = ex25.make_facts(0, a.n_train, a.n_new)
    tr_rows = add_facts(ng, train)
    new_rows = add_facts(ng, new)
    model = model.to(dev)
    write(model, ng, tr_rows, [th for _, _, th in train])
    write(model, ng, new_rows, [th for _, _, th in new])

    if a.freeze_enc:
        for mod in (model.encoder, model.n_up, model.up):
            for q in mod.parameters():
                q.requires_grad_(False)

    def refresh_all():
        was = model.training
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ng.refresh(lambda t: ex22.encode_text(model, t))
        model.train(was)

    wiki = CorpusBytes("train", source=ex20.CORPUS).data
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng, g = random.Random(1), torch.Generator().manual_seed(1)
    t0, log = time.perf_counter(), []
    model.train()
    for step in range(1, a.steps + 1):
        if a.refresh_every and step % a.refresh_every == 0:  # keep every entry encoded with the current weights
            refresh_all()
        pick = rng.sample(range(len(train)), a.rows)
        ans = [rng.choice(things) for _ in pick]  # redrawn every step: only the table knows the answer
        write(model, ng, [tr_rows[j] for j in pick], ans)
        if a.enc_grad:  # the batch's entries encoded with gradient (example 25): the encoder learns readable values
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ng.override = (torch.tensor([tr_rows[j] for j in pick], device=dev),
                               ex22.encode_text(model, [t.encode() for t in ans]))
        eps = [ex26.episode(f"Complete: {train[j][0]} {train[j][1]}", th) for j, th in zip(pick, ans, strict=True)]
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
            lm = torch.tensor(0.0, device=dev)
            if a.replay:
                ix = torch.randint(0, len(wiki) - 513, (a.replay, 1), generator=g)
                w = wiki[ix + torch.arange(513)].long().to(dev)
                lm = F.cross_entropy(model(w[:, :-1])[0].float().flatten(0, 1), w[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        (loss + lm).backward()
        ng.override = None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for gr in opt.param_groups:
            gr["lr"] = a.lr * min(1.0, step / 100) * max(0.1, 1 - step / a.steps)
        opt.step()
        if step % 200 == 0:
            row = {"step": step, "fact_loss": round(loss.item(), 4), "replay_bpb": round(lm.item() / 0.693147, 4),
                   "s": round(time.perf_counter() - t0)}
            log.append(row)
            print(json.dumps(row), flush=True)

    model.eval()
    refresh_all()  # every entry (pretraining words, trained and new facts) re-encoded with the final weights
    re = random.Random(2)
    with torch.no_grad():
        ev = re.sample(range(len(train)), min(a.n_eval, len(train)))
        fresh = [(train[j][0], train[j][1], re.choice(things)) for j in ev]
        write(model, ng, [tr_rows[j] for j in ev], [th for _, _, th in fresh])
        res["train_facts_redrawn"] = accuracy(model, fresh)
        nv = re.sample(range(len(new)), min(a.n_eval, len(new)))
        res["new_facts"] = accuracy(model, [new[j] for j in nv])
        # table off: empty those entries (zero values) and look for the last-written answer
        r = torch.tensor([tr_rows[j] for j in ev], device=dev)
        keep = ng.v2[r].clone()
        ng.v2[r] = 0
        res["train_facts_table_off"] = accuracy(model, fresh)
        ng.v2[r] = keep
        res["natural_edits_after_sft"] = natural_edit_test(model)
    print(json.dumps(res), flush=True)

    # checkpoint + its table (with the facts) for testbpb
    table = out / "table.pt"
    torch.save({"t1": ng.t1, "t2": ng.t2}, table)
    cfg = {**ck["cfg"], "ngram_table": str(table)}
    torch.save({**ck, "cfg": cfg, "state": model.state_dict()}, out / "sft.pt")
    (out / "result.json").write_text(json.dumps({"args": vars(a), "result": res, "log": log}, indent=1))


if __name__ == "__main__":
    main()
