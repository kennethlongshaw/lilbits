"""Codec training: make the text table's values hold their word's exact spelling (spell-back loss).

The text n-gram table stores each entry's next word as the model's own encoding of it (byte encoder over " word ",
last state, up-projected: ex22.encode_text). Pretraining only asks that vector to help next-byte prediction, so it
is a blurry copy of the word (a probe spells 28% of held-out words exactly from it). Here a small spell head
(MLP vector -> 12 byte slots) is trained on top of the codec, and the codec (encoder, n_up, up) with it, while
WikiText replay keeps the language model. The table is re-encoded as the codec changes and once at the end.

Codec test: exact spelling of held-out words (never trained on: the fact-fold validation and test answer words plus
a random 10% of the rest), by the spell head and by a fresh probe trained after the codec is frozen again.

    uv run --extra fast python examples/36_codec_spell.py runs/ngtext/full/s12.pt runs/codec/a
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
import torch.nn as nn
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

from lilbits.corpus import CorpusBytes  # noqa: E402
from lilbits.fact_folds import FactFolds  # noqa: E402

LN2 = 0.6931471805599453
L = 12


def spell_head(d: int) -> nn.Module:
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(),
                         nn.Linear(2048, L * 256))


def targets(words: list[bytes], dev) -> torch.Tensor:
    y = torch.zeros(len(words), L, dtype=torch.long, device=dev)  # 0 = end / pad
    for i, w in enumerate(words):
        y[i, : len(w)] = torch.tensor(list(w))
    return y


def encode(model, words: list[bytes], chunk: int = 2048) -> torch.Tensor:
    return torch.cat([ex22.encode_text(model, words[c : c + chunk]).float() for c in range(0, len(words), chunk)])


@torch.no_grad()
def spell_acc(model, head, words: list[bytes]) -> float:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = encode(model, words)
        p = head(v).float().view(-1, L, 256).argmax(-1)
    return round((p == targets(words, p.device)).all(-1).float().mean().item(), 4)


def fresh_probe(model, tr: list[bytes], te: list[bytes], steps: int = 6000) -> float:
    """The codec test from scratch: a new head on the frozen codec, trained on tr, exact match on te."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        xtr, xte = encode(model, tr), encode(model, te)
    ytr, yte = targets(tr, xtr.device), targets(te, xte.device)
    torch.manual_seed(0)
    head = spell_head(xtr.shape[1]).cuda()
    opt = torch.optim.AdamW(head.parameters(), 1e-3, weight_decay=0.05)
    for s in range(steps):
        b = torch.randint(len(tr), (512,), device=xtr.device)
        loss = F.cross_entropy(head(xtr[b]).view(-1, 256), ytr[b].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (1 - s / steps)
    with torch.no_grad():
        p = head(xte).view(-1, L, 256).argmax(-1)
    return round((p == yte).all(-1).float().mean().item(), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--folds", default="datasets/factfolds/k5_s0.json")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-4, help="model lr (the spell head uses 1e-3)")
    ap.add_argument("--words", type=int, default=512, help="spell-back words per step")
    ap.add_argument("--replay", type=int, default=32)
    ap.add_argument("--spell-w", type=float, default=1.0)
    ap.add_argument("--refresh-every", type=int, default=250)
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model, ck = ex20.load(a.src)
    model = model.to(dev)
    ng = model.ngram
    ff = FactFolds.load(a.folds)
    held = {w.encode() for w in ff.val.answers + ff.test.answers}
    words = sorted({w for (w,) in ng.t1.keys if w.isascii() and w.isalpha() and len(w) <= L})
    rng = random.Random(0)
    rest = [w for w in words if w not in held]
    rng.shuffle(rest)
    n_te = len(rest) // 10
    te = sorted(held & set(words)) + rest[:n_te]
    tr = rest[n_te:]
    print(json.dumps({"train_words": len(tr), "heldout_words": len(te)}), flush=True)

    def refresh():
        was = model.training
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ng.refresh(lambda t: ex22.encode_text(model, t))
        model.train(was)

    wiki = CorpusBytes("train", source=ex20.CORPUS).data
    wtest = CorpusBytes("test", source=ex20.CORPUS).data

    @torch.no_grad()
    def wiki_bpb(n=64):
        was = model.training
        model.eval()
        g = torch.Generator().manual_seed(123)
        ix = torch.randint(0, len(wtest) - 1025, (n, 1), generator=g)
        w = wtest[ix + torch.arange(1025)].long().to(dev)
        tot = 0.0
        for c in range(0, n, 16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot += F.cross_entropy(model(w[c:c + 16, :-1])[0].float().flatten(0, 1), w[c:c + 16, 1:].flatten()).item()
        model.train(was)
        return round(tot / (n // 16) / LN2, 4)

    res = {"before": {"wiki_bpb": wiki_bpb(), "probe_heldout": fresh_probe(model, tr, te)}}
    print(json.dumps(res), flush=True)

    head = spell_head(model.cfg.d_main).to(dev)
    opt = torch.optim.AdamW([{"params": [q for q in model.parameters()], "lr": a.lr, "base": a.lr},
                             {"params": head.parameters(), "lr": 1e-3, "base": 1e-3}], betas=(0.9, 0.95), weight_decay=0.01)
    g = torch.Generator().manual_seed(0)
    ytr = targets(tr, dev)
    log, t0 = [], time.perf_counter()
    model.train()
    for step in range(1, a.steps + 1):
        if step % a.refresh_every == 0:
            refresh()
        b = torch.randint(len(tr), (a.words,), generator=g)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = ex22.encode_text(model, [tr[i] for i in b.tolist()])
            spell = F.cross_entropy(head(v).float().view(-1, 256), ytr[b.to(dev)].flatten())
            ix = torch.randint(0, len(wiki) - 513, (a.replay, 1), generator=g)
            w = wiki[ix + torch.arange(513)].long().to(dev)
            lm = F.cross_entropy(model(w[:, :-1])[0].float().flatten(0, 1), w[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        (lm + a.spell_w * spell).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for gr in opt.param_groups:
            gr["lr"] = gr["base"] * min(1.0, step / 100) * max(0.1, 1 - step / a.steps)
        opt.step()
        if step % 500 == 0:
            model.eval()
            row = {"step": step, "spell_loss": round(spell.item(), 4), "replay_bpb": round(lm.item() / LN2, 4),
                   "head_heldout": spell_acc(model, head, te), "head_train": spell_acc(model, head, tr[:3000]),
                   "s": round(time.perf_counter() - t0)}
            model.train()
            log.append(row)
            print(json.dumps(row), flush=True)

    model.eval()
    refresh()
    res["after"] = {"wiki_bpb": wiki_bpb(), "head_heldout": spell_acc(model, head, te),
                    "probe_heldout": fresh_probe(model, tr, te)}
    print(json.dumps(res), flush=True)
    torch.save({**ck, "state": model.state_dict()}, out / "codec.pt")
    torch.save(head.state_dict(), out / "spell_head.pt")
    (out / "result.json").write_text(json.dumps({"args": vars(a), **res, "log": log}, indent=1))


if __name__ == "__main__":
    main()
