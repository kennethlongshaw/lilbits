"""How much text one memory entry (one d_main vector) can hold: encode a span, decode it back, measure recovery.

Example 29's entries are single vectors decoded through the byte decoder; its renderer was trained on single words, so
entries came out as words. This probe trains the text -> vector -> text round trip on spans of 8-64 bytes of WikiText
and measures, per span length on held-out (test split) spans: exact recovery (greedy) and byte accuracy (teacher
forced). Two settings:
    adapter   only the renderer (one d_main x d_main linear) trains; the model's encoder / decoder stay as they are
    codec     the renderer and the byte encoder, up / down projections and decoder train (the main network does not
              take part in the round trip)

    uv run --extra fast python examples/32_entry_capacity.py runs/pkmem/scratch_dec.pt runs/capacity/a
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_spec = importlib.util.spec_from_file_location("ex29", Path(__file__).with_name("29_decodable_memory.py"))
_argv, sys.argv = sys.argv, [sys.argv[0]]
ex29 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex29)
sys.argv = _argv
ex20 = ex29.ex20

from lilbits.corpus import CorpusBytes  # noqa: E402

END = 10  # the decoded span ends with a newline (spans never contain one)


def spans(data: bytes, rng: random.Random, n: int, lengths) -> list[bytes]:
    out = []
    while len(out) < n:
        L = rng.choice(lengths)
        i = rng.randrange(len(data) - L - 1)
        while i < len(data) - L - 1 and data[i] != 32:
            i += 1
        s = data[i + 1 : i + 1 + L]
        if len(s) == L and b"\n" not in s and all(32 <= c < 127 for c in s):
            out.append(s)
    return out


def logits(model, texts: list[bytes]):
    dev = next(model.parameters()).device
    u = ex29.encode_text(model, texts)
    L = max(map(len, texts)) + 1
    w = torch.full((len(texts), L), END, dtype=torch.long, device=dev)
    m = torch.zeros(len(texts), L, device=dev)
    for i, t in enumerate(texts):
        w[i, : len(t)] = torch.tensor(list(t), device=dev)
        m[i, : len(t) + 1] = 1
    return model.render_logits(model.pk_render(u), w[:, :-1]), w, m


@torch.no_grad()
def evaluate(model, data, lengths, n=256):
    res = {}
    for L in lengths:
        texts = spans(data, random.Random(L), n, [L])
        lg, w, m = logits(model, texts)
        byte_acc = ((lg.argmax(-1) == w).float() * m).sum() / m.sum()
        u = ex29.encode_text(model, texts)
        got = model.render(model.pk_render(u), max_len=L + 1, stop=END)
        res[L] = {"exact": round(sum(g == t for g, t in zip(got, texts)) / n, 3), "byte_acc": round(byte_acc.item(), 3),
                  "sample": [texts[0].decode(), got[0].decode(errors="replace")]}  # fmt: skip
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--settings", default="adapter,codec")
    a = ap.parse_args()
    dev = ex20.device()
    ck = torch.load(a.src, weights_only=False, map_location="cpu")
    base = ex20.build(ck["cfg"])
    base.pk_render = nn.Linear(base.cfg.d_main, base.cfg.d_main)
    base.load_state_dict(ck["state"], strict=False)
    train = bytes(CorpusBytes("train", source="wikitext103").data[:50_000_000].tolist())
    test = bytes(CorpusBytes("test", source="wikitext103").data.tolist())
    lengths = [8, 16, 32, 64]
    out = {"args": vars(a)}
    for setting in a.settings.split(","):
        model = copy.deepcopy(base).to(dev)
        for p in model.parameters():
            p.requires_grad = False
        mods = [model.pk_render]
        if setting == "codec":
            mods += [model.encoder, model.n_up, model.up, model.n_down, model.down, model.decoder, model.residual]
        params = [p for mod in mods for p in mod.parameters()]
        for p in params:
            p.requires_grad = True
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        rng, t0, log = random.Random(1), time.perf_counter(), []
        for step in range(1, a.steps + 1):
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1.0, step / 100) * max(0.05, 1 - step / a.steps)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg, w, m = logits(model, spans(train, rng, a.batch, lengths))
            loss = (F.cross_entropy(lg.float().transpose(1, 2), w, reduction="none") * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % 500 == 0:
                log.append({"step": step, "loss": round(loss.item(), 4), "s": round(time.perf_counter() - t0)})
                print(json.dumps({"setting": setting, **log[-1]}), flush=True)
        model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            res = evaluate(model, test, lengths)
        print(json.dumps({"setting": setting, "result": res}), flush=True)
        out[setting] = {"result": res, "log": log}
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Path(a.out, "result.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
