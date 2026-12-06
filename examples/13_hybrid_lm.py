"""Hybrid byte LM with a re-read of the input (models/hybrid.py), in two variants trained side by side.

Each block runs four sequence mixers side by side and sums them (one learned gain each), then a SwiGLU:
Gated DeltaNet, causal attention, a short convolution, and a re-read. The re-read is attention whose queries come
from the hidden state and whose keys / values come from the raw byte embeddings: a block goes back to the untouched
text with what it now knows, and the result is added back into the hidden state.

    reread   the re-read runs on every byte (no routing at all)
    gated    the re-read is routed: a per-byte gate, sigmoid(w . h + b), scales it, and at inference it is skipped
             below 0.5 (only the byte's key / value is cached, from a 256-row table). The gate is free while
             pretraining, then gets a usage penalty (--gate-l1) and, unless --no-gate-task, a balanced target that
             opens it on lookup answer bytes and shuts it on every byte of the other tasks

Defaults are the 380k-parameter setting (d 88, 2 blocks); results in results/epoch_runs/13_hybrid_vs_oploop.md.

Training stages (each model gets the same):
    pretrain  next-byte LM (--pretrain-steps) on a mix of Shakespeare and dense op streams (--dense-frac): key-value
              recall with many queries, copying, running counts, trained on every byte an op can predict
    mixed     SFT on generated problems drawn from every task (--mixed-steps)
    SFT       the chosen task alone (--steps)

    models   reread, gated (above); --branches picks a subset of gdn, attn, conv, reread for both
    tasks    (op_tasks.py, Shakespeare character names)
             lookup   "AGE OF X: A 17, X 13, ... =>" -> 13
             count    "COUNT X: X, Y, X, ... =>" -> 2
             argmax   "OLDEST: A 17, B 13, ... =>" -> the oldest name
             sort     "SORT: ... =>" -> names in order
             path     "EDGES: A-B, ...; PATH A C =>" -> "A B C" (any shortest path scores 1, a longer valid one 0.5)
    test     exact-match score on held-out problems, Shakespeare test-split bits per byte, learned branch gains,
             and for the gated model the share of re-read gates open on answer vs prompt bytes
    infer    answer latency, prefill and per-byte decode cost with the cache

    uv run python examples/13_hybrid_lm.py --task count
    uv run python examples/13_hybrid_lm.py --task lookup --epochs 1 --threads 4
"""

from __future__ import annotations

import math
import random
import time
from functools import partial

import torch
import torch.nn.functional as F

from lilbits.measure import Meter
from lilbits.models.hybrid import BRANCHES, HybridLM
from lilbits.op_tasks import TASKS, dense_stream, make, score
from lilbits.runner import Example, fit, run
from lilbits.shakespeare import ShakespeareBytes, segment_tensors, text_of


def add_args(ap):
    ap.add_argument("--task", default="count", choices=list(TASKS))
    ap.add_argument("--d", type=int, default=88)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--branches", default=",".join(BRANCHES), help=f"hybrid branches, comma-separated: {BRANCHES}")
    ap.add_argument("--pretrain-steps", type=int, default=2, help="LM steps (default: smoke run)")
    ap.add_argument("--dense-frac", type=float, default=0.5, help="pretrain: share of rows from dense op streams")
    ap.add_argument("--mixed-steps", type=int, default=2, help="SFT steps on problems from every task")
    ap.add_argument("--steps", type=int, default=4, help="SFT steps on --task (default: smoke run)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval", type=int, default=6)
    ap.add_argument(
        "--epochs",
        type=float,
        default=0.0,
        help="> 0: pretrain = epochs x corpus / (batch x seq) steps; mixed = epochs x 4000 problems / batch; SFT = "
        "epochs x --problems / batch",
    )
    ap.add_argument("--schedule", default="constant", choices=["constant", "cosine"])
    ap.add_argument("--problems", type=int, default=4000, help="generated problems per task epoch (SFT)")
    ap.add_argument("--level", type=int, default=1, choices=[0, 1], help="0: easy curriculum start (1-letter names)")
    ap.add_argument(
        "--gate-l1",
        type=float,
        default=0.05,
        help="gated re-read: usage penalty on the mean gate (mixed and SFT stages)",
    )
    ap.add_argument(
        "--no-gate-task",
        action="store_true",
        help="gated model: drop the task target (by default the mixed / SFT stages train the gate open on lookup "
        "answer bytes and shut on every byte of the other tasks)",
    )


def build(args, meta):
    torch.manual_seed(args.seed)
    branches = args.branches.split(",")
    return {
        "reread": HybridLM(args.d, args.layers, branches),
        "gated": HybridLM(args.d, args.layers, branches, gate_reread=True),
    }


def rows(exs):
    return [[(e.prompt, False), ((e.answer + "\n").encode(), True)] for e in exs]


def train_fn(models, args, fab):
    if args.epochs > 0:
        args.pretrain_steps = max(1, round(args.epochs * len(text_of("train")) / (args.batch * args.seq)))
        args.mixed_steps = max(1, round(args.epochs * 4000 / args.batch))
        args.steps = max(1, round(args.epochs * args.problems / args.batch))
    corpus = ShakespeareBytes("train", seed=args.seed)
    names = list(TASKS)

    def pretrain(i):
        """Shakespeare (every byte trained) and dense op streams (only the bytes an op can predict trained)."""
        n_text = round(args.batch * (1 - args.dense_frac))
        r = [[(bytes(x.tolist()), True)] for x in corpus.sample(n_text, args.seq)] if n_text else []
        rng = random.Random(20_000 + i)
        r += [dense_stream(rng, args.seq + 1) for _ in range(args.batch - n_text)]
        return segment_tensors(r, args.seq)

    def with_gate_target(tasks, rng):
        """Rows for these tasks and the re-read gate target (B, T): 1 on lookup answer positions, 0 on every
        position of the other tasks, -1 (no target) elsewhere. Models without a gate ignore it."""
        x, mk = segment_tensors(rows([make(t, rng, args.level) for t in tasks]), args.seq)
        if getattr(args, "no_gate_task", False):
            return x, mk
        target = torch.full(mk.shape, -1, dtype=torch.long)
        for i, t in enumerate(tasks):
            if t == "lookup":
                target[i][mk[i].bool()] = 1
            else:
                target[i] = 0
        return x, mk, target

    def mixed(i):
        return with_gate_target([names[(i + j) % len(names)] for j in range(args.batch)], random.Random(10_000 + i))

    def task(i):
        return with_gate_target([args.task] * args.batch, random.Random(i))

    def loss(mod, b, l1=args.gate_l1):
        return mod.loss(b[0], b[1], gate_target=b[2] if len(b) > 2 else None, gate_l1=l1)

    out: dict = {}
    for name, model in models.items():
        for stage, batch_fn, steps in (
            ("pretrain", pretrain, args.pretrain_steps),
            ("mixed", mixed, args.mixed_steps),
            ("SFT", task, args.steps),
        ):
            if not steps:
                continue
            with Meter() as m:
                # no gate penalty while pretraining: the re-read has to learn something before the gate can judge it
                fn = partial(loss, l1=0.0) if stage == "pretrain" else loss
                info = fit(fab, model, batch_fn, fn, steps, lr=args.lr, schedule=args.schedule)
            out[f"{name}: {stage}"] = {**info, **m.as_dict()}
    return out, {}


@torch.no_grad()
def bits_per_byte(model, seq: int, windows: int = 200) -> float:
    data = ShakespeareBytes("test").data
    tot = n = 0
    for s in range(0, min(len(data) - seq - 1, windows * seq), seq):
        x = data[s : s + seq + 1][None]
        tot += F.cross_entropy(model(x[:, :-1])[0], x[0, 1:], reduction="sum").item()
        n += seq
    return tot / n / math.log(2)


def test_fn(models, args):
    rng = random.Random(99_999)
    held = [make(args.task, rng, args.level) for _ in range(args.eval)]
    out: dict = {"task": args.task}
    for name, model in models.items():
        out[name] = {
            "score": sum(score(args.task, model.complete(e.prompt), e) for e in held) / len(held),
            "shakespeare_bpb": bits_per_byte(model, args.seq),
        }
        if len(model.branches) > 1:
            out[name]["branch_gain_by_block"] = model.gains()
        if model.gated:  # share of (block, byte) re-read gates open on the answer bytes vs the prompt bytes
            x, mk = segment_tensors(rows(held), args.seq)
            model(x[:, :-1])
            g = torch.stack(model.gates()).ge(0.5).float()
            out[name]["reread_open"] = {
                "answer": g[:, mk.bool()].mean().item(),
                "prompt": g[:, (x[:, :-1] != 0) & ~mk.bool()].mean().item(),
            }
    return out


@torch.no_grad()
def infer_fn(models, args):
    e = make(args.task, random.Random(123), args.level)
    prompt = torch.tensor(list(ShakespeareBytes("test").data[: args.seq].tolist()))[None]
    out = {}
    for name, model in models.items():
        with Meter() as m:
            ans = model.complete(e.prompt, 24)
        cache = model.new_cache()
        t0 = time.perf_counter()
        logits = model(prompt, cache)
        t1 = time.perf_counter()
        for _ in range(64):
            logits = model(logits[:, -1:].argmax(-1), cache)
        t2 = time.perf_counter()
        out[name] = {
            "answer_ms": m.wall_s * 1e3,
            "answer": ans,
            "reference": e.answer,
            f"prefill_{args.seq}_ms": (t1 - t0) * 1e3,
            "decode_ms_per_byte": (t2 - t1) * 1e3 / 64,
        }
    return out


EXAMPLE = Example("13_hybrid_lm", __doc__ or "", add_args, build, train_fn, test_fn, infer_fn, runtime_args=("eval",))

if __name__ == "__main__":
    run(EXAMPLE)
