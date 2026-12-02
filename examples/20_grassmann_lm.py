"""Causal Grassmann mixing (arXiv:2512.19428) vs size-matched attention, as byte LMs on FineWeb-Edu.

The Grassmann layer replaces attention with local geometry: reduce h_t to z_t in R^r, encode each pair
(z_{t-D}, z_t) for D in a fixed offset set as Plücker coordinates of the plane they span (a point on Gr(2, r)),
average, project back to d and gate-fuse with h_t (src/lilbits/mixers/grassmann.py). The paper pairs z_t with
z_{t+D}, which reads the future; here every pair looks back (tests/test_grassmann.py checks there is no leak).

Models (models/grassmann_lm.py, the paper's post-LN backbone; both have learned positions and a tied byte head):
    attention     d x layers, 4 heads (the baseline)
    grassmann     same backbone, mixer rank r, offsets {1, 2, 4, 8, 12, 16} (the paper's 6-layer schedule);
                  --per-offset gives each offset its own Plücker projection (not in the paper; it closes most of the
                  gap to attention, results/grassmann/README.md)

    uv run python examples/20_grassmann_lm.py train runs/grass/attn.pt --arch attention
    uv run python examples/20_grassmann_lm.py train runs/grass/g32.pt --arch grassmann --rank 32
    uv run python examples/20_grassmann_lm.py speed --arch attention --out runs/grass/speed.jsonl   # prefill, decode
    uv run python examples/20_grassmann_lm.py table runs/grass/*.pt

Training is the flagship's loop: FineWeb-Edu bytes, batch 16 x 256, AdamW (0.9, 0.95), wd 0.01, warmup + cosine,
grad clip 1.0, --bytes-per-param 20 by default, one thread. Held-out bpb: 64 batches of 8 x 256 from the test split.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from lilbits.corpus import CorpusBytes
from lilbits.mixers.grassmann import PAPER_OFFSETS
from lilbits.models.grassmann_lm import ByteLM, state_bytes

EVAL_BATCHES, EVAL_BATCH, EVAL_SEQ = 64, 8, 256


def build(a) -> ByteLM:
    offsets = tuple(int(o) for o in a.offsets.split(","))
    return ByteLM(
        a.arch,
        d=a.d,
        n_layers=a.layers,
        n_heads=a.heads,
        rank=a.rank,
        offsets=offsets,
        max_len=a.seq,
        prenorm=a.prenorm,
        per_offset=a.per_offset,
    )


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def held_out_bpb(m, corpus: str) -> float:
    m.eval()
    src = CorpusBytes("test", seed=999, source=corpus)
    tot = sum(m.loss(src.sample(EVAL_BATCH, EVAL_SEQ)).item() for _ in range(EVAL_BATCHES))
    m.train()
    return tot / EVAL_BATCHES / math.log(2)


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    m = build(a)
    P = n_params(m)
    steps = a.steps or math.ceil(a.bytes_per_param * P / (a.batch * a.seq))
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))
    )
    src = CorpusBytes("train", seed=a.seed, source=a.corpus)
    print(f"{a.arch}: {P:,} params, {steps} steps ({steps * a.batch * a.seq / P:.1f} bytes / param)", flush=True)
    t0, step_times, curve = time.time(), [], []
    for s in range(steps):
        ts = time.perf_counter()
        loss = m.loss(src.sample(a.batch, a.seq))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        step_times.append(time.perf_counter() - ts)
        if s % a.log_every == 0 or s == steps - 1:
            curve.append((s, loss.item() / math.log(2)))
            print(f"step {s:5d}  train bpb {curve[-1][1]:.3f}  {time.time() - t0:6.0f}s", flush=True)
    bpb = held_out_bpb(m, a.corpus)
    res = {
        "arch": a.arch, "d": a.d, "layers": a.layers, "rank": a.rank if a.arch == "grassmann" else None,
        "offsets": a.offsets if a.arch == "grassmann" else None, "prenorm": a.prenorm, "per_offset": a.per_offset,
        "params": P, "steps": steps,
        "bytes_per_param": steps * a.batch * a.seq / P, "held_out_bpb": bpb,
        "train_s_per_step": sorted(step_times[10:] or step_times)[len(step_times[10:] or step_times) // 2],
        "train_wall_s": time.time() - t0, "curve": curve, "corpus": a.corpus,
    }  # fmt: skip
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}), flush=True)
    Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"args": vars(a), "model": m.state_dict(), "result": res}, a.ckpt)


def _time(fn, reps: int) -> float:
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2]


@torch.no_grad()
def speed(a):
    """One untrained model (--arch etc.) with a long position table (weights do not change the cost): batch-1
    prefill throughput at several lengths, inference state bytes, and decode ms/byte after a prompt of each length,
    one thread. --out appends a JSON line."""
    torch.set_num_threads(1)
    lens = [int(x) for x in a.lengths.split(",")]
    saved, a.seq = a.seq, max(lens) + a.gen
    m = build(a).eval()
    a.seq = saved
    name = a.arch + (f" r{a.rank}" if a.arch == "grassmann" else "") + (" per-offset" if a.per_offset else "")
    row = {"model": name, "params": n_params(m)}
    for L in lens:
        x = torch.randint(0, 256, (1, L))
        row[f"prefill_Bps_{L}"] = L / _time(lambda x=x: m(x), 5)
    for L in lens:
        _, st = m(torch.randint(0, 256, (1, L)))
        row[f"state_bytes_{L}"] = state_bytes(st)
        tok = torch.randint(0, 256, (1, 1))

        def dec(st=st, tok=tok):
            s = st
            for _ in range(a.gen):
                _, s = m(tok, s)

        row[f"decode_ms_per_B_at_{L}"] = 1000 * _time(dec, 3) / a.gen
    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


def table(a):
    rows = [torch.load(p, weights_only=False)["result"] for p in a.ckpts]
    print("| model | params | bytes / param | held-out bpb | train s / step (1 thread) |")
    print("|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: r["held_out_bpb"]):
        name = f"{r['arch']} d{r['d']} x{r['layers']}" + (f", r{r['rank']}" if r["rank"] else "")
        name += ", pre-norm" if r.get("prenorm") else ""
        name += ", per-offset W" if r.get("per_offset") else ""
        if r["offsets"] and r["offsets"] != ",".join(map(str, PAPER_OFFSETS)):
            name += f", offsets {r['offsets']}"
        print(
            f"| {name} | {r['params'] / 1e6:.2f}M | {r['bytes_per_param']:.1f} | {r['held_out_bpb']:.4f} "
            f"| {r['train_s_per_step']:.3f} |"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(p):
        p.add_argument("--arch", default="grassmann", choices=["grassmann", "attention"])
        p.add_argument("--d", type=int, default=128)
        p.add_argument("--layers", type=int, default=6)
        p.add_argument("--heads", type=int, default=4)
        p.add_argument("--rank", type=int, default=32)
        p.add_argument("--offsets", default=",".join(map(str, PAPER_OFFSETS)))
        p.add_argument("--seq", type=int, default=256)
        p.add_argument("--prenorm", action="store_true", help="pre-norm residual layers instead of the paper's post-LN")
        p.add_argument("--per-offset", action="store_true", help="grassmann: one Plücker projection per offset")

    t = sub.add_parser("train")
    t.add_argument("ckpt")
    model_args(t)
    t.add_argument("--corpus", default="fineweb_edu")
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--bytes-per-param", type=float, default=20)
    t.add_argument("--steps", type=int, default=0, help="> 0 overrides --bytes-per-param")
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=250)
    s = sub.add_parser("speed")
    model_args(s)
    s.add_argument("--lengths", default="256,1024,4096")
    s.add_argument("--gen", type=int, default=64)
    s.add_argument("--out", default="", help="append the result as one JSON line")
    tb = sub.add_parser("table")
    tb.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    {"train": train, "speed": speed, "table": table}[a.cmd](a)


if __name__ == "__main__":
    main()
