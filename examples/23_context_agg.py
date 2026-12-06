"""Context-vector cross-attention with GNN-style aggregation (models/context_agg.py) vs the same SpaceHNet without it.

Once per patch, the main network builds a context vector from a read of the input (the byte encoder's output at the
patch boundary) and its own hidden state, uses it as the query of a causal scan over every input byte so far, and
aggregates the gated messages GNN-style (sum or mean; softmax is plain cross-attention, for reference) back into its
hidden state. Pretraining only, FineWeb-Edu, at equal params: the baseline gets the block's ~36K params as a wider
main-network MLP.

    uv run python examples/23_context_agg.py train runs/23/mean.pt --agg mean      # ~40 min on one core
    uv run python examples/23_context_agg.py train runs/23/base.pt --agg none
    uv run python examples/23_context_agg.py bench runs/23/*.pt                     # bpb, MACs, speed, memory
    uv run python examples/23_context_agg.py table runs/23/*.pt

Defaults: the flagship H-Net (enc 1x64, main 4x96, dec 3x64, align start), AdamW, 20 bytes / param, batch 16 x 256.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from lilbits.corpus import CorpusBytes
from lilbits.measure import Meter
from lilbits.models.context_agg import ContextAggConfig, ContextAggHNet, ContextAggStream
from lilbits.models.space_hnet import SpaceHNet, SpaceHNetConfig, SpaceHNetStream

BASE = {"d_outer": 64, "d_main": 96, "heads_outer": 4, "heads_main": 4, "n_enc": 1, "n_main": 4, "n_dec": 3,
        "align": "start", "max_patch": 16}  # fmt: skip
BASELINE_MLP = 288  # main SwiGLU hidden width that matches the block's params (default 256)
EVAL_BATCHES, EVAL_BATCH = 64, 8


def build(cfg: dict) -> nn.Module:
    if cfg["agg"] == "none":
        return SpaceHNet(SpaceHNetConfig(**BASE, main_mlp=cfg.get("main_mlp", BASELINE_MLP)))
    return ContextAggHNet(ContextAggConfig(**BASE, agg=cfg["agg"], agg_at=cfg["agg_at"], agg_dim=cfg["agg_dim"],
                                           gate_bias=cfg["gate_bias"]))  # fmt: skip


def params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def lr_at(step: int, steps: int, lr: float, warm: float = 0.05) -> float:
    n_warm = max(1, int(warm * steps))
    if step < n_warm:
        return lr * (step + 1) / n_warm
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - n_warm) / max(1, steps - n_warm))))


def held_out(seq: int, batches: int = EVAL_BATCHES) -> list[torch.Tensor]:
    src = CorpusBytes("test", seed=999, source="fineweb_edu")
    return [src.sample(EVAL_BATCH, seq) for _ in range(batches)]


@torch.no_grad()
def bpb(model: nn.Module, batches) -> tuple[float, float]:
    model.eval()
    tot, bpp = 0.0, 0.0
    for x in batches:
        logits, st = model(x[:, :-1])
        tot += F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten()).item()
        bpp += st["bytes_per_patch"]
    model.train()
    return tot / len(batches) / math.log(2), bpp / len(batches)


def cmd_train(a) -> None:
    torch.set_num_threads(a.threads)
    path = Path(a.ckpt)
    cfg = {k: getattr(a, k) for k in ("agg", "agg_at", "agg_dim", "gate_bias", "batch", "seq", "lr", "wd", "seed")}
    ck = torch.load(path, weights_only=False) if path.exists() else None
    if ck is not None:
        cfg = ck["cfg"]
    torch.manual_seed(cfg["seed"])
    model = build(cfg)
    cfg.setdefault("steps", math.ceil(a.bytes_per_param * params(model) / (cfg["batch"] * cfg["seq"])))
    print(f"{cfg['agg']}: {params(model):,} params, {cfg['steps']} steps", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=cfg["wd"])
    step, log = 0, []
    if ck is not None:
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        step, log = ck["step"], ck["log"]
    src = CorpusBytes("train", seed=cfg["seed"], source="fineweb_edu")
    ev = held_out(cfg["seq"], 8)

    def save() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"cfg": cfg, "state": model.state_dict(), "opt": opt.state_dict(), "step": step, "log": log}, tmp)
        tmp.replace(path)

    t0, losses = time.perf_counter(), []
    while step < cfg["steps"]:
        src._g.manual_seed(cfg["seed"] * 1_000_003 + step)  # the batch depends only on (seed, step): resumable
        x = src.sample(cfg["batch"], cfg["seq"])
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg["steps"], cfg["lr"])
        logits, _ = model(x[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        step += 1
        if step % a.log_every == 0 or step == cfg["steps"]:
            e, _ = bpb(model, ev)
            row = {"step": step, "train_bpb": sum(losses) / len(losses) / math.log(2), "eval8_bpb": e,
                   "s_per_step": (time.perf_counter() - t0) / len(losses)}  # fmt: skip
            log.append(row)
            print(json.dumps(row), flush=True)
            t0, losses = time.perf_counter(), []
            save()
    cfg["train_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    save()


def load(p: str) -> tuple[nn.Module, dict]:
    ck = torch.load(p, weights_only=False)
    m = build(ck["cfg"])
    m.load_state_dict(ck["state"])
    return m.eval(), ck


def state_bytes(s) -> int:
    if s is None:
        return 0
    if isinstance(s, torch.Tensor):
        return s.numel() * s.element_size()
    return sum(state_bytes(t) for t in s)


@torch.no_grad()
def cmd_bench(a) -> None:
    """One thread: held-out bpb at 256 and 1,024-byte windows, MACs / byte, prefill (one 2 KB forward) and streaming
    decode speed, decode state size. Run it on an idle machine."""
    torch.set_num_threads(1)
    ev256, ev1k = held_out(256), held_out(1024, 16)
    prompt = held_out(4096, 1)[0][:1, :4096]
    xt = CorpusBytes("test", seed=7, source="fineweb_edu").sample(16, 256)
    for p in a.ckpts:
        m, ck = load(p)
        b256, bpp = bpb(m, ev256)
        b1k, _ = bpb(m, ev1k)
        macs = m.macs_per_byte(bpp, 256) if isinstance(m, ContextAggHNet) else m.macs_per_byte(bpp)
        x = prompt[:, :2048]
        m(x)
        t = time.perf_counter()
        for _ in range(3):
            m(x)
        prefill = 3 * 2048 / (time.perf_counter() - t)
        dec = {}
        for L in (256, 4096):  # time the last 256 bytes of an L-byte stream: min of 3 streams
            times = []
            for _ in range(3):
                s = ContextAggStream(m) if isinstance(m, ContextAggHNet) else SpaceHNetStream(m)
                row = prompt[0, :L].tolist()
                for byte in row[: L - 256]:
                    s.feed(byte)
                t = time.perf_counter()
                for byte in row[L - 256 :]:
                    s.feed(byte)
                times.append((time.perf_counter() - t) / 256 * 1e3)
            dec[L] = min(times)
            st = [s.enc, s.main_a, s.main_b, s.dec] if isinstance(s, ContextAggStream) else [s.enc, s.main, s.dec]
            dec[f"state_{L}"] = state_bytes(st) + (s.cache_bytes() if isinstance(s, ContextAggStream) else 0)
        with torch.enable_grad(), Meter() as mt:  # one training step's extra memory (batch 16 x 256)
            m.train()
            F.cross_entropy(m(xt[:, :-1])[0].flatten(0, 1), xt[:, 1:].flatten()).backward()
            m.zero_grad(set_to_none=True)
            m.eval()
        res = {"ckpt": p, "agg": ck["cfg"]["agg"], "params": params(m), "bpb256": b256, "bpb1024": b1k,
               "bytes_per_patch": bpp, "macs_per_byte_ctx256": macs, "prefill_bytes_per_s": prefill,
               "decode_ms_per_byte_ctx256": dec[256], "decode_ms_per_byte_ctx4096": dec[4096],
               "state_kb_ctx256": dec["state_256"] / 1e3, "state_kb_ctx4096": dec["state_4096"] / 1e3,
               "train_s_per_step": sum(r["s_per_step"] for r in ck["log"]) / len(ck["log"]),
               "train_step_mib": mt.peak_extra_mib, "steps": ck["step"]}  # fmt: skip
        Path(p).with_suffix(".bench.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res), flush=True)


def cmd_table(a) -> None:
    print("| model | params | bpb (256 B windows) | bpb (1 KB windows) | MACs / byte | prefill B/s | "
          "decode ms/B @256 | decode ms/B @4K | state @256 / @4K | train s / step | train step MiB |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for p in a.ckpts:
        f = Path(p).with_suffix(".bench.json")
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        print(f"| {r['agg']} | {r['params']:,} | {r['bpb256']:.4f} | {r['bpb1024']:.4f} | "
              f"{r['macs_per_byte_ctx256'] / 1e3:.0f}K | {r['prefill_bytes_per_s']:,.0f} | "
              f"{r['decode_ms_per_byte_ctx256']:.2f} | {r['decode_ms_per_byte_ctx4096']:.2f} | "
              f"{r['state_kb_ctx256']:.0f} / {r['state_kb_ctx4096']:.0f} KB | {r['train_s_per_step']:.2f} | "
              f"{r['train_step_mib']:.0f} |")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("ckpt")
    t.add_argument("--agg", choices=["none", "sum", "mean", "softmax"], default="mean")
    t.add_argument("--agg-at", type=int, default=2)
    t.add_argument("--agg-dim", type=int, default=64)
    t.add_argument("--gate-bias", type=float, default=-2.0)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--seq", type=int, default=256)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--bytes-per-param", type=float, default=20.0)
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--log-every", type=int, default=250)
    b = sub.add_parser("bench")
    b.add_argument("ckpts", nargs="+")
    tb = sub.add_parser("table")
    tb.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    {"train": cmd_train, "bench": cmd_bench, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
