"""End-to-end micro pipeline for training a tool-using LLM agent the modern way, on one GPU, served on one CPU core.

    stage 1  pretrain   next-byte prediction on 80% WikiText-103 + 20% world prose (lilbits.agent_world.prose_corpus:
                        the four logic tasks' rules and problem setups, no questions or answers)
    stage 2  midtrain   long-context, variable-length continued pretraining on the same data: windows of 512-4,096
                        bytes (stage 1: 128-1,024); bits per byte by position out to 8 KB
    stage 3  sft        chat episodes with worked solutions: question, solver-written work in computable order, a
                        `check` tool call, the tool's result, the answer; L0 -> L2 with the smooth curriculum; 30%
                        start with a guess the tool rejects and the model fixes
    stage 4  grpo       the same episodes played on the Rust engine, rewarded by the Reasoning Gym verifier

Every stage draws from one shared world (lilbits.agent_world), so content lines up from prose to environment. Level 3
is never trained on. The plan: https://claude.ai/artifact/Tuw1cGrnPXeiXpZQwW3Uk1

    uv run --extra rg python examples/22_agent_pipeline.py pretrain runs/22/s1.pt
    uv run --extra rg python examples/22_agent_pipeline.py midtrain runs/22/s1.pt runs/22/s2.pt
    uv run --extra rg python examples/22_agent_pipeline.py sft runs/22/s2.pt runs/22/s3.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ex20", HERE / "20_wikitext_reasoning_gym.py")
ex20 = importlib.util.module_from_spec(_spec)
sys.modules["ex20"] = ex20
_spec.loader.exec_module(ex20)

from lilbits import agent_world as W  # noqa: E402
from lilbits.corpus import CorpusBytes  # noqa: E402
from lilbits.measure import Meter  # noqa: E402

ARCH = "hnet"
S1 = {"bytes_per_param": 100, "prose_frac": 0.2, "prose_per_task_level": 1500, "lr": 3e-3, "wd": 0.01,
      "bytes_per_step": 8192, "windows": (128, 256, 512, 1024), "seed": 0}  # fmt: skip
# stage 2: the same data, long and variable windows, continued from stage 1 at a lower peak lr
S2 = {"steps": 3000, "prose_frac": 0.2, "lr": 1e-3, "wd": 0.01, "bytes_per_step": 16384,
      "windows": (512, 1024, 2048, 4096), "seed": 2}  # fmt: skip
POSITIONS = ((0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192))


def _bytes(text: str, dev: str) -> torch.Tensor:
    return torch.frombuffer(bytearray(text.encode()), dtype=torch.uint8).to(dev)


@torch.no_grad()
def bpb_on(model, data: torch.Tensor, dev: str, rows: int = 64, length: int = 512, seed: int = 999) -> float:
    g = torch.Generator(device=dev).manual_seed(seed)
    ix = torch.randint(0, len(data) - length - 1, (rows, 1), device=dev, generator=g)
    x = data[ix + torch.arange(length + 1, device=dev)].long()
    model.eval()
    tot = 0.0
    for xb in x.split(16):
        logits = model(xb[:, :-1])[0]
        tot += F.cross_entropy(logits.flatten(0, 1), xb[:, 1:].flatten()).item() * len(xb)
    model.train()
    return tot / rows / math.log(2)


@torch.no_grad()
def bpb_by_position(model, data: torch.Tensor, dev: str, rows: int = 16, seed: int = 998) -> dict:
    """Held-out bits per byte by byte position in 8 KB windows: does the model still use context past its training
    windows?"""
    g = torch.Generator(device=dev).manual_seed(seed)
    L = POSITIONS[-1][1]
    ix = torch.randint(0, len(data) - L - 1, (rows, 1), device=dev, generator=g)
    x = data[ix + torch.arange(L + 1, device=dev)].long()
    model.eval()
    ce = torch.cat([F.cross_entropy(model(xb[:, :-1])[0].transpose(1, 2), xb[:, 1:], reduction="none")
                    for xb in x.split(4)]).mean(0) / math.log(2)  # fmt: skip
    model.train()
    return {f"{lo}-{hi}": ce[lo:hi].mean().item() for lo, hi in POSITIONS}


def stage_data(dev: str) -> dict:
    t = time.perf_counter()
    d = {"wiki": CorpusBytes("train", source=ex20.CORPUS).data.to(dev),
         "prose": _bytes(W.prose_corpus(S1["prose_per_task_level"]), dev),
         "wiki_test": CorpusBytes("test", source=ex20.CORPUS).data.to(dev),
         # held-out world prose: the setups of the test problems (never trained on), levels 0-3, grouped by task
         "prose_test": _bytes("\n\n".join(W.prose(p) for lv in range(4) for p in W.test_set(lv)), dev)}  # fmt: skip
    d["data_s"] = time.perf_counter() - t
    return d


def lm_stage(model, hp: dict, d: dict, steps: int, log_every: int, compile_: bool = False) -> dict:
    """Next-byte training on WikiText + world prose rows (prose_frac), each step's window drawn from hp windows at a
    fixed byte budget per step; cosine lr from hp lr."""
    dev = ex20.device()
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], betas=(0.9, 0.95), weight_decay=hp["wd"], fused=True)
    step_fn = lambda x: ex20.fl.loss_fn(model, x)[0]
    if compile_:  # the H-Net recompiles per window length and patch count: ~5 min of warmup for a small speedup
        step_fn = torch.compile(step_fn, dynamic=False)
    g = torch.Generator(device=dev).manual_seed(hp["seed"])
    gl = torch.Generator().manual_seed(hp["seed"] + 1)
    log, losses = [], []
    torch.cuda.reset_peak_memory_stats()
    with Meter() as mt, ex20.GpuPower() as pw:
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            L = hp["windows"][int(torch.randint(len(hp["windows"]), (1,), generator=gl))]
            B = max(1, hp["bytes_per_step"] // L)
            n_p = int((torch.rand(B, generator=gl) < hp["prose_frac"]).sum())
            rows = []
            for data, n in ((d["prose"], n_p), (d["wiki"], B - n_p)):
                if n:
                    ix = torch.randint(0, len(data) - L - 1, (n, 1), device=dev, generator=g)
                    rows.append(data[ix + torch.arange(L + 1, device=dev)])
            x = torch.cat(rows).long()
            for grp in opt.param_groups:
                grp["lr"] = ex20.fl.lr_at(step - 1, steps, hp["lr"])
            loss = step_fn(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            if step % log_every == 0 or step == steps:
                row = {"step": step, "train_bpb": torch.stack(losses).mean().item() / math.log(2),
                       "s": time.perf_counter() - t0}  # fmt: skip
                log.append(row)
                print(json.dumps(row), flush=True)
                losses = []
        torch.cuda.synchronize()
    rec = ex20.stage_record(mt, pw, steps * hp["bytes_per_step"], 0.0)
    rec["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
    return {**rec, "steps": steps, "log": log}


def lm_eval(model, d: dict) -> dict:
    dev = ex20.device()
    return {"bpb_wikitext": bpb_on(model, d["wiki_test"], dev), "bpb_world_prose": bpb_on(model, d["prose_test"], dev),
            "by_position_wikitext": bpb_by_position(model, d["wiki_test"], dev),
            "by_position_world_prose": bpb_by_position(model, d["prose_test"], dev)}  # fmt: skip


def cmd_pretrain(a) -> dict:
    """Stage 1: WikiText-103 + world prose, windows of 128-1,024 bytes, steps from bytes per parameter."""
    dev = ex20.device()
    cfg = {**ex20.ARCHS[ARCH], **ex20.TRAIN, "corpus": ex20.CORPUS}
    torch.manual_seed(S1["seed"])
    model = ex20.build(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    d = stage_data(dev)
    steps = a.steps or math.ceil(S1["bytes_per_param"] * n_params / S1["bytes_per_step"])
    print(f"stage 1: {n_params:,} params, {steps} steps x {S1['bytes_per_step']} bytes, world prose "
          f"{len(d['prose']) / 1e6:.1f} MB ({S1['prose_frac']:.0%} of rows), data built in {d['data_s']:.0f} s",
          flush=True)  # fmt: skip
    rec = lm_stage(model, S1, d, steps, a.log_every, a.compile)
    res = lm_eval(model, d)
    cfg["pretrain"] = {**S1, **rec, **res, "data_s": d["data_s"]}
    cfg["eval"] = {"bytes_per_patch": 5.9}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": steps, "log": rec["log"]}, a.out)
    print(json.dumps({"stage": 1, **res, "wall_s": rec["wall_s"], "gpu_kj": rec["gpu_energy_kj"],
                      "peak_vram_mib": rec["peak_vram_mib"]}), flush=True)  # fmt: skip
    return res


def cmd_midtrain(a) -> dict:
    """Stage 2: long-context, variable-length continued pretraining from stage 1 on the same data (windows
    512-4,096 bytes); bits per byte by position out to 8 KB, before and after."""
    dev = ex20.device()
    model, ck = ex20.load(a.src)
    cfg = ck["cfg"]
    model = model.to(dev).train()
    d = stage_data(dev)
    before = lm_eval(model, d)
    hp = {**S2, "steps": a.steps or S2["steps"]}
    print(f"stage 2 from {a.src}: {hp['steps']} steps x {hp['bytes_per_step']} bytes, windows {hp['windows']}",
          flush=True)  # fmt: skip
    rec = lm_stage(model, hp, d, hp["steps"], a.log_every, False)
    after = lm_eval(model, d)
    cfg = {**cfg, "midtrain": {**hp, **rec, "before": before, **after}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": hp["steps"], "log": rec["log"]}, a.out)
    print(json.dumps({"stage": 2, "wall_s": rec["wall_s"], "gpu_kj": rec["gpu_energy_kj"],
                      "peak_vram_mib": rec["peak_vram_mib"]}), flush=True)  # fmt: skip
    for k in ("wikitext", "world_prose"):
        print(f"bits per byte by position, {k}: " + ", ".join(
            f"{pos} {before['by_position_' + k][pos]:.3f} -> {after['by_position_' + k][pos]:.3f}"
            for pos in before["by_position_" + k]), flush=True)  # fmt: skip
    return after


# --- stage 3: instruct SFT on agent episodes with worked solutions -------------------------------------------------


def pack(pairs: list[tuple[bytes, list[bool]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[(bytes, trained mask)] -> right-padded bytes (N, T), target mask (N, T - 1), lengths (N,)."""
    T = max(len(b) for b, _ in pairs)
    x = torch.zeros(len(pairs), T, dtype=torch.uint8)
    m = torch.zeros(len(pairs), T - 1, dtype=torch.bool)
    for i, (b, mk) in enumerate(pairs):
        x[i, : len(b)] = torch.frombuffer(bytearray(b), dtype=torch.uint8)
        m[i, : len(b) - 1] = torch.tensor(mk[1:], dtype=torch.bool)  # target t+1 is trained when its byte is
    return x, m, torch.tensor([len(b) for b, _ in pairs])


def train_levels(model, cfg: dict, levels: list[list[tuple[bytes, list[bool]]]], hp: dict, replay, log_every: int,
                 tag: str) -> dict:  # fmt: skip
    """Masked next-byte training over difficulty levels with the smooth curriculum (one level per batch; the
    frontier mixes level floor(p) and the next by the fraction of p, 30% of batches replay easier levels; p rises
    while the frontier loss is below the gate, and is pushed to reach the top by 75% of the steps), plus `replay`
    rows of stage 1 text with full loss in every batch. Batches are capped at max_bytes of padded bytes."""
    import random

    dev = ex20.device()
    data = []
    for pairs in levels:
        x, m, ln = pack(pairs)
        data.append((x.to(dev), m.to(dev), ln.to(dev)))
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], betas=(0.9, 0.95), weight_decay=hp["wd"], fused=True)
    g = torch.Generator(device=dev).manual_seed(hp["seed"])
    rl = random.Random(hp["seed"])
    top, prog, ema, log, losses, progress = len(levels) - 1, 0.0, None, [], [], []
    torch.cuda.reset_peak_memory_stats()
    with Meter() as mt, ex20.GpuPower() as pw:
        t0 = time.perf_counter()
        for step in range(1, hp["steps"] + 1):
            k = int(prog)
            if k > 0 and rl.random() < 0.3:
                lv = rl.randrange(k)
            else:
                lv = k + 1 if k < top and rl.random() < prog - k else k
            X, M, ln = data[lv]
            idx = torch.randint(0, len(X), (hp["rows"],), device=dev, generator=g)
            T = min(X.shape[1], max(128, 1 << (int(ln[idx].max()) - 1).bit_length()))
            idx = idx[: max(4, min(len(idx), hp["max_bytes"] // T))]
            x, m = X[idx, :T].long(), M[idx, : T - 1]
            n_text = 0
            if replay is not None and hp["replay"]:
                n_text = max(1, round(hp["replay"] * len(idx)))
                corpus = replay[int(rl.random() < 0.5)]
                ix = torch.randint(0, len(corpus) - T, (n_text, 1), device=dev, generator=g)
                x = torch.cat([x, corpus[ix + torch.arange(T, device=dev)].long()])
            for grp in opt.param_groups:
                grp["lr"] = ex20.fl.lr_at(step - 1, hp["steps"], hp["lr"])
            loss = ex20.ft_loss(model, x, m, n_text)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            if top:
                if lv >= k:
                    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
                if ema is not None and ema < hp["gate"] and step > 100:
                    prog = min(top, prog + top / (0.4 * hp["steps"]))
                prog = max(prog, min(top, top * (step / hp["steps"] - 0.15) / 0.6))
            if step % log_every == 0 or step == hp["steps"]:
                row = {"stage": tag, "step": step, "loss": torch.stack(losses).mean().item(),
                       "progress": round(prog, 2), "s": time.perf_counter() - t0}  # fmt: skip
                log.append(row)
                progress.append((step, round(prog, 2)))
                print(json.dumps(row), flush=True)
                losses = []
        torch.cuda.synchronize()
    return {**ex20.stage_record(mt, pw, 0, 0.0), "steps": hp["steps"], "progress": progress, "log": log}


def engine(ckpt: str):
    """The checkpoint as the Rust engine runs it (W8A8 export next to the checkpoint)."""
    import numpy as np

    ex20.cmd_export(argparse.Namespace(ckpt=ckpt))
    ck = torch.load(ckpt, weights_only=False)
    return ex20.fl.runtime(dict(np.load(Path(ckpt).with_suffix(".w8a8.npz"))), ck["cfg"])


def pinned(core: int = 2):
    import contextlib
    import os

    @contextlib.contextmanager
    def cm():
        old = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {core})
        try:
            yield
        finally:
            os.sched_setaffinity(0, old)

    return cm()


def print_levels(name: str, ev: dict, metric: str = "acc") -> None:
    print(f"\n{name}: {metric} by task, levels L0 / L1 / L2 / L3 (L3 never trained)")
    for t in W.TASKS:
        v = [ev.get(f"{t}/L{lv}", {}).get(metric, float("nan")) for lv in range(4)]
        print(f"  {t:16s} " + " / ".join(f"{100 * x:3.0f}" for x in v))
    means = [sum(ev.get(f"{t}/L{lv}", {}).get(metric, float("nan")) for t in W.TASKS) / len(W.TASKS)
             for lv in range(4)]  # fmt: skip
    print(f"  {'task mean':16s} " + " / ".join(f"{100 * x:3.0f}" for x in means), flush=True)


S3 = {"steps": 3000, "rows": 64, "max_bytes": 65536, "lr": 1e-3, "wd": 0.01, "n_per_task": 3000, "wrong_first": 0.3,
      "replay": 0.0, "gate": 0.2, "seed": 1}  # fmt: skip


def engine_eval_agent(ckpt: str, n_per_task: int = 100, pass_k: int = 16, k_per_task: int = 25) -> dict:
    """Stage 3/4 eval on the engine (W8A8, one pinned core): every test episode at L0-L3 played greedily with the
    real tool; final-answer accuracy, valid episodes, tool calls that parse, guesses fixed after `check`, tool calls
    and µs per episode; pass@k on the first k_per_task problems per task at L0-L2 (sampled episodes)."""
    import numpy as np

    lm = engine(ckpt)
    res, lat, calls = {}, [], []
    with pinned():
        for lv in range(4):
            for p in W.test_set(lv, n_per_task):
                t = time.perf_counter()
                o = W.run_episode(lm, p)
                lat.append(time.perf_counter() - t)
                calls.append(len(o["calls"]))
                r = res.setdefault(f"{p.task}/L{lv}", {"acc": [], "valid": [], "parsed": [], "fixed": []})
                ok = o["answer"] is not None and W.score(p, o["answer"]) >= 1.0
                r["acc"].append(float(ok))
                r["valid"].append(float(o["valid"]))
                r["parsed"].extend(float(res_ != "bad format") for _, res_ in o["calls"])
                if o["calls"] and o["calls"][0][1] != "ok":
                    r["fixed"].append(float(ok))
        rng = np.random.default_rng(0)
        for lv in range(3):
            per: dict = {}
            for p in W.test_set(lv, n_per_task):
                if len(per.setdefault(p.task, [])) >= k_per_task:
                    continue
                hit = any(
                    (o := W.run_episode(lm, p, greedy=False, rng=rng))["answer"] is not None
                    and W.score(p, o["answer"]) >= 1.0
                    for _ in range(pass_k)
                )
                per[p.task].append(float(hit))
            for t, v in per.items():
                res[f"{t}/L{lv}"]["pass@k"] = v
    out = {k: {m: (sum(v) / len(v) if v else float("nan")) for m, v in r.items()} for k, r in res.items()}
    out["_us_per_episode"] = 1e6 * sum(lat) / len(lat)
    out["_calls_per_episode"] = sum(calls) / len(calls)
    Path(ckpt).with_suffix(".eval3.json").write_text(json.dumps(out, indent=1))
    return out


def cmd_sft(a) -> dict:
    """Stage 3: chat episodes with worked solutions and the check tool (assistant bytes trained), levels L0 -> L2
    with the smooth curriculum (L3 held out); 30% of episodes start with a guess the tool rejects.
    --scratch: the skip control (no stages 1-2)."""
    import random

    dev = ex20.device()
    if a.scratch:
        cfg = {**ex20.ARCHS[ARCH], **ex20.TRAIN, "corpus": ex20.CORPUS}
        torch.manual_seed(S3["seed"])
        model = ex20.build(cfg)
    else:
        model, ck = ex20.load(a.src)
        cfg = ck["cfg"]
    model = model.to(dev).train()
    hp = {**S3, "steps": a.steps or S3["steps"]}
    if getattr(a, "wrong_first", None) is not None:
        hp["wrong_first"] = a.wrong_first
    rng = random.Random(hp["seed"])
    t = time.perf_counter()
    levels = [[W.episode(p, rng, wrong_first=rng.random() < hp["wrong_first"])
               for p in W.problems("train", lv, hp["n_per_task"])] for lv in range(3)]  # fmt: skip
    if getattr(a, "self_fix", None):  # self-correction episodes from that model's own failed first attempts
        import numpy as np  # noqa: F401

        fck = torch.load(a.self_fix, weights_only=False)
        engine(a.self_fix)  # writes the W8A8 export
        npz = str(Path(a.self_fix).with_suffix(".w8a8.npz"))
        for lv in range(3):
            probs = W.problems("train", lv, hp["n_per_task"] // 2, block=2)
            fails = W.failed_attempts(npz, fck["cfg"], probs)
            levels[lv] += [W.fix_episode(p, work, wit) for p, work, wit in fails]
            print(f"  L{lv}: {len(fails)} failed first attempts of {len(probs)} -> self-fix episodes", flush=True)
        hp["self_fix"] = a.self_fix
    data_s = time.perf_counter() - t
    src = "scratch" if a.scratch else a.src
    print(f"stage 3 (from {src}): {sum(map(len, levels))} episodes over L0-L2, data built in {data_s:.0f} s",
          flush=True)  # fmt: skip
    rec = train_levels(model, cfg, levels, hp, None, a.log_every, "3")
    cfg = {**cfg, "sft": {**hp, **rec, "data_s": data_s, "from": src}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": hp["steps"], "log": rec["log"]}, a.out)
    print(json.dumps({"stage": 3, "out": a.out, "wall_s": rec["wall_s"], "gpu_kj": rec["gpu_energy_kj"]}), flush=True)
    report_agent(a.out, "stage 3")
    return rec


def report_agent(ckpt: str, name: str) -> dict:
    ev = engine_eval_agent(ckpt)
    for metric in ("acc", "valid", "parsed", "fixed", "pass@k"):
        print_levels(f"{name} {metric}", ev, metric)
    print(f"  engine: {ev['_us_per_episode']:.0f} µs / episode, {ev['_calls_per_episode']:.2f} tool calls / episode",
          flush=True)  # fmt: skip
    return ev


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pretrain", help="stage 1")
    p.add_argument("out")
    p.add_argument("--steps", type=int, default=0, help="default: 100 bytes per parameter")
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--compile", action="store_true")
    m = sub.add_parser("midtrain", help="stage 2")
    m.add_argument("src")
    m.add_argument("out")
    m.add_argument("--steps", type=int, default=0)
    m.add_argument("--log-every", type=int, default=250)
    f = sub.add_parser("sft", help="stage 3")
    f.add_argument("src", nargs="?")
    f.add_argument("out")
    f.add_argument("--scratch", action="store_true", help="control: no stages 1-2")
    f.add_argument("--self-fix", help="add self-correction episodes from this checkpoint's own failed attempts")
    f.add_argument("--wrong-first", type=float, help=f"share of rejected-guess episodes (default {S3['wrong_first']})")
    f.add_argument("--steps", type=int, default=0)
    f.add_argument("--log-every", type=int, default=250)
    e = sub.add_parser("eval", help="engine eval of an agent checkpoint (stage 3 / 4)")
    e.add_argument("ckpt")
    a = ap.parse_args()
    if a.cmd == "eval":
        report_agent(a.ckpt, Path(a.ckpt).stem)
        return
    {"pretrain": cmd_pretrain, "midtrain": cmd_midtrain, "sft": cmd_sft}[a.cmd](a)


if __name__ == "__main__":
    main()
