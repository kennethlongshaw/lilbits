"""H-Net vs plain GDN: pretrain on WikiText-103 on the GPU, run on the CPU engine, post-train on Reasoning Gym.

A micro pipeline for testing techniques on byte LMs that must run in a few MiB on one CPU core. Every stage records
its speed, compute and memory, and one `run` command does all of it in minutes on one GPU.

    models     plain   the flagship's BEST: plain Gated DeltaNet d96 x 4, 4 heads, width-4 q/k/v conv (0.51M params)
               hnet    the flagship's space-patched H-Net with the same conv: enc 1x64, main 4x96 once per word,
                       dec 3x64 (0.74M params; examples/flagship_edge_lm.py BEST_HNET)
    pretrain   WikiText-103 (lilbits.corpus "wikitext103": the whole ~520 MB train split, detokenized), on the GPU
               (fp32 + TF32, torch.compile), batch 32 x 256 bytes, AdamW 3e-3 cosine, steps from --bytes-per-param
               (bytes counted as tokens; default 100: runtime cost depends only on model size, so data is the free
               lever). --seq-mix 128,256,512,1024 draws each step's window length (bytes per step fixed). The corpus
               sits on the GPU as uint8. Records wall time, bytes/s, peak GPU memory (allocated / reserved), process
               RSS, linear-layer FLOPs (6 x MACs/byte x bytes), GPU energy (nvidia-smi power.draw, integrated) and
               held-out bpb by position up to 2 KB.
    engine     export W8A8 to one .lbm and score the official WikiText-103 test rows through the Rust engine; bench
               the standalone CLI `lilbits` (fresh processes, one thread): decode / prefill speed, CPU per byte, RSS.
    finetune   SFT on lilbits.rg_tasks (--tasks easy: spell_backward, chain_sum, word_sequence_reversal,
               letter_counting; --tasks plan: path_star, shortest_path, maze, course_schedule), prompt = question +
               "\\nAnswer: ", loss only on answer + "\\n"; --reads N reads the question N times (RS between reads,
               as `lilbits --reads`); from the pretrained checkpoint or from scratch (--scratch).
    grpo       GRPO with partial credit (lilbits.rg_tasks.reward: exact = 1, else the verifier's partial score or
               0.5 x string similarity): 32 prompts x 8 samples per step, centered group advantages (Dr. GRPO, no std
               scaling), one on-policy update, backpropagated in micro-batches; from a pretrained or SFT checkpoint.
    rg-eval    greedy decode on the engine (W8A8, one thread) until the newline, exact match on 200 unseen problems
               per task at the training settings (test) and one size past them (hard: generalization), plus the
               task verifiers' scores, per-question latency and CPU time; --reads N re-reads at inference only.

    uv run --extra rg python examples/20_wikitext_reasoning_gym.py run runs/20 --scratch      # both archs, easy set
    uv run --extra rg python examples/20_wikitext_reasoning_gym.py run runs/20plan --archs hnet --tasks plan \\
        --reads 2 --seq-mix 128,256,512,1024 --no-grpo
    uv run python examples/20_wikitext_reasoning_gym.py pretrain runs/20/plain.pt --arch plain
    uv run python examples/20_wikitext_reasoning_gym.py export runs/20/plain.pt                # .w8a8.lbm + engine bpb
    uv run --extra rg python examples/20_wikitext_reasoning_gym.py finetune runs/20/plain.pt runs/20/plain_rg.pt
    uv run --extra rg python examples/20_wikitext_reasoning_gym.py grpo runs/20/plain_rg.pt runs/20/plain_g_rg.pt
    uv run --extra rg python examples/20_wikitext_reasoning_gym.py rg-eval runs/20/plain_rg.pt
    uv run python examples/20_wikitext_reasoning_gym.py table runs/20

Results: results/wikitext_rg/README.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flagship_edge_lm as fl

from lilbits.corpus import CorpusBytes
from lilbits.measure import Meter

CORPUS = "wikitext103"
ARCHS = {
    "plain": {k: v for k, v in fl.BEST.items() if k not in ("fmt", "corpus")},
    "hnet": {**{k: v for k, v in fl.BEST_HNET.items() if k != "fmt"}, "heads_outer": 4, "heads_main": 4,
             "conv_size": 4},
}  # fmt: skip
# torch-only ceilings for the deep round (not exportable to the engine): a 4x H-Net and a param-matched transformer
ARCHS["hnet_wide"] = {**ARCHS["hnet"], "d_outer": 128, "d_main": 192}
ARCHS["hnet_loop2"] = {**ARCHS["hnet"], "main_loops": 2}  # torch only: hidden-state loops of the main network
ARCHS["tf"] = {"arch": "tf", "d": 128, "layers": 4, "heads": 4, "max_len": 2048}
TRAIN = {"batch": 32, "seq": 256, "lr": 3e-3, "wd": 0.01, "seed": 0}
GRPO = {"steps": 300, "prompts": 32, "group": 8, "lr": 1e-4, "wd": 0.0, "temperature": 1.0, "max_new": 32, "micro": 64,
        "shaping": True, "std_norm": False}  # fmt: skip
FT = {"steps": 4000, "batch": 64, "lr": 1e-3, "wd": 0.01, "n_per_task": 20000, "text_frac": 0.0}


def taskmod(tasks: str):
    """The task module for a task set: lilbits.algo_tasks (algo, algo_trace) or lilbits.rg_tasks (Reasoning Gym).
    Both give END, examples(split, n, n_test, tasks), score(ex, text) and reward(ex, text, shaping)."""
    if tasks.startswith("algo"):
        from lilbits import algo_tasks

        return algo_tasks
    from lilbits import rg_tasks

    return rg_tasks


class TransformerLM(torch.nn.Module):
    """Param-matched causal transformer ceiling (lilbits.models.tinylm, learned positions), same call convention as
    the GDN models: model(x) -> (logits, {})."""

    def __init__(self, cfg: dict):
        super().__init__()
        from lilbits.models.tinylm import Config, TinyLM

        self.m = TinyLM(Config(vocab_size=256, seq_len=cfg["max_len"], d_model=cfg["d"], n_heads=cfg["heads"],
                               n_layers=cfg["layers"]))  # fmt: skip

    def forward(self, x):
        return self.m(x), {}

    def loss(self, x):
        logits, _ = self(x[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten()), {}

    def macs_per_byte(self, bytes_per_patch: float = 1.0) -> float:
        return sum(m.in_features * m.out_features for m in self.m.modules() if isinstance(m, torch.nn.Linear))


def build(cfg: dict):
    return TransformerLM(cfg) if cfg["arch"] == "tf" else fl.build(cfg)


def load(path: str):
    ck = torch.load(path, weights_only=False)
    m = build(ck["cfg"])
    m.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("pk_render.")})  # renderer: ex 29
    return m.eval(), ck


def macs(model, bpp: float) -> float:
    return model.macs_per_byte(bpp) if isinstance(model, TransformerLM) else fl.macs(model, bpp)


# --- measurement --------------------------------------------------------------------------------------------------


class GpuPower:
    """Samples nvidia-smi power.draw (W) every `interval` s in a thread; .joules is the trapezoid integral."""

    def __init__(self, interval: float = 0.5):
        self.interval, self.samples, self._stop = interval, [], threading.Event()

    def _read(self) -> float | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-i", "0"],
                                 capture_output=True, text=True, timeout=5).stdout  # fmt: skip
            return float(out.split()[0])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def __enter__(self):
        def loop():
            while not self._stop.is_set():
                w = self._read()
                if w is not None:
                    self.samples.append((time.perf_counter(), w))
                self._stop.wait(self.interval)

        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    @property
    def joules(self) -> float:
        s = self.samples
        return sum((t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in itertools.pairwise(s))

    @property
    def mean_w(self) -> float:
        return sum(w for _, w in self.samples) / max(1, len(self.samples))


def device() -> str:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return "cuda"
    return "cpu"


def gpu_mem() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {"gpu_peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
            "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}  # fmt: skip


def stage_record(mt: Meter, pw: GpuPower, n_bytes: int, flops: float) -> dict:
    return {
        "wall_s": mt.wall_s, "cpu_s": mt.cpu_s, "rss_peak_extra_mib": mt.peak_extra_mib, **gpu_mem(),
        "bytes": n_bytes, "bytes_per_s": n_bytes / mt.wall_s, "linear_flops": flops,
        "gpu_energy_kj": pw.joules / 1e3, "gpu_mean_w": pw.mean_w,
    }  # fmt: skip


# --- pretraining --------------------------------------------------------------------------------------------------


def eval_rows() -> torch.Tensor:
    """The flagship's held-out rows (64 x 8 x 256, seed 999) from the WikiText-103 test split, as one (512, 257)."""
    return torch.cat(fl.held_out(CORPUS))


@torch.no_grad()
def torch_bpb(model, rows: torch.Tensor, dev: str) -> tuple[float, float]:
    model.eval()
    tot, bpp = 0.0, []
    for x in rows.split(64):
        loss, st = fl.loss_fn(model, x.to(dev))
        tot += loss.item() * len(x)
        bpp.append(st.get("bytes_per_patch", 1.0))
    model.train()
    return tot / len(rows) / math.log(2), sum(bpp) / len(bpp)


@torch.no_grad()
def bpb_by_position(model, dev: str, n_rows: int = 32, length: int = 2048) -> dict:
    """Held-out bpb by byte position in long windows of the test split (does the state hold past the training
    windows?): buckets [0, 256), [256, 512), [512, 1024), [1024, 2048)."""
    src = CorpusBytes("test", seed=998, source=CORPUS)
    x = src.sample(n_rows, length).to(dev)
    model.eval()
    logits = model(x[:, :-1])[0]
    ce = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none").mean(0) / math.log(2)
    model.train()
    edges = [0, 256, 512, 1024, length]
    return {f"{lo}-{hi}": ce[lo:hi].mean().item() for lo, hi in itertools.pairwise(edges)}


def cmd_pretrain(a) -> dict:
    dev = device()
    path = Path(a.ckpt)
    cfg = {**ARCHS[a.arch], **TRAIN, "corpus": CORPUS, "bytes_per_param": a.bytes_per_param}
    for k in ("batch", "seq", "lr"):
        if getattr(a, k, None):
            cfg[k] = getattr(a, k)
    torch.manual_seed(cfg["seed"])
    model = fl.build(cfg).to(dev)
    n_params = fl.params(model)
    # --seq-mix: each step's window length is drawn from the list, batch = batch x seq / length (bytes per step fixed)
    mix = [int(v) for v in a.seq_mix.split(",")] if getattr(a, "seq_mix", None) else None
    if mix:
        cfg["seq_mix"] = mix
    cfg["steps"] = math.ceil(a.bytes_per_param * n_params / (cfg["batch"] * cfg["seq"]))
    n_bytes = cfg["steps"] * cfg["batch"] * cfg["seq"]
    data = CorpusBytes("train", source=CORPUS).data.to(dev)
    print(f"{a.arch}: {n_params:,} params, {cfg['steps']} steps x {cfg['batch']} x {mix or cfg['seq']} = "
          f"{n_bytes / 1e6:.1f} MB = {n_bytes / len(data):.2f} epochs of WikiText-103, "
          f"{a.bytes_per_param:g} bytes / param", flush=True)  # fmt: skip
    rows = eval_rows()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=cfg["wd"],
                            fused=dev == "cuda")  # fmt: skip
    step_fn = lambda x: fl.loss_fn(model, x)[0]
    if not a.no_compile:
        step_fn = torch.compile(step_fn, dynamic=False)
    g = torch.Generator(device=dev).manual_seed(cfg["seed"])
    lens = torch.Generator().manual_seed(cfg["seed"] + 1)
    log, losses = [], []
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with Meter() as mt, GpuPower() as pw:
        t0 = time.perf_counter()
        for step in range(1, cfg["steps"] + 1):
            L = mix[int(torch.randint(len(mix), (1,), generator=lens))] if mix else cfg["seq"]
            B = max(1, cfg["batch"] * cfg["seq"] // L)
            ix = torch.randint(0, len(data) - L - 1, (B, 1), device=dev, generator=g)
            x = data[ix + torch.arange(L + 1, device=dev)].long()
            for grp in opt.param_groups:
                grp["lr"] = fl.lr_at(step - 1, cfg["steps"], cfg["lr"])
            loss = step_fn(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            if step % a.log_every == 0 or step == cfg["steps"]:
                e, bpp = torch_bpb(model, rows[:64], dev)
                dt = time.perf_counter() - t0
                row = {"step": step, "train_bpb": torch.stack(losses).mean().item() / math.log(2), "eval64_bpb": e,
                       "bytes_per_patch": bpp, "s": dt}  # fmt: skip
                log.append(row)
                print(json.dumps(row), flush=True)
                losses = []
        if dev == "cuda":
            torch.cuda.synchronize()
    b, bpp = torch_bpb(model, rows, dev)
    by_pos = bpb_by_position(model, dev)
    mpb = macs(model.cpu(), bpp)
    gpu = torch.cuda.get_device_name() if dev == "cuda" else "cpu"
    cfg["pretrain"] = {**stage_record(mt, pw, n_bytes, 6 * mpb * n_bytes), "steps": cfg["steps"],
                       "compiled": not a.no_compile, "device": gpu}  # fmt: skip
    res = {"bpb_torch": b, "bytes_per_patch": bpp, "params": n_params, "macs_per_byte": mpb, "bpb_by_pos": by_pos}
    cfg["eval"] = res
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": cfg["steps"], "log": log}, path)
    print(json.dumps({"ckpt": str(path), **res, **cfg["pretrain"]}), flush=True)
    return cfg


# --- engine: export, bpb, CLI bench -------------------------------------------------------------------------------


def cmd_export(a) -> dict:
    """W8A8 .npz + .lbm next to the checkpoint, WikiText-103 test bpb through the engine (the same 512 rows)."""
    fl.cmd_export(argparse.Namespace(ckpt=a.ckpt, fmt="w8a8"))
    return json.loads(Path(a.ckpt).with_suffix(".w8a8.export.json").read_text())


def cmd_bench(a) -> dict:
    lbm = str(Path(a.ckpt).with_suffix(".w8a8.lbm"))
    fl.cmd_bench(argparse.Namespace(bundles=[lbm], procs=a.procs, gen=2048, rounds=5))
    return json.loads(Path(lbm).with_suffix(".bench.json").read_text())


# --- Reasoning Gym fine-tuning ------------------------------------------------------------------------------------


def rg_tensors(exs, reads: int = 1, pause: int = 0) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Every example as one fixed-length row: bytes (N, T+1) right-padded with 0, a (N, T) mask that is 1 on the
    answer + END targets, and the unpadded byte count. Fixed shapes let a batch be one index op and torch.compile
    trace once."""
    END = "\n"  # both task modules end answers with a newline

    seqs = [(e.read(reads, pause).encode(), (e.answer + END).encode()) for e in exs]
    T = max(len(p) + len(c) for p, c in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.uint8)
    m = torch.zeros(len(seqs), T - 1, dtype=torch.bool)
    for i, (p, c) in enumerate(seqs):
        x[i, : len(p) + len(c)] = torch.frombuffer(bytearray(p + c), dtype=torch.uint8)
        m[i, len(p) - 1 : len(p) + len(c) - 1] = True
    return x, m, sum(len(p) + len(c) for p, c in seqs)


def ft_loss(model, x: torch.Tensor, m: torch.Tensor, n_text: int) -> torch.Tensor:
    """Answer CE (mean over the masked answer bytes of the task rows) + plain next-byte CE of the last n_text rows
    (WikiText), each averaged on its own so the long text rows do not drown the few answer bytes."""
    logits = model(x[:, :-1])[0]
    ce = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")  # (B, T)
    n = len(x) - n_text
    mf = m.float()
    loss = (ce[:n] * mf).sum() / mf.sum()
    if n_text:
        loss = loss + ce[n:].mean()
    return loss


def cmd_finetune(a) -> dict:
    examples = taskmod(a.tasks).examples
    seed = getattr(a, "seed", 0) or 0

    dev = device()
    if a.scratch:
        cfg = {**ARCHS[a.arch], **TRAIN, "corpus": CORPUS, "steps": 0, "seed": seed}
        torch.manual_seed(seed)
        model = build(cfg)
    else:
        model, ck = load(a.src)
        cfg = ck["cfg"]
    model = model.to(dev).train()
    src = "scratch" if a.scratch else str(a.src)
    ft = {**FT, "steps": a.steps or FT["steps"], "text_frac": a.text_frac, "from": src, "tasks": a.tasks,
          "batch": getattr(a, "batch", None) or FT["batch"],
          "reads": a.reads}  # fmt: skip
    ft["seed"] = seed
    n_per = getattr(a, "n_per_task", None) or (2000 if a.tasks.startswith("algo") else ft["n_per_task"])
    ft["n_per_task"] = n_per
    train = list(examples("train", n_per, tasks=a.tasks))
    if getattr(a, "limit", 0):  # ceiling check: can it fit `limit` problems per task?
        per: dict = {}
        train = [e for e in train if len(per.setdefault(e.task, [])) < a.limit and not per[e.task].append(e)]
        ft["limit"] = a.limit
        ft["train_prompts"] = [e.prompt for e in train]
    if getattr(a, "shuffle_answers", False):  # negative control: answers permuted within each task
        rng = np.random.default_rng(seed)
        by: dict = {}
        for i, e in enumerate(train):
            by.setdefault(e.task, []).append(i)
        new = list(train)
        for idx in by.values():
            for i, j in zip(idx, rng.permutation(idx), strict=True):
                new[i] = dataclasses.replace(train[i], answer=train[j].answer)
        train = new
        ft["shuffle_answers"] = True
    ft["pause"] = getattr(a, "pause", 0) or 0
    # --curriculum logic1,logic2: harder task sets after a.tasks (one level per batch).
    #   mix     every level from the start, uniformly
    #   gate    the next level unlocks when the running answer loss on the newest falls below --gate (at the latest
    #           after an equal share of the steps); then half the batches come from the newest level
    #   smooth  a progress p in [0, levels - 1] moves up while the running loss on the frontier is below --gate; the
    #           frontier mixes level floor(p) and the next one by the fraction of p, and 30% of batches replay the
    #           levels below floor(p). p moves at most (levels - 1) / (0.4 steps) per step and is pushed up to reach the
    #           top by 75% of the steps at the latest, so a stuck loss cannot stall the schedule
    levels = [a.tasks, *[t for t in (getattr(a, "curriculum", "") or "").split(",") if t]]
    sets = [train] + [list(examples("train", n_per, tasks=t)) for t in levels[1:]]
    data = []
    for exs in sets:
        Xl, Ml, real = rg_tensors(exs, a.reads, ft["pause"])
        lens = torch.tensor([len(e.read(a.reads, ft["pause"]).encode()) + len(e.answer.encode()) + 1 for e in exs])
        data.append((Xl.to(dev), Ml.to(dev), real, lens.to(dev)))
    X, M, n_real, _ = data[0]
    mode = getattr(a, "cur_mode", "gate") if len(levels) > 1 else "none"
    ft.update(levels=levels, cur_mode=mode, gate=getattr(a, "gate", 0.2), unlocked_at=[0])
    unlocked, ema, rng_lv = 1 if mode == "gate" else len(levels), None, random.Random(seed)
    top, prog = len(levels) - 1, 0.0
    if mode == "smooth":
        ft["progress"] = []

    def smooth_level() -> int:
        k = int(prog)
        f = prog - k
        if k > 0 and rng_lv.random() < 0.3:
            return rng_lv.randrange(k)  # replay an easier level
        return k + 1 if k < top and rng_lv.random() < f else k

    # --text-frac: that share of every batch is WikiText-103 rows of the same length, against forgetting
    n_text = round(ft["text_frac"] * ft["batch"])
    text = CorpusBytes("train", source=CORPUS).data.to(dev) if n_text else None
    g = torch.Generator(device=dev).manual_seed(1 + seed)
    step_fn = lambda x, m: ft_loss(model, x, m, n_text)
    if not a.no_compile:
        step_fn = torch.compile(step_fn, dynamic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=ft["lr"], betas=(0.9, 0.95), weight_decay=ft["wd"],
                            fused=dev == "cuda")  # fmt: skip
    n_bytes, log, losses = 0, [], []
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with Meter() as mt, GpuPower() as pw:
        t0 = time.perf_counter()
        for step in range(1, ft["steps"] + 1):
            newest = unlocked - 1
            if mode == "smooth":
                lv = smooth_level()
            else:
                lv = (
                    newest if mode != "mix" and (unlocked == 1 or rng_lv.random() < 0.5) else rng_lv.randrange(unlocked)
                )
            X, M, n_real, lens = data[lv]
            idx = torch.randint(0, len(X), (ft["batch"] - n_text,), device=dev, generator=g)
            # pad only to the batch's longest row, rounded up to a power of two (a few shapes for torch.compile)
            T = min(X.shape[1], max(128, 1 << (int(lens[idx].max()) - 1).bit_length()))
            # at most batch x 1 KB of bytes per step: 64 rows of 4 KB (hard circuit_logic) spilled past 24 GB
            idx = idx[: max(4, min(len(idx), ft["batch"] * 1024 // T))]
            x, m = X[idx, :T].long(), M[idx, : T - 1]
            if n_text:
                ix = torch.randint(0, len(text) - T, (n_text, 1), device=dev, generator=g)
                x = torch.cat([x, text[ix + torch.arange(T, device=dev)].long()])
            n_bytes += len(idx) * n_real / len(X) + n_text * T
            for grp in opt.param_groups:
                grp["lr"] = fl.lr_at(step - 1, ft["steps"], ft["lr"])
            loss = step_fn(x, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            if mode == "smooth":
                if lv >= int(prog):  # frontier batches only
                    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
                if ema is not None and ema < ft["gate"] and step > 100:
                    prog = min(top, prog + top / (0.4 * ft["steps"]))
                prog = max(prog, min(top, top * (step / ft["steps"] - 0.15) / 0.6))
                if step % 100 == 0:
                    ft["progress"].append((step, round(prog, 3), None if ema is None else round(ema, 4)))
            if mode == "gate" and unlocked < len(levels):
                if lv == newest:
                    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
                share = ft["steps"] * unlocked / len(levels)  # latest unlock point for the next level
                if (ema is not None and ema < ft["gate"] and step > 200) or step >= share:
                    unlocked += 1
                    ft["unlocked_at"].append(step)
                    ema = None
                    print(json.dumps({"step": step, "unlock": levels[unlocked - 1]}), flush=True)
            if step % a.log_every == 0 or step == ft["steps"]:
                row = {"step": step, "loss": torch.stack(losses).mean().item(), "s": time.perf_counter() - t0,
                       "level": lv, "unlocked": unlocked, "progress": prog}  # fmt: skip
                log.append(row)
                print(json.dumps(row), flush=True)
                losses = []
        if dev == "cuda":
            torch.cuda.synchronize()
    bpp = cfg.get("eval", {}).get("bytes_per_patch", 5.9 if cfg["arch"] == "hnet" else 1.0)
    mpb = macs(model.cpu(), bpp)
    n_bytes = round(n_bytes)  # unpadded bytes (padding is compute, not data; the FLOPs below count real bytes)
    cfg = {**cfg, "finetune": {**ft, **stage_record(mt, pw, n_bytes, 6 * mpb * n_bytes), "unique_train": len(train),
                               "pad_len": X.shape[1], "compiled": not a.no_compile}}  # fmt: skip
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": cfg.get("steps", 0), "log": log}, a.dst)
    print(json.dumps({"ckpt": a.dst, **cfg["finetune"]}), flush=True)
    return cfg


def cmd_grpo(a) -> dict:
    """GRPO from a pretrained or SFT checkpoint, on the task set's train pool or (--fresh, algo tasks) newly generated
    problems every step. Each step: P prompts x G samples at temperature 1 (stop at END or max_new bytes), rewarded by
    the task module (`reward`: verifier, or partial credit unless --no-shaping), centered group advantages (std
    scaling with --std-norm), then --epochs update passes over the rollouts with per-byte PPO ratio clipping (one
    pass = plain on-policy GRPO), no KL / reference model. Rollouts are sampled on the GPU by re-running the prefix
    (--rollouts torch) or on the Rust engine in CPU worker processes (--rollouts engine, with fp32 / W8A8 importance
    weights); --oversample K keeps only groups with mixed rewards out of K x P drawn (dynamic sampling)."""
    from lilbits.training.preference import group_advantages, sample_recompute, seq_logprob

    def token_logprob(fn, x):  # (B, T) bytes -> (B, T - 1) log p of each next byte
        return fn(x[:, :-1]).float().log_softmax(-1).gather(-1, x[:, 1:, None]).squeeze(-1)

    dev = device()
    model, ck = load(a.src)
    cfg = ck["cfg"]
    model = model.to(dev).train()
    prev = {**cfg.get("finetune", {}), **cfg.get("grpo", {})}
    gp = {**GRPO, "steps": a.steps or GRPO["steps"], "shaping": not a.no_shaping, "from": str(a.src),
          "tasks": a.tasks or prev.get("tasks", "easy"), "reads": a.reads or prev.get("reads", 1)}  # fmt: skip
    if a.std_norm:
        gp["std_norm"] = True
    for k in ("lr", "group", "prompts", "max_new"):
        if getattr(a, k, None):
            gp[k] = getattr(a, k)
    gp["pause"] = prev.get("pause", 0)
    gp["norm"] = getattr(a, "norm", "seq") or "seq"
    gp["oversample"] = getattr(a, "oversample", 1) or 1
    kept_frac_sum = 0.0
    gp["epochs"], gp["clip"] = getattr(a, "epochs", 1) or 1, getattr(a, "clip", 0.2) or 0.2
    # --kl beta: per-byte KL(policy || frozen start checkpoint), k3 estimator on the sampled bytes, against collapse
    gp["kl"] = getattr(a, "kl", 0.0) or 0.0
    ref = None
    if gp["kl"]:
        ref = load(a.src)[0].to(dev).eval()
        for q in ref.parameters():
            q.requires_grad_(False)
    tm = taskmod(gp["tasks"])
    END, reward = tm.END, tm.reward
    gp["n_per_task"] = prev.get("n_per_task", FT["n_per_task"])
    # a curriculum SFT checkpoint: GRPO on every level it trained on
    train = [e for t in prev.get("levels") or [gp["tasks"]] for e in tm.examples("train", gp["n_per_task"], tasks=t)]
    gp["fresh"] = bool(getattr(a, "fresh", False))
    held_out = frozenset()
    if gp["fresh"]:
        if not gp["tasks"].startswith("algo"):
            raise SystemExit("--fresh needs an algo task set (unlimited generators)")
        from lilbits import algo_tasks

        # never train on the test splits or on the paired eval set (examples/21_deep_reasoning.py paired)
        held_out = frozenset(e.prompt for s in ("test", "hard") for e in algo_tasks.examples(s, 50, tasks=gp["tasks"]))
        held_out |= frozenset(e.prompt for e in algo_tasks.fresh(2000, 31337, gp["tasks"]))
    if getattr(a, "fixed", 0):  # sanity check: a fixed small problem set every step
        train = train[:: max(1, len(train) // a.fixed)][: a.fixed]
        gp["fixed"] = a.fixed
    if prev.get("train_prompts"):  # a --limit SFT run: keep to its problems
        keep = set(prev["train_prompts"])
        train = [e for e in train if e.prompt in keep]
    g = torch.Generator().manual_seed(2)
    gd = torch.Generator(device=dev).manual_seed(2)
    opt = torch.optim.AdamW(model.parameters(), lr=gp["lr"], betas=(0.9, 0.95), weight_decay=gp["wd"])
    logits_fn = lambda x: model(x)[0]
    log, n_samples, n_gen, sample_s, fwd_bytes, upd_bytes = [], 0, 0, 0.0, 0, 0
    # --rollouts engine: CPU workers sample on the Rust engine (W8A8 export of the current policy after every step),
    # the GPU only scores and updates; importance weights (fp32 / W8A8 sequence probability, capped at 2) correct for
    # the quantized sampler
    gp["rollouts"] = getattr(a, "rollouts", "torch") or "torch"
    sampler, export = None, None
    if gp["rollouts"] == "engine":
        from lilbits.inference import fused, fused_hnet
        from lilbits.training.engine_rollouts import EngineSampler

        export = fused.export if cfg["arch"] == "plain" else fused_hnet.export
        sampler = EngineSampler(cfg, workers=getattr(a, "workers", None) or 16)
        iw_sum = 0.0
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with Meter() as mt, GpuPower() as pw:
        t0 = time.perf_counter()
        for step in range(1, gp["steps"] + 1):
            # --oversample K (engine rollouts): draw K x prompts problems, roll them all out, keep only groups whose
            # samples got different rewards (DAPO dynamic sampling), up to `prompts` groups
            n_cand = gp["prompts"] * gp["oversample"]
            if gp.get("fresh"):  # never-seen problems every step (algo tasks: unlimited generators)
                from lilbits import algo_tasks

                batch = algo_tasks.fresh(n_cand, 10_000 + step, gp["tasks"], exclude=held_out)
            else:
                batch = [train[i] for i in torch.randint(0, len(train), (n_cand,), generator=g).tolist()]
            exs = [e for e in batch for _ in range(gp["group"])]
            ts = time.perf_counter()
            prompts = [e.read(gp["reads"], gp["pause"]).encode() for e in exs]
            if sampler is not None:
                sampler.update(export(model, "w8a8"))
                got = sampler.sample(prompts[:: gp["group"]], gp["group"], gp["max_new"], gp["temperature"], ord(END),
                                     seed=step)  # fmt: skip
                if gp["oversample"] > 1:
                    G = gp["group"]
                    txt = [(c[:-1] if c.endswith(bytes([ord(END)])) else c).decode("utf-8", errors="replace")
                           for c, _ in got]  # fmt: skip
                    rw = [reward(e, t, gp["shaping"]) for e, t in zip(exs, txt, strict=True)]
                    keep = [i for i in range(len(batch)) if max(rw[i * G : (i + 1) * G]) > min(rw[i * G : (i + 1) * G])]
                    keep = keep[: gp["prompts"]] or [0]
                    kept_frac_sum += len(keep) / gp["prompts"]
                    sel = [i * G + j for i in keep for j in range(G)]
                    exs, prompts, got = [exs[i] for i in sel], [prompts[i] for i in sel], [got[i] for i in sel]
                width = max(len(p) + len(c) for p, (c, _) in zip(prompts, got, strict=True))
                buf = torch.zeros(len(prompts), width, dtype=torch.long)
                mask = torch.zeros(len(prompts), width - 1)
                for i, (p, (c, _)) in enumerate(zip(prompts, got, strict=True)):
                    buf[i, : len(p) + len(c)] = torch.tensor(list(p + c))
                    mask[i, len(p) - 1 : len(p) + len(c) - 1] = 1
                buf, mask = buf.to(dev), mask.to(dev)
                lp_eng = torch.tensor([lp for _, lp in got], device=dev)
                outs = [c[:-1] if c.endswith(bytes([ord(END)])) else c for c, _ in got]
            else:
                model.eval()
                buf, mask, outs = sample_recompute(logits_fn, prompts, gp["max_new"], gp["temperature"], ord(END), gd,
                                                   dev)  # fmt: skip
                model.train()
            sample_s += time.perf_counter() - ts
            texts = [o.decode("utf-8", errors="replace") for o in outs]
            r = torch.tensor([reward(e, t, gp["shaping"]) for e, t in zip(exs, texts, strict=True)], device=dev)
            exact = sum(t.strip() == e.answer.strip() for e, t in zip(exs, texts, strict=True)) / len(exs)
            for grp in opt.param_groups:
                grp["lr"] = gp["lr"] * min(1.0, step / 10)  # short warmup, then constant
            T = int(mask.nonzero()[:, 1].max()) + 2  # buffer up to the last sampled byte
            p_max = max(len(e.read(gp["reads"], gp["pause"]).encode()) for e in exs)
            if sampler is None:  # GPU sampling re-runs the padded prefix per byte; the engine's CPU work is not counted
                fwd_bytes += len(exs) * sum(p_max + k for k in range(int(mask.sum(1).max())))
            upd_bytes += len(exs) * (T - 1)
            # the same loss as grpo_loss (advantages over the whole batch), backpropagated in micro-batches so long
            # re-read prompts fit in GPU memory: one 256 x 2 KB H-Net backward took >24 GB and spilled to host RAM
            adv = group_advantages(r, gp["group"], std_norm=gp["std_norm"])
            lengths = mask.sum(1).clamp_min(1)
            # micro-batches of at most `micro` rows and 64 KB of bytes: 64 rows x 4 KB (hard circuit_logic) spilled
            micro = max(1, min(gp["micro"], 65536 // T))
            if getattr(a, "diag", False):  # how much the step's updates move the sampled answers' log-prob
                with torch.no_grad():
                    before = seq_logprob(logits_fn, buf[:micro, :T], mask[:micro, : T - 1])
            # --epochs K: K update passes over the same rollouts, each byte's probability ratio to the first pass
            # clipped to 1 +- --clip (PPO), so reuse cannot overshoot; K = 1 is plain on-policy GRPO
            old, wts, ref_tl, kl_sum = {}, {}, {}, 0.0
            for epoch in range(gp["epochs"]):
                opt.zero_grad(set_to_none=True)
                for c in range(0, len(exs), micro):
                    sl = slice(c, c + micro)
                    mk = mask[sl, : T - 1]
                    tl = token_logprob(logits_fn, buf[sl, :T]) * mk
                    if epoch == 0:
                        old[c] = tl.detach()
                        if ref is not None:
                            with torch.no_grad():
                                ref_tl[c] = token_logprob(lambda x: ref(x)[0], buf[sl, :T]) * mk
                        w = torch.ones(tl.shape[0], device=dev)
                        if sampler is not None:  # fp32 / W8A8 sequence probability, for the quantized sampler
                            w = (tl.detach().sum(1) - lp_eng[sl]).exp().clamp(max=2.0)
                            iw_sum += float(w.sum())
                        wts[c] = w
                    ratio = (tl - old[c]).exp()
                    A = (adv[sl] * wts[c])[:, None]
                    obj = torch.minimum(ratio * A, ratio.clamp(1 - gp["clip"], 1 + gp["clip"]) * A) * mk
                    # norm "seq": each answer's sum / its length (GRPO); "token": / max_new for every answer (Dr. GRPO)
                    den = lengths[sl] if gp["norm"] == "seq" else gp["max_new"]
                    loss = -(obj.sum(1) / den).sum() / len(exs)
                    if ref is not None:
                        d = ref_tl[c] - tl
                        kl = (d.exp() - d - 1) * mk
                        loss = loss + gp["kl"] * (kl.sum(1) / den).sum() / len(exs)
                        kl_sum += float(kl.sum().detach()) / max(1.0, float(mask.sum()))
                    loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                opt.step()
            rg = r.view(-1, gp["group"])
            per_task: dict = {}
            for e, x in zip(exs, r.tolist(), strict=True):
                per_task.setdefault(e.task, []).append(x)
            info = {"reward": r.mean().item(), "zero_signal_groups": float((rg.std(1) < 1e-6).float().mean()),
                    "kept_groups": len(exs) // gp["group"], "kl_per_byte": kl_sum / gp["epochs"],
                    "reward_by_task": {t: round(sum(v) / len(v), 3) for t, v in per_task.items()},
                    "adv_abs": float(adv.abs().mean()), "grad_norm": gnorm,
                    "nll_per_byte": float(-(lp_eng.sum() if sampler is not None else 0) / mask.sum())}  # fmt: skip
            if getattr(a, "diag", False):
                sl = slice(0, micro)
                with torch.no_grad():
                    after = seq_logprob(logits_fn, buf[sl, :T], mask[sl, : T - 1])
                d = (after - before) / lengths[sl]
                pos = adv[sl] > 0
                info["dlogp_pos_adv"] = float(d[pos].mean()) if pos.any() else 0.0
                info["dlogp_neg_adv"] = float(d[adv[sl] < 0].mean()) if (adv[sl] < 0).any() else 0.0
            n_samples += len(exs)
            n_gen += int(mask.sum())
            if step % a.log_every == 0 or step == gp["steps"] or step == 1:
                row = {"step": step, **info, "exact": exact, "gen_bytes": mask.sum(1).mean().item(),
                       "s": time.perf_counter() - t0, "sample_s": sample_s}  # fmt: skip
                log.append(row)
                print(json.dumps(row), flush=True)
        if dev == "cuda":
            torch.cuda.synchronize()
    if sampler is not None:
        sampler.close()
        gp["mean_importance_weight"] = iw_sum / max(1, n_samples)
    bpp = cfg.get("eval", {}).get("bytes_per_patch", 5.9 if cfg["arch"] == "hnet" else 1.0)
    mpb = macs(model.cpu(), bpp)
    # linear FLOPs: sampling re-runs the padded prefix every byte (2 x MACs per byte run), the update is a forward +
    # backward over the padded buffer (6 x MACs per byte)
    rec = stage_record(mt, pw, n_gen, 2 * mpb * fwd_bytes + 6 * mpb * upd_bytes)
    rec.update(samples=n_samples, samples_per_s=n_samples / mt.wall_s, sample_s=sample_s, log=log)
    cfg = {**cfg, "grpo": {**gp, **rec}}
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": cfg.get("steps", 0), "log": log}, a.dst)
    print(json.dumps({"ckpt": a.dst, **{k: v for k, v in cfg["grpo"].items() if k != "log"}}), flush=True)
    return cfg


def majority_baseline(n_test: int, tasks: str = "easy") -> dict:
    """Exact-match accuracy of always answering each task's most common train answer (what a model gets for free)."""
    from collections import Counter

    examples = taskmod(tasks).examples
    n_per = 2000 if tasks.startswith("algo") else FT["n_per_task"]

    common = {}
    for e in examples("train", n_per, n_test, tasks):
        common.setdefault(e.task, Counter())[e.answer] += 1
    test = examples("test", n_test, tasks=tasks)
    return {t: sum(e.answer == c.most_common(1)[0][0] for e in test if e.task == t) / sum(e.task == t for e in test)
            for t, c in common.items()}  # fmt: skip


def cmd_rg_eval(a) -> dict:
    """Greedy decode through the Rust engine (W8A8, one thread), stop at END or after 64 bytes, on the test split
    (unseen problems, training settings) and the hard split (bigger settings, out of distribution). Accuracy is exact
    match; `verifier` is each task's own Reasoning Gym score (spell_backward gives partial credit)."""
    arrays = dict(np.load(Path(a.ckpt).with_suffix(".w8a8.npz")))
    ck = torch.load(a.ckpt, weights_only=False)
    lm = fl.runtime(arrays, ck["cfg"])
    post = {**ck["cfg"].get("finetune", {}), **ck["cfg"].get("grpo", {})}
    tasks = post.get("tasks", "easy")
    tm = taskmod(tasks)
    END, examples, score = tm.END, tm.examples, tm.score
    reads = a.reads or post.get("reads", 1)  # --reads: re-read at inference only
    end = ord(END)
    res = {"ckpt": a.ckpt, "tasks": tasks, "reads": reads, "majority": majority_baseline(a.n_test, tasks)}
    for split in ("test", "hard"):
        test = examples(split, a.n_test, tasks=tasks)
        per, exact, samples, lat, by_size, outputs = {}, {}, [], [], {}, []
        prompt_bytes = gen_bytes = 0
        with Meter() as mt:
            for e in test:
                t = time.perf_counter()
                lm.reset()
                p = list(e.read(reads, post.get("pause", 0)).encode())
                logits = lm.prefill(p)
                out = []
                while len(out) < 128:
                    b = int(logits.argmax())
                    if b == end:
                        break
                    out.append(b)
                    logits = lm.prefill([b])
                lat.append(time.perf_counter() - t)
                prompt_bytes += len(p)
                gen_bytes += len(out) + 1
                text = bytes(out).decode("utf-8", errors="replace")
                s = score(e, text)
                per.setdefault(e.task, []).append(s)
                # algo tasks: the solver's checker (any shortest grid path is right); Reasoning Gym: string match
                ok = s if tasks.startswith("algo") else float(text.strip() == e.answer.strip())
                exact.setdefault(e.task, []).append(ok)
                outputs.append(text)
                if hasattr(e, "size"):
                    by_size.setdefault(f"{e.task}/{e.size}", []).append(ok)
                if len(samples) < 12 and len(per[e.task]) <= 3:
                    samples.append({"task": e.task, "prompt": e.prompt[-80:], "answer": e.answer, "got": text,
                                    "score": s})  # fmt: skip
        acc = {t: sum(v) / len(v) for t, v in exact.items()}
        verifier = {t: sum(v) / len(v) for t, v in per.items()}
        sfx = "" if split == "test" else "_hard"
        res.update({
            f"acc{sfx}": acc, f"acc_mean{sfx}": sum(acc.values()) / len(acc), f"verifier{sfx}": verifier,
            f"verifier_mean{sfx}": sum(verifier.values()) / len(verifier), f"n{sfx}": len(test),
            f"ms_per_question{sfx}": 1e3 * sum(lat) / len(lat), f"cpu_ms_per_question{sfx}": 1e3 * mt.cpu_s / len(test),
            f"prompt_bytes_per_q{sfx}": prompt_bytes / len(test), f"gen_bytes_per_q{sfx}": gen_bytes / len(test),
            f"samples{sfx}": samples, f"outputs{sfx}": outputs,
            f"by_size{sfx}": {k: sum(v) / len(v) for k, v in by_size.items()},
        })  # fmt: skip
    out = Path(a.ckpt).with_suffix(f".reads{a.reads}.rg.json" if a.reads else ".rg.json")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith(("samples", "outputs", "by_size"))}), flush=True)
    return res


# --- the whole pipeline -------------------------------------------------------------------------------------------


def cmd_run(a) -> None:
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    for arch in a.archs:
        tag = f"{arch}_bpp{a.bytes_per_param:g}" + (f"_seq{a.seq}" if a.seq else "") + ("_mix" if a.seq_mix else "")
        rt = "" if (a.tasks, a.reads) == ("easy", 1) else f"_{a.tasks}_r{a.reads}"  # post-training variant
        pt, ft, sc = out / f"{tag}.pt", out / f"{tag}{rt}_rg.pt", out / f"{arch}_scratch{rt}_rg.pt"
        ftk = {"text_frac": a.text_frac, "no_compile": a.no_compile, "tasks": a.tasks, "reads": a.reads}
        ns = lambda **k: argparse.Namespace(**{"log_every": a.log_every, "procs": a.procs, "n_test": a.n_test, **k})
        if not pt.exists() or a.force:
            cmd_pretrain(ns(ckpt=str(pt), arch=arch, bytes_per_param=a.bytes_per_param, no_compile=a.no_compile,
                            seq=a.seq, batch=a.batch, lr=None, seq_mix=a.seq_mix))  # fmt: skip
        if not pt.with_suffix(".w8a8.bench.json").exists() or a.force:
            cmd_export(ns(ckpt=str(pt)))
            cmd_bench(ns(ckpt=str(pt)))
        if a.no_rg:
            continue
        if not ft.exists() or a.force:
            cmd_finetune(ns(src=str(pt), dst=str(ft), scratch=False, arch=arch, steps=a.ft_steps, **ftk))
            cmd_export(ns(ckpt=str(ft)))
            cmd_rg_eval(ns(ckpt=str(ft), reads=0))
        if not a.no_grpo:
            # GRPO after SFT (GRPO defaults), and GRPO straight from the pretrained model (more steps, higher lr)
            for src, dst, kw in ((ft, out / f"{tag}{rt}_sft_grpo_rg.pt", {}),
                                 (pt, out / f"{tag}{rt}_grpo_rg.pt", {"steps": 1000, "lr": 1e-3})):  # fmt: skip
                if not dst.exists() or a.force:
                    gk = {
                        "steps": 0,
                        "lr": None,
                        "group": None,
                        "prompts": None,
                        "no_shaping": False,
                        "std_norm": False,
                        "tasks": a.tasks,
                        "reads": a.reads,
                    }
                    cmd_grpo(ns(src=str(src), dst=str(dst), **{**gk, **kw}))
                    cmd_export(ns(ckpt=str(dst)))
                    cmd_rg_eval(ns(ckpt=str(dst), reads=0))
        if a.scratch and (not sc.exists() or a.force):
            cmd_finetune(ns(src=None, dst=str(sc), scratch=True, arch=arch, steps=a.ft_steps, **ftk))
            cmd_export(ns(ckpt=str(sc)))
            cmd_rg_eval(ns(ckpt=str(sc), reads=0))
    cmd_table(argparse.Namespace(dir=a.out))


def _j(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def cmd_table(a) -> None:
    d = Path(a.dir)
    print("### Pretraining (WikiText-103, GPU) and CPU inference (W8A8 engine, one thread)\n")
    print("| model | params | bytes / param | train MB | train wall s | train MB/s | linear PFLOP | GPU kJ | "
          "peak GPU MiB (alloc / reserved) | test bpb (engine) | bytes / patch | MACs / byte | bundle MB | "
          "decode ms / B | decode CPU ms / B | prefill B/s | RSS MiB |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for pt in sorted(d.glob("*_bpp*.pt")):
        if pt.stem.endswith("_rg"):
            continue
        ck = torch.load(pt, weights_only=False)
        c, p, e = ck["cfg"], ck["cfg"]["pretrain"], ck["cfg"]["eval"]
        ex, bn = _j(pt.with_suffix(".w8a8.export.json")), _j(pt.with_suffix(".w8a8.bench.json"))
        f = lambda dct, k, spec: format(dct[k], spec) if k in dct else ""
        print(
            f"| {fl.describe(c)} | {e['params'] / 1e6:.2f}M | {c['bytes_per_param']:g} | {p['bytes'] / 1e6:.0f} | "
            f"{p['wall_s']:.0f} | {p['bytes_per_s'] / 1e6:.2f} | {p['linear_flops'] / 1e15:.2f} | "
            f"{p['gpu_energy_kj']:.1f} | {p['gpu_peak_alloc_mib']:.0f} / {p['gpu_peak_reserved_mib']:.0f} | "
            f"{f(ex, 'engine_bpb64', '.4f')} | {e['bytes_per_patch']:.2f} | {e['macs_per_byte'] / 1e6:.2f}M | "
            f"{ex.get('bundle_bytes', 0) / 1e6:.2f} | {f(bn, 'decode_ms_per_byte', '.4f')} | "
            f"{f(bn, 'decode_cpu_ms_per_byte', '.4f')} | {f(bn, 'prefill_bytes_per_s', ',.0f')} | "
            f"{f(bn, 'rss_mib', '.1f')} |"
        )
    print(
        "\n### Reasoning Gym post-training (GPU) and eval (W8A8 engine, one thread, 200 held-out problems per task)\n"
    )
    tasks = None
    for pt in sorted(d.glob("*_rg.pt")):
        r = _j(pt.with_suffix(".rg.json"))
        if not r:
            continue
        if tasks is None:
            tasks = list(r["acc"])
            print("(each accuracy: test split / hard split, the hard split one size past training)\n")
            print("| model | init | post-training | reads | steps | wall s | GPU kJ | peak GPU MiB | "
                  f"{' | '.join(tasks)} | "
                  "mean exact | WikiText bpb after | ms / question | CPU ms / question |")  # fmt: skip
            print("|---|---|---|---|---|---|---|---|" + "---|" * len(tasks) + "---|---|---|---|")
            mj = r["majority"]
            print("| always the most common answer | | | | | | | | "
                  f"{' | '.join(f'{100 * mj[t]:.1f}%' for t in tasks)} | "
                  f"{100 * sum(mj.values()) / len(mj):.1f}% | | | |")  # fmt: skip
        c = torch.load(pt, weights_only=False)["cfg"]
        stages = [(n, c[k]) for n, k in (("SFT", "finetune"), ("GRPO", "grpo")) if k in c]
        sft = c.get("finetune", {})
        init = "scratch" if sft.get("from") == "scratch" else f"pretrained, {c.get('bytes_per_param', 0):g} B/param"
        post = " → ".join(n for n, _ in stages)
        if sft.get("text_frac"):
            post += f" ({100 * sft['text_frac']:.0f}% WikiText rows)"
        ex = _j(pt.with_suffix(".w8a8.export.json"))
        hard = r.get("acc_hard", {})
        th = lambda t, d=r["acc"], h=hard: f"{100 * d[t]:.1f}%" + (f" / {100 * h[t]:.1f}%" if t in h else "")
        accs = " | ".join(th(t) for t in tasks)
        mean = f"**{100 * r['acc_mean']:.1f}%**" + (f" / {100 * r['acc_mean_hard']:.1f}%" if hard else "")
        steps = " + ".join(str(st["steps"]) for _, st in stages)
        wall = sum(st["wall_s"] for _, st in stages)
        kj = sum(st["gpu_energy_kj"] for _, st in stages)
        mem = max(st.get("gpu_peak_alloc_mib", 0) for _, st in stages)
        print(f"| {fl.describe(c)} | {init} | {post} | {r.get('reads', 1)} | {steps} | {wall:.0f} | {kj:.1f} | "
              f"{mem:.0f} | {accs} | "
              f"{mean} | {ex.get('engine_bpb64', float('nan')):.3f} | "
              f"{r['ms_per_question']:.2f} | {r['cpu_ms_per_question']:.2f} |")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--log-every", type=int, default=200)
    common.add_argument("--procs", type=int, default=3, help="CLI bench: fresh processes (median)")
    common.add_argument("--n-test", type=int, default=200, help="Reasoning Gym test problems per task")
    r = sub.add_parser("run", parents=[common], help="pretrain, export, bench, fine-tune and eval every arch")
    r.add_argument("out")
    r.add_argument("--archs", nargs="+", default=["plain", "hnet"], choices=list(ARCHS))
    r.add_argument(
        "--tasks",
        default="easy",
        choices=["easy", "plan", "target", "logic", "algo", "algo_trace"],
        help="Reasoning Gym task set",
    )
    r.add_argument("--reads", type=int, default=1, help="post-training and eval read the question N times")
    r.add_argument("--seq", type=int, help="pretraining window (default 256); the checkpoint name gets _seqN")
    r.add_argument("--batch", type=int, help="pretraining batch (default 32)")
    r.add_argument("--seq-mix", help="pretraining window lengths drawn per step (checkpoint name gets _mix)")
    r.add_argument("--bytes-per-param", type=float, default=100.0)
    r.add_argument("--ft-steps", type=int, default=0)
    r.add_argument("--scratch", action="store_true", help="also fine-tune from scratch (no pretraining)")
    r.add_argument("--no-rg", action="store_true", help="pretrain + engine only")
    r.add_argument("--no-grpo", action="store_true", help="SFT only (skip GRPO after SFT and GRPO from pretrained)")
    r.add_argument("--no-compile", action="store_true", help="eager (torch.compile: ~2.5x at batch 32, ~40 s warmup)")
    r.add_argument("--text-frac", type=float, default=FT["text_frac"], help="fine-tune: share of WikiText rows")
    r.add_argument("--force", action="store_true", help="retrain checkpoints that exist")
    r.add_argument("--threads", type=int, default=4)
    p = sub.add_parser("pretrain", parents=[common])
    p.add_argument("ckpt")
    p.add_argument("--arch", choices=list(ARCHS), default="plain")
    p.add_argument("--bytes-per-param", type=float, default=100.0)
    p.add_argument("--batch", type=int)
    p.add_argument("--seq", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seq-mix", help="comma-separated window lengths drawn per step, e.g. 128,256,512,1024")
    p.add_argument("--no-compile", action="store_true", help="eager (torch.compile: ~2.5x at batch 32, ~40 s warmup)")
    x = sub.add_parser("export", parents=[common])
    x.add_argument("ckpt")
    b = sub.add_parser("bench", parents=[common])
    b.add_argument("ckpt")
    f = sub.add_parser("finetune", parents=[common])
    f.add_argument("src", nargs="?")
    f.add_argument("dst")
    f.add_argument("--scratch", action="store_true")
    f.add_argument("--arch", choices=list(ARCHS), default="plain", help="with --scratch (hnet_wide, tf: torch only)")
    f.add_argument("--steps", type=int, default=0)
    f.add_argument(
        "--tasks",
        default="easy",
        choices=["easy", "plan", "target", "logic", "algo", "algo_trace"],
        help="lilbits.rg_tasks.TASK_SETS",
    )
    f.add_argument("--batch", type=int, help=f"default {FT['batch']}")
    f.add_argument("--seed", type=int, default=0, help="init (with --scratch) and batch order")
    f.add_argument("--pause", type=int, default=0, help="think bytes after the question (prefill cost only)")
    f.add_argument("--curriculum", default="", help="comma-separated harder task sets after --tasks (e.g. logic1)")
    f.add_argument("--cur-mode", default="smooth", choices=["smooth", "gate", "mix"],
                   help="smooth: loss-paced mix with replay; gate: unlock by loss; mix: all at once")  # fmt: skip
    f.add_argument("--gate", type=float, default=0.2, help="answer loss (nats / byte) that unlocks the next level")
    f.add_argument("--n-per-task", type=int, help="train problems per task (algo: per size; default 2000)")
    f.add_argument("--limit", type=int, default=0, help="keep only this many train problems per task (overfit check)")
    f.add_argument("--shuffle-answers", action="store_true", help="negative control: permute answers within a task")
    f.add_argument("--reads", type=int, default=1, help="read the question this many times (RS between reads)")
    f.add_argument("--text-frac", type=float, default=FT["text_frac"], help="share of WikiText rows per batch")
    f.add_argument("--no-compile", action="store_true")
    gr = sub.add_parser("grpo", parents=[common], help="GRPO with partial-credit rewards from a checkpoint")
    gr.add_argument("src")
    gr.add_argument("dst")
    gr.add_argument("--steps", type=int, default=0)
    gr.add_argument(
        "--tasks",
        choices=["easy", "plan", "target", "logic", "algo", "algo_trace"],
        help="default: the checkpoint's SFT task set",
    )
    gr.add_argument("--reads", type=int, default=0, help="default: the checkpoint's SFT reads")
    gr.add_argument("--lr", type=float)
    gr.add_argument("--group", type=int)
    gr.add_argument("--prompts", type=int)
    gr.add_argument("--no-shaping", action="store_true", help="reward = the plain verifier score")
    gr.add_argument("--rollouts", default="torch", choices=["torch", "engine"],
                    help="engine: sample on the Rust engine in CPU worker processes, train on the GPU")  # fmt: skip
    gr.add_argument("--workers", type=int, default=16, help="engine rollout processes (one core each)")
    gr.add_argument("--kl", type=float, default=0.0, help="KL penalty to the starting checkpoint (k3, per byte)")
    gr.add_argument("--epochs", type=int, default=1, help="update passes per rollout batch (PPO-clipped)")
    gr.add_argument("--clip", type=float, default=0.2, help="PPO ratio clip")
    gr.add_argument("--norm", default="seq", choices=["seq", "token"], help="loss scaling (see cmd_grpo)")
    gr.add_argument(
        "--oversample",
        type=int,
        default=1,
        help="engine rollouts: draw this many x --prompts problems, keep only mixed-reward groups",
    )
    gr.add_argument("--fresh", action="store_true", help="algo tasks: newly generated problems every step")
    gr.add_argument("--fixed", type=int, default=0, help="sanity check: train on only this many fixed problems")
    gr.add_argument("--diag", action="store_true", help="log how much each update moves the sampled log-probs")
    gr.add_argument("--max-new", type=int, help=f"sampled bytes per answer (default {GRPO['max_new']})")
    gr.add_argument(
        "--std-norm", action="store_true", help="divide advantages by the group std (GRPO; default: Dr. GRPO)"
    )
    e = sub.add_parser("rg-eval", parents=[common])
    e.add_argument("ckpt")
    e.add_argument("--reads", type=int, default=0, help="override the trained reads (inference-only re-reading)")
    t = sub.add_parser("table")
    t.add_argument("dir")
    a = ap.parse_args()
    cmds = {"run": cmd_run, "pretrain": cmd_pretrain, "export": cmd_export, "bench": cmd_bench,
            "finetune": cmd_finetune, "grpo": cmd_grpo, "rg-eval": cmd_rg_eval, "table": cmd_table}  # fmt: skip
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()
