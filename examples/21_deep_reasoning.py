"""The deep round of example 20: which technique buys a sub-1 MB byte model the most reasoning per CPU microsecond?

Example 20's baseline round (results/wikitext_rg) showed the problem with a broad benchmark: mean exact match over
Reasoning Gym tasks mixed learned tasks with most-common-answer guessing, every point was one seed, and nothing
generalized one size up. This round goes deep instead of wide:

    tasks      lilbits.algo_tasks: rev (string length), add (digits), star (path-star arm length), grid (side), in a
               minimal byte format with exact solvers; train on sizes 1..N, test on unseen problems at those sizes and
               on N+1..2N; accuracy is reported per size (a curve), not as one mean
    ceilings   before comparing techniques, on the H-Net from scratch:
                 overfit     10 problems per task: can the optimizer fit them at all?
                 wide        the same H-Net at 2x width (~4x params): is it capacity?
                 transformer a param-matched causal transformer (torch only): is it the architecture?
                 trace       positive control, answers in the easy direction (add least-significant first, star
                             goal-first): must help if the setup is sound
                 shuffled    negative control, answers permuted within each task: must score about chance
    techniques at matched inference cost (engine W8A8, one pinned core, microseconds and state KB per question):
                 reads 2     the question read twice (prefill cost only)
                 GRPO        partial credit from the solvers, after SFT; pass@8 of the SFT model is measured first,
                             since GRPO mostly sharpens answers the model already samples
    statistics 3 seeds per point, mean +- seed std, and a 95% bootstrap interval over problems x seeds
    checks     the engine's greedy answers must match torch's on every problem (W8A8 vs fp32: agreement %), and
               every label is recomputed by the solver from the prompt alone

    uv run --extra rg python examples/21_deep_reasoning.py run runs/21                 # everything (~2-3 h on a 4090)
    uv run --extra rg python examples/21_deep_reasoning.py run runs/21 --only base reads2 --seeds 0
    uv run python examples/21_deep_reasoning.py table runs/21

Each training run is example 20's `finetune` (H-Net from scratch, batch 64 x 3,000 steps, ~4 min on the 4090).
Results: results/deep_reasoning/README.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ex20", HERE / "20_wikitext_reasoning_gym.py")
ex20 = importlib.util.module_from_spec(_spec)
sys.modules["ex20"] = ex20
_spec.loader.exec_module(ex20)

from lilbits import algo_tasks  # noqa: E402
from lilbits.training.preference import sample_recompute  # noqa: E402

STEPS, BATCH, N_TEST = 3000, 64, 50  # SFT steps / batch; test problems per size
# variant -> (finetune options, eval reads, on the engine)
VARIANTS = {
    "base": ({"arch": "hnet", "tasks": "algo", "reads": 1}, True),
    "reads2": ({"arch": "hnet", "tasks": "algo", "reads": 2}, True),
    "wide": ({"arch": "hnet_wide", "tasks": "algo", "reads": 1}, True),
    "transformer": ({"arch": "tf", "tasks": "algo", "reads": 1}, False),
    "trace": ({"arch": "hnet", "tasks": "algo_trace", "reads": 1}, True),
    "shuffled": ({"arch": "hnet", "tasks": "algo", "reads": 1, "shuffle_answers": True}, True),
    "overfit10": ({"arch": "hnet", "tasks": "algo", "reads": 1, "limit": 10}, True),
    "pause8": ({"arch": "hnet", "tasks": "algo", "reads": 1, "pause": 8}, True),
    "loop2": ({"arch": "hnet_loop2", "tasks": "algo", "reads": 1}, False),
    # 4x the SFT steps: does the positive control fire with more training?
    # Reasoning Gym logic set (lilbits.rg_tasks "logic": knights_knaves, circuit_logic, mini_sudoku, course_schedule)
    # evaluated on level 0 (trained), level 1 and level 2 (logic1 / logic2: harder settings)
    "logic_base": ({"arch": "hnet", "tasks": "logic", "reads": 1}, True),
    # easy (level 0) only vs all three trained levels mixed uniformly vs the smooth curriculum (easy -> medium ->
    # hard by loss, replaying easier levels); level 3 is never trained on
    "logic_mix": (
        {"arch": "hnet", "tasks": "logic", "reads": 1, "curriculum": "logic1,logic2", "cur_mode": "mix"},
        True,
    ),
    "logic_cur": (
        {"arch": "hnet", "tasks": "logic", "reads": 1, "curriculum": "logic1,logic2", "cur_mode": "smooth"},
        True,
    ),
    "logic_shuffled": ({"arch": "hnet", "tasks": "logic", "reads": 1, "shuffle_answers": True}, True),
    "logic_tf": ({"arch": "tf", "tasks": "logic", "reads": 1}, False),
    "logic_reads2": ({"arch": "hnet", "tasks": "logic", "reads": 2}, True),
    "logic_pause8": ({"arch": "hnet", "tasks": "logic", "reads": 1, "pause": 8}, True),
    "logic_loop2": ({"arch": "hnet_loop2", "tasks": "logic", "reads": 1}, False),
    "base_long": ({"arch": "hnet", "tasks": "algo", "reads": 1, "steps": 4 * STEPS}, True),
    "trace_long": ({"arch": "hnet", "tasks": "algo_trace", "reads": 1, "steps": 4 * STEPS}, True),
    "transformer_long": ({"arch": "tf", "tasks": "algo", "reads": 1, "steps": 4 * STEPS}, False),
}


# --- torch-side evaluation (any model, batched on the GPU) ---------------------------------------------------------


@torch.no_grad()
def torch_answers(
    model, exs, reads: int, temperature: float = 0.0, k: int = 1, seed: int = 0, batch: int = 512, pause: int = 0
):
    """Greedy (or sampled, k per problem) answers for every problem, decoded on the GPU by re-running the prefix."""
    dev = next(model.parameters()).device
    g = torch.Generator(device=dev).manual_seed(seed)
    fn = lambda x: model(x)[0]
    prompts = [e.read(reads, pause).encode() for e in exs for _ in range(k)]
    out, i = [], 0
    while i < len(prompts):  # chunks of at most `batch` rows and ~256 KB of prompt + answer bytes (no GPU spill)
        n = 1
        while (
            i + n < len(prompts) and n < batch and (n + 1) * (max(map(len, prompts[i : i + n + 1])) + MAX_NEW) <= 2**18
        ):
            n += 1
        _, _, texts = sample_recompute(fn, prompts[i : i + n], MAX_NEW, temperature, 10, g, dev)
        out += [t.decode("utf-8", errors="replace") for t in texts]
        i += n
    return [out[i * k : (i + 1) * k] for i in range(len(exs))] if k > 1 else out


N_RG = 100  # Reasoning Gym problems per task per split
MAX_NEW = 128  # knights_knaves answers name every person (up to ~115 bytes at level 3)


def task_api(tasks: str):
    """-> (splits {name: problems}, ok(problem, text) -> bool) for a task set: algo tasks by size (test, hard), the
    Reasoning Gym logic set by level (test = level 0, hard = level 1, l2 / l3 = levels 2 / 3)."""
    if tasks.startswith("algo"):
        trace = tasks == "algo_trace"
        splits = {s: algo_tasks.examples(s, N_TEST, tasks=tasks) for s in ("test", "hard")}
        return splits, lambda e, t: algo_tasks.check(e.prompt, t, trace)
    from lilbits import rg_tasks

    splits = {"test": rg_tasks.examples("test", N_RG, tasks=tasks),
              "hard": rg_tasks.examples("test", N_RG, tasks=tasks + "1"),
              "l2": rg_tasks.examples("test", N_RG, tasks=tasks + "2"),
              "l3": rg_tasks.examples("test", N_RG, tasks=tasks + "3")}  # fmt: skip
    return splits, lambda e, t: rg_tasks.score(e, t) >= 1.0


def engine_answers(lm, exs, reads: int, pause: int, core: int = 2) -> tuple[list[str], list[float]]:
    """Greedy answers through the Rust engine (W8A8, one thread pinned to `core`), and seconds per question."""
    import os

    old = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {core})
    out, lat = [], []
    try:
        for e in exs:
            t = time.perf_counter()
            lm.reset()
            logits = lm.prefill(list(e.read(reads, pause).encode()))
            got = []
            while len(got) < MAX_NEW:
                b = int(logits.argmax())
                if b == 10:
                    break
                got.append(b)
                logits = lm.prefill([b])
            lat.append(time.perf_counter() - t)
            out.append(bytes(got).decode("utf-8", errors="replace"))
    finally:
        os.sched_setaffinity(0, old)
    return out, lat


def cmd_eval_rg(ckpt: str, engine: bool, pass_k: int = 8) -> dict:
    """Reasoning Gym sets (long prompts): every split decoded on the engine (fast on CPU), torch greedy on a quarter
    of the test problems for engine agreement, and pass@k on that quarter. Models without an engine path (the
    transformer, hidden-state loops) are decoded by torch on every split."""
    model, ck = ex20.load(ckpt)
    model = model.to(ex20.device()).eval()
    ft = ck["cfg"]["finetune"] | ck["cfg"].get("grpo", {})
    tasks, reads, pause = ft["tasks"], ft["reads"], ft.get("pause", 0)
    splits, ok_fn = task_api(tasks)
    res = {"ckpt": ckpt, "tasks": tasks, "reads": reads, "pause": pause, "decoded_by": "engine" if engine else "torch"}
    xb = [e.read(reads, pause).encode() for e in splits["test"][:64]]
    with torch.no_grad():
        T = max(map(len, xb))
        x = torch.tensor([list(b.ljust(T, b" ")) for b in xb], device=next(model.parameters()).device)
        bpp = model(x)[1].get("bytes_per_patch", 1.0)
    mpb = ex20.macs(model, bpp)
    lm = None
    if engine:
        ex20.cmd_export(argparse.Namespace(ckpt=ckpt))
        lm = ex20.fl.runtime(dict(np.load(Path(ckpt).with_suffix(".w8a8.npz"))), ck["cfg"])
    for split, exs in splits.items():
        if lm is not None:
            got, lat = engine_answers(lm, exs, reads, pause)
        else:
            got, lat = torch_answers(model, exs, reads, pause=pause, batch=64), []
        oks = [ok_fn(e, t) for e, t in zip(exs, got, strict=True)]
        n_bytes = sum(len(e.read(reads, pause).encode()) + len(t) + 1 for e, t in zip(exs, got, strict=True))
        res[split] = {"oks": oks, "outputs": got, "curve": curve(exs, oks), "acc": sum(oks) / len(oks),
                      "mmacs_per_question": mpb * n_bytes / len(exs) / 1e6}  # fmt: skip
        if lat:
            res[split]["us_per_question"] = 1e6 * sum(lat) / len(lat)
    sub = splits["test"][::4]
    if pass_k:
        samp = torch_answers(model, sub, reads, temperature=1.0, k=pass_k, seed=1, pause=pause, batch=64)
        hit = [any(ok_fn(e, t) for t in ts) for e, ts in zip(sub, samp, strict=True)]
        res["test"] |= {f"pass@{pass_k}": sum(hit) / len(hit), f"pass@{pass_k}_n": len(sub)}
    if lm is not None:
        tg = torch_answers(model, sub, reads, pause=pause, batch=64)
        eg = res["test"]["outputs"][::4]
        res["engine"] = {
            "agree": {"test": sum(a.strip() == b.strip() for a, b in zip(tg, eg, strict=True)) / len(sub)},
            "torch_acc_subset": sum(ok_fn(e, t) for e, t in zip(sub, tg, strict=True)) / len(sub),
            "us_per_question": res["test"]["us_per_question"],
            "bundle_bytes": json.loads(Path(f"{Path(ckpt).with_suffix('.w8a8')}.export.json").read_text())[
                "bundle_bytes"],
            "state_kb": (lm.state_bytes() if hasattr(lm, "state_bytes") else lm.S.nbytes) / 1e3,
        }  # fmt: skip
    Path(ckpt).with_suffix(".deep.json").write_text(json.dumps(res))
    return res


def curve(exs, oks) -> dict:
    by = {}
    for e, ok in zip(exs, oks, strict=True):
        by.setdefault(f"{e.task}/{getattr(e, 'size', 0)}", []).append(float(ok))
    return {k: sum(v) / len(v) for k, v in by.items()}


def cmd_eval(ckpt: str, engine: bool, pass_k: int = 8) -> dict:
    """Torch greedy eval on test + hard (per-size curves), pass@k on test, and (engine models) the engine's W8A8
    answers and their agreement with torch."""
    if not torch.load(ckpt, weights_only=False)["cfg"]["finetune"]["tasks"].startswith("algo"):
        return cmd_eval_rg(ckpt, engine, pass_k)
    model, ck = ex20.load(ckpt)
    model = model.to(ex20.device()).eval()
    ft = ck["cfg"]["finetune"] | ck["cfg"].get("grpo", {})
    tasks, reads, pause = ft["tasks"], ft["reads"], ft.get("pause", 0)
    splits, ok_fn = task_api(tasks)
    res = {"ckpt": ckpt, "tasks": tasks, "reads": reads, "pause": pause}
    # cost axis for every model, engine or not: linear MACs per question = MACs / byte x (prompt + answer bytes)
    probe = splits["test"]
    xb = [e.read(reads, pause).encode() for e in probe[:256]]
    with torch.no_grad():
        T = max(map(len, xb))
        x = torch.tensor([list(b.ljust(T, b" ")) for b in xb], device=next(model.parameters()).device)
        bpp = model(x)[1].get("bytes_per_patch", 1.0)
    mpb = ex20.macs(model, bpp)
    for split, exs in splits.items():
        got = torch_answers(model, exs, reads, pause=pause)
        oks = [ok_fn(e, t) for e, t in zip(exs, got, strict=True)]
        res[split] = {"oks": oks, "outputs": got, "curve": curve(exs, oks), "acc": sum(oks) / len(oks)}
        n_bytes = sum(len(e.read(reads, pause).encode()) + len(t) + 1 for e, t in zip(exs, got, strict=True))
        res[split]["mmacs_per_question"] = mpb * n_bytes / len(exs) / 1e6
        if split == "test" and pass_k:
            if not tasks.startswith("algo"):  # a quarter of the problems: sampling long prompts is the eval's cost
                exs = exs[::4]
            samp = torch_answers(model, exs, reads, temperature=1.0, k=pass_k, seed=1, pause=pause)
            hit = [any(ok_fn(e, t) for t in ts) for e, ts in zip(exs, samp, strict=True)]
            one = [sum(ok_fn(e, t) for t in ts) / pass_k for e, ts in zip(exs, samp, strict=True)]
            res[split] |= {f"pass@{pass_k}": sum(hit) / len(hit), "pass@1_sampled": sum(one) / len(one),
                           f"pass@{pass_k}_curve": curve(exs, hit)}  # fmt: skip
    if ft.get("train_prompts"):  # overfit check: accuracy on the problems it was trained on
        keep = set(ft["train_prompts"])
        exs = [e for e in ex20.taskmod(tasks).examples("train", ft["n_per_task"], tasks=tasks) if e.prompt in keep]
        got = torch_answers(model, exs, reads, pause=pause)
        res["train_fit"] = sum(ok_fn(e, t) for e, t in zip(exs, got, strict=True)) / len(exs)
    if engine:
        ex20.cmd_export(argparse.Namespace(ckpt=ckpt))
        # one pinned P-core for the latency numbers
        cmd = [sys.executable, "-W", "ignore", str(HERE / "20_wikitext_reasoning_gym.py"), "rg-eval", ckpt,
               "--n-test", str(N_TEST if tasks.startswith("algo") else N_RG)]  # fmt: skip
        subprocess.run(["taskset", "-c", "2", *cmd], check=True, capture_output=True)
        eng = json.loads(Path(ckpt).with_suffix(".rg.json").read_text())
        # the engine eval's test split is the same problems as ours (its hard split differs for Reasoning Gym sets)
        pairs = (("test", ""), ("hard", "_hard")) if tasks.startswith("algo") else (("test", ""),)
        agree = {s: sum(a.strip() == b.strip() for a, b in zip(eng["outputs" + sfx], res[s]["outputs"], strict=True))
                 / len(res[s]["outputs"]) for s, sfx in pairs}  # fmt: skip
        res["engine"] = {"acc": eng["acc_mean"], "acc_hard": eng["acc_mean_hard"], "agree": agree,
                         "us_per_question": 1e3 * eng["ms_per_question"],
                         "cpu_us_per_question": 1e3 * eng["cpu_ms_per_question"],
                         "prompt_bytes_per_q": eng["prompt_bytes_per_q"],
                         "bundle_bytes": json.loads(Path(f"{Path(ckpt).with_suffix('.w8a8')}.export.json").read_text())[
                             "bundle_bytes"]}  # fmt: skip
        sd = np.load(Path(ckpt).with_suffix(".w8a8.npz"))
        lm = ex20.fl.runtime(dict(sd), ck["cfg"])
        res["engine"]["state_kb"] = (lm.state_bytes() if hasattr(lm, "state_bytes") else lm.S.nbytes) / 1e3
    Path(ckpt).with_suffix(".deep.json").write_text(json.dumps(res))
    return res


# --- probes -------------------------------------------------------------------------------------------------------


def star_arm(e) -> int:
    """Which of the start's two out-edges (in prompt order) begins the path to the goal: the path-star decision."""
    edges, q = e.question[len("star:") :].split("|")
    start, _ = q.split(">")
    first = [v for u, v in (x.split(">") for x in edges.split()) if u == start]
    return first.index(e.answer.split()[1])


@torch.no_grad()
def hidden_at_end(model, exs, reads: int, pause: int) -> torch.Tensor:
    """The final normed hidden state at the last prompt byte ("="), where the answer starts: (N, d)."""
    norm = model.m.norm if hasattr(model, "m") else model.norm
    dev = next(model.parameters()).device
    out, grab = [], {}
    h = norm.register_forward_hook(lambda mod, i, o: grab.__setitem__("h", o))
    try:
        for e in exs:
            x = torch.tensor([list(e.read(reads, pause).encode())], device=dev)
            model(x)
            out.append(grab["h"][0, -1].float().cpu())
    finally:
        h.remove()
    return torch.stack(out)


def cmd_probe(ckpt: str, n_train: int = 1500) -> dict:
    """Linear probe for the path-star decision (which arm leads to the goal) on the hidden state at "=", trained on
    train problems, scored on test and hard problems; next to the model's own accuracy on that decision."""
    model, ck = ex20.load(ckpt)
    model = model.to(ex20.device()).eval()
    ft = ck["cfg"]["finetune"] | ck["cfg"].get("grpo", {})
    reads, pause = ft["reads"], ft.get("pause", 0)
    get = lambda split, n: [e for e in algo_tasks.examples(split, n, tasks="algo") if e.task == "star"]
    tr = get("train", 2000)[:n_train]
    res = {"ckpt": ckpt}
    X = hidden_at_end(model, tr, reads, pause)
    y = torch.tensor([star_arm(e) for e in tr]).float()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)

    def closure():
        opt.zero_grad()
        z = ((X - mu) / sd) @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + 1e-3 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    for split in ("test", "hard"):
        exs = get(split, N_TEST)
        Xs = hidden_at_end(model, exs, reads, pause)
        ys = torch.tensor([star_arm(e) for e in exs])
        pred = ((((Xs - mu) / sd) @ w + b) > 0).long()
        got = torch_answers(model, exs, reads, pause=pause)
        model_ok = [len(t.split()) > 1 and t.split()[1] == e.answer.split()[1] for e, t in zip(exs, got, strict=True)]
        res[split] = {"probe_acc": (pred == ys).float().mean().item(), "model_decision_acc": sum(model_ok) / len(exs)}
    Path(ckpt).with_suffix(".probe.json").write_text(json.dumps(res))
    return res


# --- runs ---------------------------------------------------------------------------------------------------------


def train(out: Path, variant: str, seed: int, grpo: bool) -> Path:
    opts, _ = VARIANTS[variant]
    ck = out / f"{variant}_s{seed}.pt"
    if not ck.exists():
        base = {"src": None, "dst": str(ck), "scratch": True, "steps": STEPS, "batch": BATCH, "text_frac": 0.0,
                "log_every": 1000, "no_compile": False, "seed": seed, "n_per_task": 2000, "limit": 0,
                "shuffle_answers": False, "pause": 0, "curriculum": "", "cur_mode": "smooth", "gate": 0.2}  # fmt: skip
        if not opts["tasks"].startswith("algo"):
            # long prompts (circuit_logic up to ~2 KB): torch.compile unrolls the chunked delta rule over every 64-byte
            # chunk and took >10 min per shape, so these run eager (~0.28 s / step at batch 64)
            base["n_per_task"], base["no_compile"] = 20000, True
        a = argparse.Namespace(**(base | opts))
        if variant == "overfit10":
            a.steps = 1500
        ex20.cmd_finetune(a)
    if not grpo:
        return ck
    dst = out / f"{variant}_grpo_s{seed}.pt"
    if not dst.exists():
        g = {"steps": 300, "lr": None, "group": None, "prompts": None, "no_shaping": False, "std_norm": False,
             "max_new": MAX_NEW, "rollouts": "engine" if VARIANTS[variant][1] else "torch", "workers": 16}  # fmt: skip
        ex20.cmd_grpo(argparse.Namespace(src=str(ck), dst=str(dst), tasks=None, reads=0, log_every=50, **g))
    return dst


def cmd_run(a) -> None:
    global STEPS
    STEPS = a.steps
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for v in a.only or list(VARIANTS):
        seeds = a.seeds if v in ("base", "reads2", "trace", "wide", *a.all_seeds) else a.seeds[:1]
        plan += [(v, s, False) for s in seeds]
    if not a.only or "grpo" in a.only:
        plan += [(a.grpo_of, s, True) for s in a.seeds]
    for v, s, g in plan:
        if v == "grpo":
            continue
        t = time.perf_counter()
        ck = train(out, v, s, g)
        if not ck.with_suffix(".deep.json").exists():
            cmd_eval(str(ck), VARIANTS[v][1])
        if not ck.with_suffix(".probe.json").exists() and VARIANTS[v][0]["tasks"] == "algo" and not g:
            cmd_probe(str(ck))
        print(f"{ck.name}: {time.perf_counter() - t:.0f} s", flush=True)
    cmd_table(argparse.Namespace(dir=a.out))


# --- tables -------------------------------------------------------------------------------------------------------


def boot(oks_by_seed: list[list[bool]], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the mean accuracy, resampling seeds and problems."""
    rng = np.random.default_rng(seed)
    arr = [np.asarray(o, float) for o in oks_by_seed]
    means = []
    for _ in range(n):
        picks = rng.integers(0, len(arr), len(arr))
        means.append(np.mean([arr[i][rng.integers(0, len(arr[i]), len(arr[i]))].mean() for i in picks]))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def cmd_table(a) -> None:
    d = Path(a.dir)
    runs: dict[str, list[dict]] = {}
    for p in sorted(d.glob("*.deep.json")):
        name = p.name.rsplit("_s", 1)[0]
        runs.setdefault(name, []).append(json.loads(p.read_text()))
    extra = [s for s in ("l2", "l3") if any(s in rs[0] for rs in runs.values())]
    print("| variant | seeds | test acc (mean ± seed std) | 95% CI | hard acc | 95% CI | "
          + "".join(f"level {s[1]} acc | 95% CI | " for s in extra)
          + "pass@8 (test) | MMACs / question | engine agree | µs / question (1 core) | state KB | bundle KB | "
          "overfit (train) | star arm: probe / model, test / hard |")  # fmt: skip
    print("|---|---|---|---|---|---|" + "---|---|" * len(extra) + "---|---|---|---|---|---|---|---|")
    for name, rs in runs.items():
        row = [name, str(len(rs))]
        for split in ("test", "hard", *extra):
            if split not in rs[0]:
                row += ["", ""]
                continue
            accs = [r[split]["acc"] for r in rs]
            sd = statistics.stdev(accs) if len(accs) > 1 else 0.0
            lo, hi = boot([r[split]["oks"] for r in rs])
            row += [f"{100 * statistics.mean(accs):.1f} ± {100 * sd:.1f}%", f"{100 * lo:.1f}-{100 * hi:.1f}"]
        pk = [r["test"].get("pass@8") for r in rs if "pass@8" in r["test"]]
        row.append(f"{100 * statistics.mean(pk):.1f}%" if pk else "")
        row.append(f"{statistics.mean(r['test']['mmacs_per_question'] for r in rs):.1f}")
        eng = [r["engine"] for r in rs if "engine" in r]
        if eng:
            row += [f"{100 * statistics.mean(e['agree']['test'] for e in eng):.1f}%",
                    f"{statistics.mean(e['us_per_question'] for e in eng):.0f}",
                    f"{eng[0]['state_kb']:.0f}", f"{eng[0]['bundle_bytes'] / 1e3:.0f}"]  # fmt: skip
        else:
            row += ["", "", "", ""]
        fit = [r["train_fit"] for r in rs if "train_fit" in r]
        row.append(f"{100 * statistics.mean(fit):.0f}%" if fit else "")
        pj = [json.loads(Path(r["ckpt"]).with_suffix(".probe.json").read_text()) for r in rs
              if Path(r["ckpt"]).with_suffix(".probe.json").exists()]  # fmt: skip
        row.append(" / ".join(f"{100 * statistics.mean(p[s][k] for p in pj):.0f}%" for s in ("test", "hard")
                              for k in ("probe_acc", "model_decision_acc")) if pj else "")  # fmt: skip
        print("| " + " | ".join(row) + " |")
    algo = {n: rs for n, rs in runs.items() if rs[0]["tasks"].startswith("algo")}
    rg = {n: rs for n, rs in runs.items() if not rs[0]["tasks"].startswith("algo")}
    if rg:
        tasks = sorted({k.split("/")[0] for rs in rg.values() for k in rs[0]["test"]["curve"]})
        print("\nAccuracy by task and level (mean over seeds): level 0 / 1 / 2 / 3 (3 never trained on)\n")
        print("| variant | " + " | ".join(tasks) + " |")
        print("|---|" + "---|" * len(tasks))
        from collections import Counter

        splits, ok_fn = task_api(next(iter(rg.values()))[0]["tasks"])
        cells = []
        for t in tasks:  # always answering the split's most common answer (an upper bound on guessing)
            v = []
            for s in ("test", "hard", "l2", "l3"):
                exs = [e for e in splits.get(s, []) if e.task == t]
                if exs:
                    top = Counter(e.answer for e in exs).most_common(1)[0][0]
                    v.append(sum(ok_fn(e, top) for e in exs) / len(exs))
            cells.append(" / ".join(f"{100 * x:.0f}" for x in v))
        print("| always the most common answer | " + " | ".join(cells) + " |")
        for name, rs in rg.items():
            cells = []
            for t in tasks:
                v = [statistics.mean(r[s]["curve"].get(f"{t}/0", 0) for r in rs) for s in ("test", "hard", "l2", "l3")
                     if s in rs[0]]  # fmt: skip
                cells.append(" / ".join(f"{100 * x:.0f}" for x in v))
            print(f"| {name} | " + " | ".join(cells) + " |")
    if not algo:
        return
    sizes = {t: list(algo_tasks.TRAIN_SIZES[t]) + list(algo_tasks.HARD_SIZES[t]) for t in algo_tasks.TASK_SETS["algo"]}
    print("\nAccuracy by size (mean over seeds; sizes after the bar were never trained on):\n")
    for t, ss in sizes.items():
        n_train = len(algo_tasks.TRAIN_SIZES[t])
        print(f"| {t} | " + " | ".join(str(s) + ("|" if i == n_train - 1 else "") for i, s in enumerate(ss)) + " |")
        print("|---|" + "---|" * len(ss))
        for name, rs in algo.items():
            vals = []
            for s in ss:
                split = "test" if s in algo_tasks.TRAIN_SIZES[t] else "hard"
                v = [r[split]["curve"].get(f"{t}/{s}") for r in rs]
                v = [x for x in v if x is not None]
                vals.append(f"{100 * statistics.mean(v):.0f}" if v else "")
            print(f"| {name} | " + " | ".join(vals) + " |")
        print()


def cmd_fast(a) -> None:
    """One fast end-to-end run on the Reasoning Gym logic set: H-Net from scratch, SFT with the smooth curriculum
    (easy -> medium -> hard by loss, replaying easier levels), GRPO with engine rollouts, eval on the engine at every
    level (level 3 never trained on). Prints one summary with each stage's time."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sft, rl = out / "sft.pt", out / "grpo.pt"
    t0 = time.perf_counter()
    times = {}
    if not sft.exists():
        f = {"src": None, "dst": str(sft), "scratch": True, "arch": "hnet", "tasks": "logic",
             "curriculum": "logic1,logic2", "cur_mode": "smooth", "gate": a.gate, "steps": a.sft_steps, "batch": 64,
             "text_frac": 0.0, "log_every": 250, "no_compile": True, "seed": a.seed, "n_per_task": a.n_per_task,
             "limit": 0, "shuffle_answers": False, "pause": 0, "reads": 1}  # fmt: skip
        ex20.cmd_finetune(argparse.Namespace(**f))
    times["sft_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    if a.grpo_steps and not rl.exists():
        g = {"steps": a.grpo_steps, "lr": None, "group": None, "prompts": None, "no_shaping": False, "std_norm": False,
             "max_new": MAX_NEW, "rollouts": "engine", "workers": a.workers, "tasks": None, "reads": 0,
             "log_every": 25}  # fmt: skip
        ex20.cmd_grpo(argparse.Namespace(src=str(sft), dst=str(rl), **g))
    times["grpo_s"] = time.perf_counter() - t1
    rows = {}
    for name, ck in (("SFT", sft), ("SFT + GRPO", rl)):
        if ck.exists():
            t2 = time.perf_counter()
            rows[name] = cmd_eval_rg(str(ck), True, pass_k=0)
            times[f"eval_{name}_s"] = time.perf_counter() - t2
    splits, ok_fn = task_api("logic")
    from collections import Counter

    levels = ("test", "hard", "l2", "l3")
    tasks = sorted({e.task for e in splits["test"]})
    print(
        f"\n### Fast run ({a.sft_steps} SFT steps, {a.grpo_steps} GRPO steps, seed {a.seed}): exact match by level "
        "0 / 1 / 2 / 3 (3 never trained on), CPU engine W8A8\n"
    )
    print("| model | " + " | ".join(tasks) + " | mean | µs / question |")
    print("|---|" + "---|" * (len(tasks) + 2))
    base = []
    for t in tasks:
        v = []
        for s in levels:
            exs = [e for e in splits[s] if e.task == t]
            top = Counter(e.answer for e in exs).most_common(1)[0][0]
            v.append(sum(ok_fn(e, top) for e in exs) / len(exs))
        base.append(v)
    fmt = lambda v: " / ".join(f"{100 * x:.0f}" for x in v)
    means = [sum(b[i] for b in base) / len(base) for i in range(4)]
    print("| always the most common answer | " + " | ".join(fmt(v) for v in base) + f" | {fmt(means)} | |")
    for name, r in rows.items():
        per = [[r[s]["curve"].get(f"{t}/0", 0.0) for s in levels] for t in tasks]
        means = [r[s]["acc"] for s in levels]
        print(f"| {name} | " + " | ".join(fmt(v) for v in per) + f" | **{fmt(means)}** | "
              f"{r['engine']['us_per_question']:.0f} |")  # fmt: skip
    ckd = torch.load(sft, weights_only=False)["cfg"]["finetune"]
    print(f"\ncurriculum progress (step, level): {[(s, p) for s, p, _ in ckd.get('progress', [])][::5]}")
    print("times: " + ", ".join(f"{k} {v:.0f}" for k, v in times.items()) + f", total {time.perf_counter() - t0:.0f} s")
    (out / "summary.json").write_text(json.dumps({"times": times, "rows": {k: {s: v[s]["acc"] for s in levels}
                                                                            for k, v in rows.items()}}))  # fmt: skip


def cmd_paired(a) -> None:
    """Two checkpoints on the same 2,000 fresh problems (training sizes) and 2,000 at held-out sizes, decoded by the
    engine (W8A8, one pinned core): per-task accuracy, the equal-weight task mean, and McNemar's exact test on the
    problems where exactly one model is right."""
    from math import comb

    ck = torch.load(a.a, weights_only=False)["cfg"]
    ft = ck["finetune"] | ck.get("grpo", {})
    tasks, reads, pause = ft["tasks"], ft["reads"], ft.get("pause", 0)
    sets = {"train sizes": algo_tasks.fresh(a.n, 31337, tasks),
            "held-out sizes": algo_tasks.fresh(a.n, 31338, tasks, sizes=algo_tasks.HARD_SIZES)}  # fmt: skip
    trace = tasks == "algo_trace"
    oks = {}
    for path in (a.a, a.b):
        ex20.cmd_export(argparse.Namespace(ckpt=path))
        cfg = torch.load(path, weights_only=False)["cfg"]
        lm = ex20.fl.runtime(dict(np.load(Path(path).with_suffix(".w8a8.npz"))), cfg)
        for name, exs in sets.items():
            got, _ = engine_answers(lm, exs, reads, pause)
            oks[(path, name)] = [algo_tasks.check(e.prompt, t, trace) for e, t in zip(exs, got, strict=True)]
        if a.pass_k:  # pass@k on the trained-size set: k samples at temperature 1 on the engine (CPU workers)
            from lilbits.training.engine_rollouts import EngineSampler

            exs = sets["train sizes"]
            sm = EngineSampler(cfg, workers=16)
            sm.update(dict(np.load(Path(path).with_suffix(".w8a8.npz"))))
            outs = sm.sample([e.read(reads, pause).encode() for e in exs], a.pass_k, 48, 1.0, 10, seed=7)
            sm.close()
            k = a.pass_k
            hit = [any(algo_tasks.check(e.prompt, outs[i * k + j][0].decode("utf-8", "replace"), trace)
                       for j in range(k)) for i, e in enumerate(exs)]  # fmt: skip
            per: dict = {}
            for e, h in zip(exs, hit, strict=True):
                per.setdefault(e.task, []).append(h)
            pk = {t: sum(v) / len(v) for t, v in sorted(per.items())}
            print(f"{path}: pass@{k} (trained sizes) " + ", ".join(f"{t} {100 * v:.1f}%" for t, v in pk.items())
                  + f", task mean {100 * sum(pk.values()) / len(pk):.1f}%")  # fmt: skip
    res = {}
    for name, exs in sets.items():
        ta, tb = oks[(a.a, name)], oks[(a.b, name)]
        only_a = sum(x and not y for x, y in zip(ta, tb, strict=True))
        only_b = sum(y and not x for x, y in zip(ta, tb, strict=True))
        n, k = only_a + only_b, min(only_a, only_b)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
        per = {}
        for e, x, y in zip(exs, ta, tb, strict=True):
            per.setdefault(e.task, [[], []])
            per[e.task][0].append(x)
            per[e.task][1].append(y)
        acc = {t: (sum(v[0]) / len(v[0]), sum(v[1]) / len(v[1])) for t, v in sorted(per.items())}
        mean = tuple(sum(v[i] for v in acc.values()) / len(acc) for i in (0, 1))
        res[name] = {"per_task": acc, "task_mean": mean, "only_a": only_a, "only_b": only_b, "mcnemar_p": p}
        print(f"\n{name} ({len(exs)} problems): A = {a.a}, B = {a.b}")
        print("| task | A | B |\n|---|---|---|")
        for t, (x, y) in acc.items():
            print(f"| {t} | {100 * x:.1f}% | {100 * y:.1f}% |")
        print(f"| **task mean** | **{100 * mean[0]:.1f}%** | **{100 * mean[1]:.1f}%** |")
        print(f"only A right: {only_a}, only B right: {only_b}, McNemar exact p = {p:.3g}")
    Path(a.b).with_suffix(".paired.json").write_text(json.dumps({"a": a.a, "b": a.b, **res}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--only", nargs="+", help=f"variants: {', '.join(VARIANTS)}, grpo")
    r.add_argument("--steps", type=int, default=STEPS, help="SFT steps per run")
    r.add_argument("--all-seeds", nargs="*", default=[], help="more variants to run on every seed")
    r.add_argument("--grpo-of", default="base", help="the variant whose SFT checkpoints GRPO starts from")
    t = sub.add_parser("table")
    t.add_argument("dir")
    pa = sub.add_parser("paired", help="engine A/B on the same fresh problems with McNemar's test")
    pa.add_argument("a")
    pa.add_argument("b")
    pa.add_argument("--n", type=int, default=2000)
    pa.add_argument("--pass-k", type=int, default=0, help="also pass@k on the trained-size set (engine sampling)")
    fa = sub.add_parser("fast", help="one fast run: curriculum SFT -> GRPO (engine rollouts) -> engine eval")
    fa.add_argument("out")
    fa.add_argument("--sft-steps", type=int, default=1500)
    fa.add_argument("--grpo-steps", type=int, default=100)
    fa.add_argument("--n-per-task", type=int, default=5000, help="train problems per task and level")
    fa.add_argument("--gate", type=float, default=0.2)
    fa.add_argument("--seed", type=int, default=0)
    fa.add_argument("--workers", type=int, default=16)
    pr = sub.add_parser("probe", help="linear probe for the path-star decision on every checkpoint given")
    pr.add_argument("ckpts", nargs="+")
    e = sub.add_parser("eval")
    e.add_argument("ckpt")
    e.add_argument("--no-engine", action="store_true")
    a = ap.parse_args()
    if a.cmd == "fast":
        cmd_fast(a)
    elif a.cmd == "paired":
        cmd_paired(a)
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "probe":
        for c in a.ckpts:
            print(json.dumps(cmd_probe(c)), flush=True)
    elif a.cmd == "eval":
        print(json.dumps({k: v for k, v in cmd_eval(a.ckpt, not a.no_engine).items() if k in ("engine", "train_fit")}))
    else:
        cmd_table(a)


if __name__ == "__main__":
    main()
