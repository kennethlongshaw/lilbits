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
    out = []
    for i in range(0, len(prompts), batch):
        _, _, texts = sample_recompute(fn, prompts[i : i + batch], 48, temperature, 10, g, dev)
        out += [t.decode("utf-8", errors="replace") for t in texts]
    return [out[i * k : (i + 1) * k] for i in range(len(exs))] if k > 1 else out


def curve(exs, oks) -> dict:
    by = {}
    for e, ok in zip(exs, oks, strict=True):
        by.setdefault(f"{e.task}/{e.size}", []).append(float(ok))
    return {k: sum(v) / len(v) for k, v in by.items()}


def cmd_eval(ckpt: str, engine: bool, pass_k: int = 8) -> dict:
    """Torch greedy eval on test + hard (per-size curves), pass@k on test, and (engine models) the engine's W8A8
    answers and their agreement with torch."""
    model, ck = ex20.load(ckpt)
    model = model.to(ex20.device()).eval()
    ft = ck["cfg"]["finetune"] | ck["cfg"].get("grpo", {})
    tasks, reads, pause = ft["tasks"], ft["reads"], ft.get("pause", 0)
    trace = tasks == "algo_trace"
    res = {"ckpt": ckpt, "tasks": tasks, "reads": reads, "pause": pause}
    # cost axis for every model, engine or not: linear MACs per question = MACs / byte x (prompt + answer bytes)
    probe = algo_tasks.examples("test", N_TEST, tasks=tasks)
    xb = [e.read(reads, pause).encode() for e in probe[:256]]
    with torch.no_grad():
        T = max(map(len, xb))
        x = torch.tensor([list(b.ljust(T, b" ")) for b in xb], device=next(model.parameters()).device)
        bpp = model(x)[1].get("bytes_per_patch", 1.0)
    mpb = ex20.macs(model, bpp)
    for split in ("test", "hard"):
        exs = algo_tasks.examples(split, N_TEST, tasks=tasks)
        got = torch_answers(model, exs, reads, pause=pause)
        oks = [algo_tasks.check(e.prompt, t, trace) for e, t in zip(exs, got, strict=True)]
        res[split] = {"oks": oks, "outputs": got, "curve": curve(exs, oks), "acc": sum(oks) / len(oks)}
        n_bytes = sum(len(e.read(reads, pause).encode()) + len(t) + 1 for e, t in zip(exs, got, strict=True))
        res[split]["mmacs_per_question"] = mpb * n_bytes / len(exs) / 1e6
        if split == "test" and pass_k:
            samp = torch_answers(model, exs, reads, temperature=1.0, k=pass_k, seed=1, pause=pause)
            hit = [any(algo_tasks.check(e.prompt, t, trace) for t in ts) for e, ts in zip(exs, samp, strict=True)]
            one = [
                sum(algo_tasks.check(e.prompt, t, trace) for t in ts) / pass_k for e, ts in zip(exs, samp, strict=True)
            ]
            res[split] |= {f"pass@{pass_k}": sum(hit) / len(hit), "pass@1_sampled": sum(one) / len(one),
                           f"pass@{pass_k}_curve": curve(exs, hit)}  # fmt: skip
    if ft.get("train_prompts"):  # overfit check: accuracy on the problems it was trained on
        keep = set(ft["train_prompts"])
        exs = [e for e in algo_tasks.examples("train", ft["n_per_task"], tasks=tasks) if e.prompt in keep]
        got = torch_answers(model, exs, reads, pause=pause)
        res["train_fit"] = sum(algo_tasks.check(e.prompt, t, trace) for e, t in zip(exs, got, strict=True)) / len(exs)
    if engine:
        ex20.cmd_export(argparse.Namespace(ckpt=ckpt))
        # one pinned P-core for the latency numbers
        cmd = [sys.executable, "-W", "ignore", str(HERE / "20_wikitext_reasoning_gym.py"), "rg-eval", ckpt,
               "--n-test", str(N_TEST)]  # fmt: skip
        subprocess.run(["taskset", "-c", "2", *cmd], check=True, capture_output=True)
        eng = json.loads(Path(ckpt).with_suffix(".rg.json").read_text())
        agree = {s: sum(a.strip() == b.strip() for a, b in zip(eng["outputs" + sfx], res[s]["outputs"], strict=True))
                 / len(res[s]["outputs"]) for s, sfx in (("test", ""), ("hard", "_hard"))}  # fmt: skip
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
                "shuffle_answers": False, "pause": 0}  # fmt: skip
        a = argparse.Namespace(**(base | opts))
        if variant == "overfit10":
            a.steps = 1500
        ex20.cmd_finetune(a)
    if not grpo:
        return ck
    dst = out / f"{variant}_grpo_s{seed}.pt"
    if not dst.exists():
        g = {"steps": 300, "lr": None, "group": None, "prompts": None, "no_shaping": False, "std_norm": False}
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
        plan += [("base", s, True) for s in a.seeds]
    for v, s, g in plan:
        if v == "grpo":
            continue
        t = time.perf_counter()
        ck = train(out, v, s, g)
        if not ck.with_suffix(".deep.json").exists():
            cmd_eval(str(ck), VARIANTS[v][1])
        if not ck.with_suffix(".probe.json").exists() and VARIANTS[v][0]["tasks"] == "algo":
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
    sizes = {t: list(algo_tasks.TRAIN_SIZES[t]) + list(algo_tasks.HARD_SIZES[t]) for t in algo_tasks.TASK_SETS["algo"]}
    print(
        "| variant | seeds | test acc (mean ± seed std) | 95% CI | hard acc | 95% CI | pass@8 (test) | "
        "MMACs / question | engine agree | "
        "µs / question (1 core) | state KB | bundle KB | overfit (train) | star arm: probe / model, test / hard |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, rs in runs.items():
        row = [name, str(len(rs))]
        for split in ("test", "hard"):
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
    print("\nAccuracy by size (mean over seeds; sizes after the bar were never trained on):\n")
    for t, ss in sizes.items():
        n_train = len(algo_tasks.TRAIN_SIZES[t])
        print(f"| {t} | " + " | ".join(str(s) + ("|" if i == n_train - 1 else "") for i, s in enumerate(ss)) + " |")
        print("|---|" + "---|" * len(ss))
        for name, rs in runs.items():
            vals = []
            for s in ss:
                split = "test" if s in algo_tasks.TRAIN_SIZES[t] else "hard"
                v = [r[split]["curve"].get(f"{t}/{s}") for r in rs]
                v = [x for x in v if x is not None]
                vals.append(f"{100 * statistics.mean(v):.0f}" if v else "")
            print(f"| {name} | " + " | ".join(vals) + " |")
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--only", nargs="+", help=f"variants: {', '.join(VARIANTS)}, grpo")
    r.add_argument("--steps", type=int, default=STEPS, help="SFT steps per run")
    r.add_argument("--all-seeds", nargs="*", default=[], help="more variants to run on every seed")
    t = sub.add_parser("table")
    t.add_argument("dir")
    pr = sub.add_parser("probe", help="linear probe for the path-star decision on every checkpoint given")
    pr.add_argument("ckpts", nargs="+")
    e = sub.add_parser("eval")
    e.add_argument("ckpt")
    e.add_argument("--no-engine", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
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
