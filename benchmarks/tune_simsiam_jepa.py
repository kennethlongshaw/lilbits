"""Optuna (TPE + median pruning) sweep of example 38's SimSiam-JEPA loss terms, each kept above a floor so no part
is switched off: jepa weight, variance floor, VICReg covariance, batch-mean penalty, and Y length in chunks.

Workers are separate processes (1 CPU thread each) sharing a journal file. Objective: held-out bpb after --steps;
collapse metrics (target pairwise cos, normalized effective ranks, pred-target cos) of the last 500 steps are stored
as trial user attrs.

    python benchmarks/tune_simsiam_jepa.py --trials 24 --workers 4 --steps 1000 --dir results/simsiam_jepa/optuna
    python benchmarks/tune_simsiam_jepa.py --dir results/simsiam_jepa/optuna --report
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

ROOT = Path(__file__).resolve().parents[1]
FLOORS = dict(jepa=0.1, var=0.03, cov=0.02, mean=0.02)  # sensible minimums: every added term stays on
CEILS = dict(jepa=1.0, var=0.5, cov=0.5, mean=0.5)


def example():
    spec = importlib.util.spec_from_file_location("ex38", ROOT / "examples/38_simsiam_jepa_hnet.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["ex38"] = m
    spec.loader.exec_module(m)
    return m


def suggest(trial) -> list[str]:
    argv = []
    for k in FLOORS:
        argv += [f"--{k}", str(trial.suggest_float(k, FLOORS[k], CEILS[k], log=True))]
    argv += ["--y-chunks", str(trial.suggest_int("y_chunks", 1, 3))]
    return argv


def collapse_attrs(log: list[dict], last: int) -> dict:
    recs = [r for r in log if "cos" in r and r["step"] >= last]
    keys = ["cos", "tgt_pairwise_cos", "tgt_std", "tgt_rank_norm", "online_rank_norm", "bytes_per_chunk"]
    return {k: float(np.mean([r[k] for r in recs])) for k in keys} if recs else {}


def worker(a):
    ex = example()
    study = optuna.load_study(study_name="simsiam", storage=JournalStorage(JournalFileBackend(str(Path(a.dir) / "journal.log"))))

    def objective(trial):
        argv = suggest(trial) + ["--steps", str(a.steps), "--eval-every", str(a.eval_every), "--threads", "1",
                                 "--seed", str(a.seed)] + (["--train", a.train, "--test", a.test] if a.train else [])
        args = ex.parse(argv)

        def report(step, ev, log):
            if 0 < step < a.steps:
                trial.report(ev["test_bpb"], step)
                if trial.should_prune():
                    trial.set_user_attr("collapse", collapse_attrs(log, step - 500))
                    raise optuna.TrialPruned()

        out = ex.train(args, report)
        trial.set_user_attr("collapse", collapse_attrs(out["log"], a.steps - 500))
        return out["log"][-1]["test_bpb"] if "test_bpb" in out["log"][-1] else [r for r in out["log"] if "test_bpb" in r][-1]["test_bpb"]

    study.optimize(objective, n_trials=a.trials_per_worker)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/simsiam_jepa/optuna")
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", default="")
    ap.add_argument("--test", default="")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--trials-per-worker", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    Path(a.dir).mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(Path(a.dir) / "journal.log")))
    if a.worker:
        return worker(a)
    study = optuna.create_study(study_name="simsiam", storage=storage, direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=a.seed, n_startup_trials=8, multivariate=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=250))
    if not a.report:
        if not study.trials:  # anchor: run 3's hand-picked config, so the sweep starts from a known point
            study.enqueue_trial(dict(jepa=0.3, var=0.1, cov=0.1, mean=0.1, y_chunks=1))
        per = -(-a.trials // a.workers)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        procs = [subprocess.Popen([sys.executable, __file__, "--worker", "--trials-per-worker", str(per)] +
                                  [x for x in sys.argv[1:]], env=env,
                                  stdout=open(Path(a.dir) / f"worker{i}.log", "w"), stderr=subprocess.STDOUT)
                 for i in range(a.workers)]
        for p in procs:
            p.wait()
    rows = []
    for t in sorted(study.trials, key=lambda t: (t.value is None, t.value or 9)):
        rows.append(dict(number=t.number, state=t.state.name, bpb=t.value,
                         last_bpb=max(t.intermediate_values.items())[1] if t.intermediate_values else None,
                         **t.params, **t.user_attrs.get("collapse", {})))
    (Path(a.dir) / "trials.json").write_text(json.dumps(rows, indent=1))
    for r in rows[:10]:
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}))


if __name__ == "__main__":
    main()
