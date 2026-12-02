"""Collect example 20's METRICS lines (logs/<corpus>_<model>.log, infer from logs/infer_<corpus>_<model>.log if present)
into results.json and a markdown table. uv run python results/looped_moe/collect.py"""

import json
from pathlib import Path

HERE = Path(__file__).parent


def metrics(path: Path) -> dict | None:
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        if line.startswith("METRICS "):
            return json.loads(line[8:])
    return None


rows = {}
for log in sorted((HERE / "logs").glob("*.log")) + sorted((HERE / "logs" / "seed1").glob("*.log")):
    if log.name.startswith("infer"):
        continue
    corpus, _, model = log.stem.partition("_edu_") if "fineweb_edu" in log.stem else log.stem.partition("_")
    corpus = "fineweb_edu" if "fineweb_edu" in log.stem else corpus
    m = metrics(log)
    if m is None:
        continue
    name = next(iter(m["test"].keys() - {"wall_s", "cpu_s", "cpu_util", "peak_extra_mib"}))
    seed1 = log.parent.name == "seed1"
    reps = [] if seed1 else [metrics(HERE / "logs" / f"infer{i}_{log.stem}.log") for i in (1, 2, 3)]
    reps = [r["infer"][name] for r in reps if r]
    inf = dict(m["infer"][name])
    if reps:  # quiet-machine re-runs: median decode / prefill over the repeats
        for k in [k for k in inf if k.startswith("loops_")]:
            inf[k] = {
                f: sorted(r[k][f] for r in reps)[len(reps) // 2] if isinstance(inf[k][f], float) else inf[k][f]
                for f in inf[k]
            }
    inf["quiet_reps"] = len(reps)
    if seed1:
        model += "_seed1"
    rows[f"{corpus}/{model}"] = {
        "train": {k: v for k, v in m["train"][name].items() if k != "monitor"},
        "monitor": m["train"][name]["monitor"],
        "test": m["test"][name],
        "infer": inf,
        "train_wall_s": m["train"][name]["wall_s"],
    }
(HERE / "results.json").write_text(json.dumps(rows, indent=1, default=float))

lines = [
    "| corpus | model | params | bpb | bpb @ loops 1 / 2 / 4 / 6 | train s/step | decode ms/B @1 / 2 / 4 loops | "
    "active weights/B @ max loops | routing overlap l1→l2, l2→l3 | resid RMS per loop |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for key, r in rows.items():
    corpus, model = key.split("/")
    t, inf = r["test"], r["infer"]
    bl = t.get("bpb_by_test_loops")
    loops = " / ".join(f"{bl[str(n)]:.3f}" for n in (1, 2, 4, 6)) if bl else "-"
    dec = " / ".join(f"{inf[k]['decode_ms_per_byte']:.2f}" for k in ("loops_1", "loops_2", "loops_4") if k in inf)
    act = next(inf[k]["active_weights_per_byte"] for k in ("loops_4", "loops_1") if k in inf)
    mon = t["monitor"]
    ov = ", ".join(f"{v:.2f}" for v in mon.get("routing_overlap", [])[:2]) or "-"
    rr = ", ".join(f"{v:.2f}" for v in mon["resid_rms"])
    lines.append(
        f"| {corpus} | {model} | {t['params'] / 1e3:.0f}K | {t['bpb']:.3f} | {loops} | "
        f"{r['train_wall_s'] / r['train']['steps']:.2f} | {dec} | {act / 1e3:.0f}K | {ov} | {rr} |"
    )
print("\n".join(lines))
