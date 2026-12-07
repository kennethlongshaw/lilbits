"""Table for the 'match dense with a smaller looped MoE' sweep: uv run python results/looped_moe/small_table.py"""

import json
import statistics as st
from pathlib import Path

L = Path(__file__).parent / "logs"


def met(p: Path):
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith("METRICS "):
                return json.loads(line[8:])
    return None


RUNS = {  # name: (training logs, checkpoint stem for the quiet infer re-runs, deployed loop count)
    "dense": (["fineweb_edu_dense.log", "seed1/fineweb_edu_dense.log"], "20_fineweb_edu_dense", 1),
    "dense-2": (["small/dense-2.log"], "20_small_dense-2", 1),
    "moe": (["fineweb_edu_moe.log", "seed1/fineweb_edu_moe.log"], "20_fineweb_edu_moe", 1),
    "lm-E4-k2-h128-L4-fixed-naive": (["small/lm-E4-k2-h128-L4-fixed-naive.log"], None, 4),
    "lm-E4-k2-h128-L4-rand-adapter": (["small/lm-E4-k2-h128-L4-rand-adapter.log"], None, 4),
    "lm-E8-k4-h64-L4-fixed-naive": (["small/lm-E8-k4-h64-L4-fixed-naive.log"], None, 4),
    "lm-E4-k2-h64-L4-fixed-naive": (["small/lm-E4-k2-h64-L4-fixed-naive.log"], None, 4),
    "lm-E4-k2-h64-L4-U1-fixed-naive": (
        ["small/lm-E4-k2-h64-L4-U1-fixed-naive.log", "small/seed1/lm-E4-k2-h64-L4-U1-fixed-naive.log"],
        None,
        4,
    ),
    "lm-E2-k1-h128-L4-U1-fixed-naive": (["small/lm-E2-k1-h128-L4-U1-fixed-naive.log"], None, 4),
    "lm-E4-k2-h64-L3-U1-fixed-naive": (["small/lm-E4-k2-h64-L3-U1-fixed-naive.log"], None, 3),
}
rows = {}
for name, (logs, stem, R) in RUNS.items():
    ms = [m for m in (met(L / f) for f in logs) if m]
    if not ms:
        continue
    stem = stem or f"20_small_{name}"
    reps = [met(L / "small" / "infer" / f"{stem}_r{i}.log") for i in (1, 2, 3)]
    reps = [r["infer"][name] for r in reps if r]
    k = f"loops_{R}"
    if not reps or k not in reps[0]:
        k = "loops_1"
    inf = {f: st.median(r[k][f] for r in reps) for f in reps[0][k]} if reps else {}
    tr = ms[0]["train"][name]
    rows[name] = {
        "params": ms[0]["test"][name]["params"],
        "bpb_seeds": [m["test"][name]["bpb"] for m in ms],
        "deployed_loops": R,
        "train_s_per_step": tr["wall_s"] / tr["steps"],
        "train_peak_mib": tr["peak_extra_mib"],
        "infer": inf,
        "infer_peak_mib": st.median(r["peak_extra_mib"] for r in reps) if reps else None,
    }
(Path(__file__).parent / "small_results.json").write_text(json.dumps(rows, indent=1))
print(
    "| model | params (% of dense) | int8 / fp16 | bpb (seeds) | loops | weights read / byte | prefill B/s |"
    " decode ms/B | decode state | train s/step |"
)
print("|---|---|---|---|---|---|---|---|---|---|")
for n, r in rows.items():
    i = r["infer"]
    p = r["params"]
    b = " / ".join(f"{v:.3f}" for v in r["bpb_seeds"])
    cost = (
        f"{i['active_weights_per_byte'] / 1e3:.0f}K | {i['prefill_bytes_per_s'] / 1e3:.1f}K | {i['decode_ms_per_byte']:.2f}"
        f" | {i['decode_state_bytes'] / 1024:.0f} KB"
        if i
        else "- | - | - | -"
    )
    print(
        f"| {n} | {p / 1e3:.0f}K ({p / 630112:.0%}) | {p / 1e6:.2f} / {2 * p / 1e6:.2f} MB | {b} | {r['deployed_loops']} |"
        f" {cost} | {r['train_s_per_step']:.2f} |"
    )
