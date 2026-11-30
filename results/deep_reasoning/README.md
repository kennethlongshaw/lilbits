# Example 21: deep micro-benchmark for reasoning in sub-1 MB byte models

`examples/21_deep_reasoning.py`, 2026-11-29/30, RTX 4090 for training, the Rust W8A8 engine on one pinned core of an
i9-13900KF (WSL2) for inference. The question: **which technique buys the most reasoning accuracy per µs of CPU and KB
of memory at inference?** It follows example 20's broad round (results/wikitext_rg), whose mean exact match over
Reasoning Gym mixed learned tasks with most-common-answer guessing and never generalized one size up.

## Verdict

1. **Answer format is the biggest lever, and it is free at inference.** Writing the answer in the direction a
   left-to-right model can compute it (addition least-significant digit first, path-star goal-first) takes the H-Net
   from 68.9% to **93.2%** (3 seeds each, 95% intervals 65.4-72.0 vs 90.7-95.1) at the same 9.2 MMACs and ~265 µs
   per question. Addition: 9% → 97% at 3 digits. Path-star: 12% → 90% at arm length 3.
2. **Training budget is the second.** 3,000 → 12,000 SFT steps (+~2 min on the GPU): 59.8% → 68.9%. At 3,000 steps
   even the positive control did not work, so every technique comparison at that budget was meaningless.
3. **Reads, pause bytes, hidden-state loops and GRPO do not move the mean** at either budget. At 12k steps: reads 2
   70.6% (+1.7, at 1.7x the µs), pause 8 69.3%, loops x2 69.0%, GRPO 68.4%; all inside the base model's seed spread
   (± 3.2). Reads 2 and pause 8 do help 3-digit addition (9% → 29%), which the answer format solves outright.
   pass@8 is only ~5 points above greedy, so GRPO has little to sharpen.
4. **Nobody generalizes to longer inputs.** Every model, including a param-matched transformer and a 4x-wide H-Net,
   is at 0-5% one size past training on rev, add and star; grid holds 20-26% at 6x6 after 70-77% at 5x5. This needs
   its own fix (position or index hints, a size curriculum), not more of the techniques above.
5. **The H-Net is the bottleneck for addition, not for the rest.** A param-matched transformer (2.3x the MACs, no
   engine path) gets 82 / 60% on 2 / 3 digits where the H-Net gets 10 / 1% at 3k steps; with the answer reversed the
   H-Net reaches 99 / 97%.

For the flagship this means: ship answers in the computable direction and train longer before adding inference-time
machinery; none of reads, pause or loops earned its prefill or MAC cost here.

## Setup

**Tasks** (`lilbits.algo_tasks`, minimal byte format, exact solvers that read only the prompt):

| task | example | size knob | trained / held out |
|---|---|---|---|
| rev | `rev:kqzpa=` → `apzqk` | string length | 2-8 / 9-16 |
| add | `add:4821+390=` → `5211` | digits of the larger operand | 1-4 / 5-8 |
| star | `star:31>58 12>31 31>77 77>40 58>23\|31>23=` → `31 58 23` | arm length (2 arms) | 2-4 / 5-8 |
| grid | `grid:4\|S..#\|.#..\|...#\|#.G.=` → shortest moves | side | 3-5 / 6-8 |

2,000 train problems per size (29.5K unique after removing anything in test), 50 test problems per size (850) and 50
per held-out size (950). grid answers are accepted if they are any shortest path (the checker walks the grid).

**Model**: the flagship's space-patched H-Net (enc 1x64, main 4x96 once per word, dec 3x64, conv 4; 0.74M params,
874 KB W8A8 bundle, 77 KB state) trained from scratch (example 20 showed WikiText pretraining hurts these tasks), SFT
with loss on the answer bytes, batch 64, AdamW 1e-3 cosine, torch.compile.

**Variants**

| variant | what | inference cost |
|---|---|---|
| base | the H-Net, 1 read | 9.2 MMACs, ~265 µs per question |
| reads2 | the question read twice (RS between) in training and eval | prefill x~2 |
| pause8 | 8 think bytes (0x1F) after the question | +8 prefill bytes |
| loop2 | the main network run twice per patch, shared weights, input injection (`SpaceHNetConfig.main_loops`) | +34% MACs; torch only |
| GRPO | 300 steps after SFT, solver-graded partial credit, 32 x 8 samples, Dr. GRPO advantages | same as base |
| trace | positive control: add answered least-significant first, star answered goal-first | same as base |
| shuffled | negative control: answers permuted within each task | same as base |
| overfit10 | 10 train problems per task, 1,500 steps: can the optimizer fit at all? | same as base |
| wide | H-Net at 2x width (2.9M params) | 2.1x µs, 3.6x bundle |
| transformer | param-matched causal transformer (d128 x 4, learned positions) | 2.3x MACs; torch only |

**Measurements**: accuracy by torch greedy decode on the GPU, per size; 3 seeds (init + data order) for the main
variants, mean ± seed std and a 95% bootstrap interval over seeds x problems; pass@8 at temperature 1; engine W8A8
greedy answers on one `taskset`-pinned core (µs and CPU per question, bundle, state) and their agreement with torch;
a logistic probe for the path-star decision on the hidden state at `=`. MMACs per question = linear MACs per byte x
(prompt + answer bytes), the cost axis for models the engine cannot run. WSL2 has no `perf`, so there are no
hardware counters.

## Round 2: 12,000 SFT steps (runs/21L)

| variant | seeds | test acc (mean ± seed std) | 95% CI | hard acc | pass@8 | MMACs / q | engine agree | µs / q (1 core) |
|---|---|---|---|---|---|---|---|---|
| base | 3 | 68.9 ± 3.2% | 65.4-72.0 | 1.6% | 73.9% | 9.2 | 96.2% | 264 |
| reads2 | 3 | 70.6 ± 1.7% | 68.4-72.9 | 2.0% | 77.1% | 15.3 | 96.7% | 449 |
| pause8 | 3 | 69.3 ± 2.0% | 66.7-71.9 | 1.7% | 73.9% | 10.4 | 96.0% | 301 |
| loop2 | 3 | 69.0 ± 2.7% | 66.0-72.1 | 2.0% | 74.5% | 12.3 | (torch only) | |
| SFT → GRPO | 3 | 68.4 ± 3.3% | 64.7-71.6 | 1.6% | 72.8% | 9.2 | 96.4% | 267 |
| **trace (answer format)** | 3 | **93.2 ± 2.3%** | 90.7-95.1 | 1.6% | 95.5% | 9.2 | 99.4% | 269 |

Accuracy by size (mean of 3 seeds; sizes right of the bar were never trained on):

| add | 1 | 2 | 3 | 4 \| | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| base | 66 | 75 | 9 | 2 | 0 | 0 | 0 | 0 |
| reads2 | 62 | 77 | 29 | 6 | 0 | 0 | 0 | 0 |
| pause8 | 70 | 89 | 29 | 5 | 0 | 0 | 0 | 0 |
| loop2 | 67 | 73 | 11 | 3 | 0 | 0 | 0 | 0 |
| GRPO | 65 | 74 | 9 | 1 | 0 | 0 | 0 | 0 |
| trace | 96 | 99 | 97 | 87 | 0 | 0 | 0 | 0 |

| star | 2 | 3 | 4 \| | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| base | 42 | 12 | 3 | 0 | 0 | 0 | 0 |
| reads2 | 45 | 17 | 7 | 0 | 0 | 0 | 0 |
| pause8 | 25 | 2 | 1 | 0 | 0 | 0 | 0 |
| loop2 | 37 | 15 | 10 | 0 | 0 | 0 | 0 |
| GRPO | 39 | 12 | 5 | 0 | 0 | 0 | 0 |
| trace | 97 | 90 | 55 | 0 | 0 | 0 | 0 |

| grid | 3 | 4 | 5 \| | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| base | 98 | 92 | 73 | 21 | 6 | 3 |
| reads2 | 99 | 86 | 72 | 25 | 10 | 2 |
| pause8 | 99 | 89 | 72 | 18 | 10 | 4 |
| loop2 | 98 | 89 | 70 | 26 | 9 | 3 |
| GRPO | 98 | 91 | 70 | 20 | 8 | 3 |
| trace | 98 | 89 | 77 | 23 | 3 | 4 |

rev is 99-100% at every trained length (2-8) and 0-1% at 9-16 for every variant.

## Round 1: 3,000 SFT steps, ceilings and controls (runs/21)

| variant | seeds | test acc | 95% CI | hard acc | pass@8 | MMACs / q | engine agree | µs / q | train fit |
|---|---|---|---|---|---|---|---|---|---|
| base | 3 | 59.8 ± 1.4% | 57.5-62.0 | 1.5% | 67.0% | 9.2 | 93.6% | 274 | |
| reads2 | 3 | 59.5 ± 0.8% | 57.5-61.5 | 1.8% | 66.9% | 15.3 | 93.8% | 415 | |
| pause8 | 1 | 57.5% | 54.1-60.8 | 0.9% | 63.8% | 10.4 | 94.5% | 301 | |
| loop2 | 1 | 58.4% | 55.1-61.6 | 2.2% | 66.1% | 12.3 | | | |
| SFT → GRPO | 3 | 59.3 ± 1.3% | 57.0-61.5 | 1.5% | 65.3% | 9.2 | 94.8% | 263 | |
| trace | 3 | 58.3 ± 2.6% | 55.1-61.0 | 1.4% | 66.4% | 9.2 | 94.8% | 261 | |
| wide (4x params) | 3 | 61.0 ± 1.6% | 58.6-63.6 | 2.3% | 68.9% | 35.9 | 97.0% | 570 | |
| transformer | 1 | 71.1% | 67.9-74.1 | 0.6% | 79.9% | 21.3 | | | |
| shuffled answers | 1 | 1.2% | 0.6-1.9 | 0.2% | 3.8% | 8.7 | 91.2% | 245 | |
| overfit 10 / task | 1 | 0.2% | 0.0-0.6 | 0.0% | 0.6% | 9.1 | 80.5% | 255 | **100%** |
| base, 12k steps | 1 | 70.0% | 66.9-72.9 | 2.2% | 74.9% | 9.2 | 97.2% | 264 | |
| trace, 12k steps | 1 | 86.2% | 84.0-88.6 | 1.9% | 90.5% | 9.2 | 98.8% | 264 | |
| transformer, 12k steps | 1 | 76.8% | 74.0-79.5 | 0.4% | 79.3% | 21.3 | | | |

- The controls behave: 10 problems per task are fit exactly (the optimizer is fine), shuffled answers score ~1%
  (no leakage from prompt to answer), and the answer-format control works once the budget is large enough.
- Width buys 1 point at 2.1x the µs: the H-Net at this size is not capacity-bound on these tasks, it is
  budget- and format-bound. The transformer's lead is mostly addition (84 / 82 / 60 / 40% on 1-4 digits).

## Checks and caveats

- **Engine vs torch**: the W8A8 engine gives the same greedy answer as fp32 torch on 96-99% of problems for trained
  models (92-95% after 3k steps, 80-91% for the controls, whose outputs are near-ties). Accuracy on the engine is
  correspondingly a little lower; every number above is torch greedy unless marked µs or agreement.
- **Probe**: the path-star decision (which arm) is not linearly decodable from the hidden state at `=` in any model
  (48-52%, chance). Models that get it right decide while writing the answer (after the start node).
- One GPU, one machine. The CLI µs come from one pinned core while the GPU was idle; GRPO's wall time is mostly
  sampling (re-running the prefix per byte).
- loop2 runs only in torch (the engine refuses `main_loops > 1`); its cost is MACs, not µs.

## Next

- Length generalization is now the open problem: index hints / position coupling in the byte format, or a size
  curriculum that keeps a held-out top size.
- Path-star forward (the planning case) is still 3-12% at arm length 3-4 after 12k steps; the goal-first format solves
  it, which is the clean result to beat with any inference-time thinking.

## Reproduce

    uv sync --extra rg
    uv run --extra rg python examples/21_deep_reasoning.py run runs/21                                  # round 1
    uv run --extra rg python examples/21_deep_reasoning.py run runs/21 --only base_long trace_long transformer_long --seeds 0
    uv run --extra rg python examples/21_deep_reasoning.py run runs/21L --steps 12000 \
        --only base trace reads2 pause8 loop2 grpo --all-seeds pause8 loop2                            # round 2
    uv run python examples/21_deep_reasoning.py table runs/21L

Per-run JSON (accuracy per problem and size, outputs, pass@8, engine numbers, probes) is in `round1/` and `round2/`.
