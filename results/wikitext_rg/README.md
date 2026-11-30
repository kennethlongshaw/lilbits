# Example 20: WikiText-103 on the GPU, the Rust engine on the CPU, Reasoning Gym post-training

`examples/20_wikitext_reasoning_gym.py`, 2026-11-29. Machine: i9-13900KF (WSL2), 64 GB, RTX 4090. This is the
**baseline round** of a micro pipeline for testing techniques on byte models that run in a few MiB on one CPU core.
Objectives in order: minimal runtime CPU and memory, then accuracy, then train time (but iterations must stay fast).
Single seed everywhere: gaps of a few points are not settled.

## Verdict

- **CPU: the H-Net is ~12% faster to decode and ~25% faster to prefill** than the plain GDN (0.0092-0.0098 vs
  0.0107-0.011 ms/B, 157-161K vs 106-131K B/s), for 0.4 MiB more RSS (4.3 vs 3.9 MiB) and 0.27 MB more weights.
  It is **0.06-0.07 bpb worse** at equal bytes / param and **2-5x slower to train on the GPU** (the patch count
  changes every batch, so compiled graphs are re-traced).
- **Text pretraining hurts these reasoning tasks.** SFT from scratch beats SFT from the WikiText model everywhere
  (plain, easy set: 94% vs 73%; H-Net: 82% vs 58%), and more pretraining is worse (plain 400 B/param: 65%).
- **GRPO with partial credit added nothing.** On its own (from the WikiText model) it collapses to a constant answer
  per task (21%, the always-the-most-common-answer score). After SFT it holds level (plain 73% → 72%, H-Net planning
  58.6% → 58.6%).
- **Reading the prompt 2 or 3 times did not help** the H-Net on planning tasks (58.6 / 58.9 / 57.9% for 1 / 2 / 3
  reads, prefill cost 3.2 / 5.9 / 9.2 ms per question).
- **Nothing generalizes one size up.** On the hard split (each task one notch past its training settings: 9-letter
  words, 3-digit sums, 5-word lists, 5-node paths, 5x5 grids) every model falls to ~0% on most tasks. The models
  learned the training sizes, not procedures. This is the main finding, and the reason for the next round (below).

## Pipeline

    pretrain   WikiText-103 raw (Merity et al. 2016; lilbits.corpus "wikitext103", detokenized: "1 @,@ 000" -> "1,000",
               "lobster ," -> "lobster,"), the whole 519 MB train split on the GPU as uint8; batch 32 x 256 bytes,
               AdamW 3e-3 cosine, fp32 + TF32, torch.compile; steps from bytes / param
    engine     W8A8 export to one .lbm, held-out bpb on the official test split (512 x 256 bytes) through the Rust
               engine, CLI bench (3 fresh processes, median; 512-byte prompt, 2,048 greedy bytes, best of 5)
    SFT        Reasoning Gym problems (lilbits.rg_tasks), loss on the answer bytes only, 64 x 4,000 steps (easy set) or
               32 x 3,000 / 6,000 steps (planning / target sets), AdamW 1e-3 cosine
    GRPO       32 prompts x 8 samples at temperature 1, reward = 1 for exact, else the verifier's partial credit
               (capped at 0.9) or 0.5 x string similarity, centered group advantages (no std scaling), one on-policy
               update per batch, micro-batched backward, lr 1e-4 (after SFT) or 1e-3 (from the pretrained model)
    eval       greedy decode on the engine (W8A8, one thread) until the newline, exact match on 200 unseen problems per
               task at the training settings (test) and one notch past them (hard)

Reasoning Gym task sets (`lilbits.rg_tasks.TASK_SETS`, easiest settings; prompts are Reasoning Gym's own text):

| set | tasks |
|---|---|
| easy | spell_backward (3-6 letters), chain_sum (2 terms, 1-2 digits), word_sequence_reversal (2-3 words), letter_counting (1-3 words) |
| plan | path_star (2 arms of 2-3 edges), shortest_path (3x3-4x4 grids), maze (2-4 steps), course_schedule (3-5 courses) |
| target | the 8 above (letter_counting at 2-3 words) + word_sorting (3-4 words) + family_relationships (3-4 people) |

## Pretraining (WikiText-103, GPU) and CPU inference (W8A8 engine, one thread)

| model | params | bytes / param | train MB | train wall s | train MB/s | linear PFLOP | GPU kJ | peak GPU MiB (alloc / reserved) | test bpb (engine) | bytes / patch | MACs / byte | bundle MB | decode ms / B | decode CPU ms / B | prefill B/s | RSS MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain GDN d96 x4, 4 heads, conv 4 | 0.51M | 20 | 10 | 19 | 0.55 | 0.03 | 2.8 | 1119 / 1734 | 2.1017 | 1.00 | 0.51M | 0.60 | 0.0110 | 0.0146 | 130,711 | 3.9 |
| plain GDN d96 x4, 4 heads, conv 4 | 0.51M | 100 | 51 | 82 | 0.62 | 0.16 | 14.7 | 1119 / 1156 | 1.8910 | 1.00 | 0.51M | 0.60 | 0.0109 | 0.0146 | 130,526 | 3.9 |
| plain GDN d96 x4, 4 heads, conv 4 | 0.51M | 400 | 205 | 287 | 0.71 | 0.62 | 54.7 | 1119 / 1734 | 1.8020 | 1.00 | 0.51M | 0.60 | 0.0107 | 0.0146 | 106,207 | 3.9 |
| space H-Net enc 1x64, main 4x96, dec 3x64, conv 4 | 0.74M | 20 | 15 | 78 | 0.19 | 0.03 | 7.7 | 1382 / 1804 | 2.1739 | 5.88 | 0.32M | 0.87 | 0.0094 | 0.0098 | 156,492 | 4.3 |
| space H-Net enc 1x64, main 4x96, dec 3x64, conv 4 | 0.74M | 100 | 74 | 596 | 0.12 | 0.14 | 56.7 | 1402 / 8366 | 1.9640 | 5.88 | 0.32M | 0.87 | 0.0092 | 0.0098 | 161,395 | 4.3 |
| space H-Net, same, mixed windows 128-1024 | 0.74M | 100 | 74 | 992 | 0.07 | 0.14 | | | 1.9734 | 5.88 | 0.32M | 0.87 | 0.0101 | 0.0098 | 149,288 | 4.3 |
| space H-Net enc 1x64, main 4x96, dec 3x64, conv 4 | 0.74M | 400 | 295 | 1113 | 0.27 | 0.56 | 122.7 | 1416 / 1806 | 1.8603 | 5.88 | 0.32M | 0.87 | 0.0098 | 0.0098 | 156,707 | 4.3 |

- Bytes / param is the free lever for runtime cost: the same 0.51M plain model goes 2.10 → 1.89 → 1.80 bpb from 20 to
  400 bytes / param (0.4 epochs of WikiText-103 at most) with identical decode cost and RSS.
- Batch size matters at fixed data: plain at 20 B/param scored 2.06 (16 x 256), 2.10 (32 x 256), 2.41 (64 x 512).
- Mixed window lengths (128-1024 per step, same bytes per step): held-out bpb by position is flat to 2 KB (1.91 at
  0-256, 1.93 at 1024-2048), so the state holds past the training windows. It cost 0.01 bpb at 256.
- H-Net wall times include torch.compile re-tracing for new patch counts (the 100 B/param run paid most of it, the 400
  run reused the cache). Decode CPU ms / B is quantized by the 10 ms CPU-clock tick over 2,048 bytes.

## Easy set (4 tasks), exact match on the engine: test / hard

| model | init | post-training | steps | wall s | GPU kJ | peak GPU MiB | spell_backward | chain_sum | word_sequence_reversal | letter_counting | mean exact | WikiText bpb after | ms / question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| always the most common answer | | | | | | | 0.0% | 2.5% | 0.0% | 80.5% | 20.8% | | |
| plain | scratch | SFT | 4000 | 48 | 12.8 | 1268 | 100.0% / 17.0% | 95.5% / 0.0% | 98.0% / 0.0% | 83.0% / 54.0% | **94.1%** / 17.8% | 11.442 | 0.85 |
| plain | pretrained, 100 B/param | SFT | 4000 | 50 | 12.8 | 1268 | 94.0% / 2.5% | 48.0% / 0.0% | 70.0% / 0.0% | 80.0% / 57.5% | **73.0%** / 15.0% | 8.889 | 0.83 |
| plain | pretrained, 100 B/param | SFT → GRPO | 4000 + 300 | 206 | 63.6 | 5647 | 91.5% / 1.5% | 46.0% / 0.0% | 70.0% / 0.0% | 80.5% / 56.5% | **72.0%** / 14.5% | 8.850 | 0.84 |
| plain | pretrained, 100 B/param | GRPO | 1000 | 373 | 119.2 | 5636 | 0.0% / 0.0% | 4.0% / 0.0% | 0.0% / 0.0% | 80.5% / 56.5% | **21.1%** / 14.1% | 9.168 | 0.82 |
| plain | pretrained, 100 B/param | SFT (25% WikiText rows) | 4000 | 49 | 12.6 | 1764 | 55.0% / 0.5% | 38.5% / 0.0% | 39.0% / 0.0% | 79.5% / 56.0% | **53.0%** / 14.1% | 1.995 | 0.84 |
| plain | pretrained, 400 B/param | SFT | 4000 | 47 | 12.6 | 1268 | 73.5% / 2.5% | 47.5% / 0.0% | 57.5% / 0.0% | 80.5% / 57.0% | **64.8%** / 14.9% | 8.359 | 0.85 |
| H-Net | scratch | SFT | 4000 | 339 | 35.5 | 1262 | 100.0% / 0.0% | 52.5% / 0.5% | 97.5% / 0.0% | 79.5% / 56.0% | **82.4%** / 14.1% | 12.094 | 0.74 |
| H-Net | pretrained, 100 B/param | SFT | 4000 | 256 | 29.6 | 1325 | 72.5% / 1.5% | 48.5% / 0.0% | 31.5% / 0.0% | 79.0% / 55.5% | **57.9%** / 14.3% | 8.290 | 0.73 |
| H-Net | pretrained, 100 B/param | SFT → GRPO | 4000 + 300 | 471 | 84.2 | 5069 | 63.5% / 2.0% | 38.5% / 0.0% | 33.0% / 0.0% | 80.5% / 56.5% | **53.9%** / 14.6% | 8.413 | 0.74 |
| H-Net | pretrained, 100 B/param | GRPO | 1000 | 683\* | 141.6 | 5169 | 0.0% / 0.0% | 4.5% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | **1.1%** / 0.0% | 10.247 | 0.73 |
| H-Net | pretrained, 400 B/param | SFT | 4000 | 215 | 25.9 | 1261 | 21.5% / 0.0% | 41.0% / 0.0% | 36.0% / 0.5% | 79.0% / 56.5% | **44.4%** / 14.2% | 7.587 | 0.73 |

\* ran next to a CPU job; its wall time is inflated.

- GRPO alone found a constant per task ("1" for numbers, a stock string that earns similarity credit for word tasks):
  a reward-hacked local optimum, at the always-the-most-common-answer score.
- Mixing 25% WikiText rows into SFT keeps the text model (2.00 bpb instead of 8.9) but costs 20 points.
- The plain model from scratch learns chain_sum (95.5%); the H-Net does not (52.5%): digits of one number fall in one
  patch, so the main network sees a whole number per step and the narrow byte decoder has to do the arithmetic.

## Planning set (H-Net only), exact match on the engine: test / hard

Pretrained on mixed windows (128-1024 bytes). Reads N = the question is read N times (RS between reads) in SFT,
GRPO and eval; decode cost is unchanged, prefill grows with N.

| init | post-training | reads | steps | wall s | GPU kJ | peak GPU MiB | path_star | shortest_path | maze | course_schedule | mean exact | ms / question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| always the most common answer | | | | | | | 0.0% | 14.0% | 47.5% | 51.5% | 28.2% | |
| scratch | SFT | 1 | 3000 | 151 | 23.8 | 2265 | 7.0% / 0.0% | 87.0% / 38.5% | 47.5% / 0.0% | 93.0% / 67.0% | **58.6%** / 26.4% | 3.21 |
| scratch | SFT → GRPO | 1 | 3000 + 300 | 751 | 219.5 | 17858 | 9.0% / 0.0% | 86.0% / 37.5% | 47.5% / 0.0% | 92.0% / 68.5% | **58.6%** / 26.5% | 3.20 |
| scratch | SFT | 2 | 3000 | 221 | 42.7 | 4283 | 7.0% / 0.0% | 83.5% / 39.5% | 47.5% / 0.0% | 97.5% / 57.5% | **58.9%** / 24.2% | 5.94 |
| scratch | SFT → GRPO | 2 | 3000 + 300 | 1455 | 434.0 | 8500 | 7.5% / 0.0% | 84.0% / 41.5% | 47.5% / 0.0% | 91.0% / 56.5% | **57.5%** / 24.5% | 6.13 |
| scratch | SFT | 3 | 3000 | 287 | 62.1 | 6252 | 5.5% / 0.0% | 84.0% / 33.5% | 47.5% / 0.0% | 94.5% / 61.5% | **57.9%** / 23.8% | 9.23 |
| pretrained | SFT | 1 | 3000 | 605 | 63.2 | 2263 | 2.0% / 0.0% | 76.0% / 34.0% | 47.5% / 0.0% | 87.0% / 62.0% | **53.1%** / 24.0% | 3.25 |
| pretrained | SFT → GRPO | 1 | 3000 + 300 | 1190 | 253.8 | 17850 | 3.5% / 0.0% | 77.0% / 33.5% | 47.5% / 0.0% | 87.0% / 62.0% | **53.8%** / 23.9% | 3.22 |
| pretrained | SFT | 2 | 3000 | 913 | 100.7 | 4255 | 4.5% / 0.0% | 74.0% / 29.5% | 47.5% / 0.0% | 87.0% / 62.0% | **53.2%** / 22.9% | 6.19 |
| pretrained | SFT → GRPO | 2 | 3000 + 300 | 2155 | 495.3 | 8500 | 4.5% / 0.0% | 76.5% / 30.5% | 47.5% / 0.0% | 89.0% / 62.0% | **54.4%** / 23.1% | 6.26 |
| pretrained | SFT | 3 | 3000 | 1186 | 139.6 | 6253 | 3.0% / 0.0% | 77.5% / 33.5% | 47.5% / 0.0% | 90.0% / 62.0% | **54.5%** / 23.9% | 9.19 |

Inference-only re-reading (trained with 1 read, evaluated with 2 reads): scratch 58.6% → 58.6% (hard 26.4% → 26.3%),
pretrained 53.1% → 52.9%, at 6.2 ms instead of 3.2 ms per question.

- maze is not learned at all (always "2", the most common answer) and path_star barely (7%, chance is 0 for the full
  path). Neither more reads nor GRPO moves them.
- The first SFT run of each prompt length pays the compile (pretrained rows: 605 s vs 151 s for the same work).
- GRPO's first version did one 256-sample backward; on 2-read prompts (~1.5 KB) that took over 24 GB and spilled to
  host RAM (26 s / step). The backward is now micro-batched (64): 8.5 GB peak, same loss.

## Target set (10 tasks, H-Net), exact match on the engine: test / hard

| init | post-training | steps | wall s | GPU kJ | spell_backward | chain_sum | word_sequence_reversal | letter_counting | word_sorting | family_relationships | path_star | shortest_path | maze | course_schedule | mean exact | ms / question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| always the most common answer | | | | | 0.0% | 2.5% | 0.0% | 68.0% | 0.0% | 25.5% | 0.0% | 14.0% | 49.0% | 52.0% | 21.1% | |
| scratch | SFT | 6000 | 352 | 54.5 | 94.0% / 0.0% | 29.0% / 0.0% | 76.5% / 0.5% | 67.0% / 53.5% | 37.5% / 0.0% | 39.5% / 24.0% | 5.5% / 0.0% | 73.5% / 23.0% | 49.0% / 0.0% | 89.0% / 76.5% | **56.0%** / 17.8% | 1.90 |
| scratch | SFT → GRPO | 6000 + 500 | 1665 | 441.9 | 94.0% / 1.5% | 12.0% / 0.5% | 76.0% / 0.0% | 68.0% / 55.5% | 38.0% / 0.0% | 40.5% / 21.0% | 6.0% / 0.0% | 71.5% / 23.0% | 49.0% / 0.0% | 88.5% / 78.5% | **54.4%** / 18.0% | 1.89 |
| pretrained (mixed windows) | SFT | 6000 | 277 | 46.8 | 0.0% / 0.0% | 20.0% / 0.0% | 14.0% / 0.0% | 68.5% / 57.0% | 0.0% / 0.0% | 57.0% / 33.5% | 3.5% / 0.0% | 68.0% / 28.5% | 49.0% / 0.0% | 88.5% / 63.5% | **36.9%** / 18.2% | 1.94 |

- Same story with 10 tasks: scratch beats pretrained (56% vs 37%), GRPO (500 steps) adds nothing and hurts chain_sum
  (29% → 12%), and the hard split is near chance except course_schedule and letter_counting. Pretraining helps only
  family_relationships (57% vs 40%), the one task that needs English.

## What this round says about the benchmark itself

- Mean exact match mixes tasks the model learned with tasks where it only matches the most common answer (maze,
  letter_counting), and the hard split shows the "learned" ones are size-specific. One seed per point.
- Reasoning Gym's default verifier gives credit when the output merely contains the answer (len(answer) /
  len(output)), which GRPO can exploit; the reward caps it at 0.9.
- The prompts are mostly fixed instructions (path_star: ~400 of 530 bytes), so re-reading spends most of its prefill
  on boilerplate.

Next round (the deep version, done: `examples/21_deep_reasoning.py`, results/deep_reasoning): a few tasks with one difficulty knob each, generated in a minimal byte format with an
exact solver and solution traces; train on sizes 1..n, test on n+1..2n; ceilings first (overfit 10 problems, a wider
model, a param-matched transformer, trace supervision, pass@k before GRPO); each technique (reads, hidden-state loops,
GRPO) compared at matched inference cost with 3 seeds and bootstrap intervals, positive and negative controls,
probes on the recurrent state, engine-vs-torch agreement.

## Reproduce

    uv sync --extra rg
    uv run --extra rg python examples/20_wikitext_reasoning_gym.py run runs/20 --scratch           # 100 B/param, both
    uv run --extra rg python examples/20_wikitext_reasoning_gym.py run runs/20 --bytes-per-param 20 --no-rg
    uv run --extra rg python examples/20_wikitext_reasoning_gym.py run runs/20 --bytes-per-param 400 --no-grpo
    uv run --extra rg python examples/20_wikitext_reasoning_gym.py finetune runs/20/plain_bpp100.pt \
        runs/20/plain_bpp100_mix_rg.pt --text-frac 0.25
    uv run python examples/20_wikitext_reasoning_gym.py table runs/20

The exact command sequences of this round are in `scripts/` (sweep, planning, GRPO re-runs with the micro-batched
backward, target set). Per-run JSON (config with training records and logs, engine export and bench, eval with
samples) is in `easy/`, `plan/` and `target/`.
