# Example 22: a micro tool-using agent, trained end to end like a modern LLM agent

`examples/22_agent_pipeline.py`, 2026-12-01. One RTX 4090 trains it in ~47 min; it runs on the Rust W8A8 engine on
one CPU core in a few MiB (H-Net, 0.74M params, 874 KB bundle, 77 KB state). Plan:
[Micro LLM agent pipeline: plan](https://claude.ai/artifact/Tuw1cGrnPXeiXpZQwW3Uk1). Single seed.

**Verdict: the pipeline works end to end, and GRPO is the stage that makes the agent useful.** Stage 4 lifts
accuracy from below guessing (27 / 22 / 20 / 7%) to above it (38 / 32 / 32 / 33%), significant at every level
(McNemar p ≤ 6e-8), and cuts tool calls from 4.9 to 1.0 per episode. The real skill gain is narrow:
circuit_logic (77-81% vs a 53-59% guessing baseline, at every level including the never-trained L3) and easy
course_schedule (74% vs 50%). knights_knaves and mini_sudoku stay at ~0% because the model never gets them right
even once in 16 tries, so GRPO has nothing to reinforce.

## The shared world

Every stage reads `lilbits.agent_world`: four Reasoning Gym logic tasks (knights_knaves, circuit_logic, mini_sudoku,
course_schedule) at four difficulty levels (L3 never trained on), separate generator seeds for prose / train /
test, a `check` tool that verifies a witness (roles, a filled grid, a course order or cycle, circuit term values)
and never the final answer, and a byte chat format (user 0x01, assistant 0x02, tool call 0x03, tool result 0x04,
end of turn 0x05).

## Current design: stage 3 split into 3a and 3b (runs/22v2, 2026-12-01)

Stage 3a teaches instructions and general tools (`count`, `calc`, `line`); stage 3b is SFT on the explicit task
tool (`check`), with 20% of 3a replayed; every tool call is `<tool> <args>`. Stages 1-2 are the runs below.

| stage | wall min | GPU kJ | peak VRAM GB | result |
|---|---|---|---|---|
| 1 pretrain | 12.4 | 72 | 1.4 | bpb WikiText 2.01, world prose 0.27 |
| 2 mid-train (long context) | 11.0 | 62 | 2.2 | bpb at 4-8 KB: WikiText 1.89, world prose 0.15 |
| 3a instruct + general tools | 4.6 | 50 | 6.6 | answers 0 / 0 / 0 / 0%, instructions 68 / 46 / 49 / 19%, general tools 72 / 77 / 69 / 66% |
| 3b check-tool SFT | 4.9 | 53 | 6.6 | answers 28 / 19 / 14 / 4%, instructions 59 / 37 / 46 / 17%, general tools 76 / 70 / 66 / 43%, 1.6 calls, 7.8 ms |
| 4 GRPO | 17.9 | 177 | 7.0 | answers **39 / 33 / 30 / 32%**, instructions 46 / 35 / 42 / 15%, general tools 68 / 66 / 66 / 46%, 1.2 calls, 7.3 ms |
| always the most common answer | | | | answers 27 / 29 / 27 / 30% |

Stage 4 vs 3b (McNemar exact, same problems): L0 20 vs 66, p = 7e-7; L1 27 vs 81, p = 2e-7; L2 9 vs 72, p = 2e-13;
L3 2 vs 111, p = 1e-30. Per task after GRPO: circuit_logic 75 / 81 / 78 / 72% (guessing 53-59%), course_schedule
82 / 50 / 41 / 54% (guessing 50-54%), knights_knaves and mini_sudoku 0%. The split costs ~1 point of answer accuracy
against the single stage 3 below (within noise) and adds measured general-tool use (66-77% right at L0-L2 after 3a).
GRPO trades some instruction following (68 → 46% at L0) and general-tool accuracy for task accuracy.

## Growing the model before GRPO (2026-12-01)

The H-Net's main network (once per patch) doubled from 4 to 8 GDN blocks after stage 3b, a new block after each old
one (`grow`), then GRPO. Engine A/B on the same 400 problems per level, task-mean exact match L0 / L1 / L2 / L3:

| model before GRPO | GRPO steps | answers | ms / episode | bundle |
|---|---|---|---|---|
| 0.74M (no growth) | 200 | 39.2 / 32.8 / 29.8 / 31.8% | 7.3 | 874 KB |
| 0.74M (no growth), control | 400 | 38.2 / 31.0 / 29.0 / 29.0% | 6.9 | 874 KB |
| grown, near-identity (new outputs = init × 0.01) | 200 | 38.8 / 34.0 / 31.5 / 32.0% | 9.0 | 1,423 KB |
| **grown, new outputs = random sign × U(0.05, 0.10)** | 400 | **42.2 / 35.5 / 29.2 / 33.5%** | 8.8 | 1,423 KB |
| grown, duplicated trained blocks | 400 | 41.2 / 34.5 / 30.5 / 26.2% | 9.5 | 1,423 KB |

- More GRPO steps alone do nothing for the 0.74M model (200 vs 400 steps).
- Noise-grown beats the same-steps control at L0 (+4.0, McNemar p = 0.014) and L3 (+4.5, p = 0.002); L1 +4.5
  (p = 0.10). The gain is circuit_logic at the hard levels (85% vs 68% at L3) and course_schedule at L0 (91% vs 75%).
- Duplicating blocks moved logits by up to 12.4 at insertion and ended no better than the control (all p >= 0.2),
  and worse than noise-grown at L3 (26.2 vs 33.5%, p = 0.006). Near-identity growth (logits moved 0.05) changed
  nothing at 200 steps.
- Cost of growth: +25-35% CPU per episode, +63% bundle. knights_knaves and mini_sudoku stay at 0% in every variant.

### Other ways to expand (E1-E4, 2026-12-01)

Same pipeline and engine A/B, GRPO 400 steps, task mean L0 / L1 / L2 / L3 (course_schedule per level in brackets):

| variant | answers | course_schedule | ms / episode | vs run 2 (noise-grown above) |
|---|---|---|---|---|
| control, no growth | 38.2 / 31.0 / 29.0 / 29.0% | 75 / 48 / 49 / 48 | 6.9 | |
| run 2: grow depth before GRPO, noise init | **42.2 / 35.5 / 29.2 / 33.5%** | 91 / 61 / 37 / 49 | 8.8 | |
| E1: grow depth after stage 2 (then 3a, 3b, GRPO) | 41.8 / 35.2 / 33.2 / 32.5% | 85 / 62 / 51 / 46 | 9.4 | tie at every level |
| E2: shrink and perturb, no growth (x 0.8 + 0.1 x fresh init) | 17.2 / 17.0 / 9.2 / 6.8% | 0 / 0 / 0 / 0 | 6.5 | far worse (p < 1e-11 vs control) |
| E2b: grown, old weights x 0.9 + 0.01 x fresh init | 36.2 / 24.5 / 21.5 / 21.5% | 72 / 17 / 6 / 1 | 8.7 | worse at every level, p <= 1e-4 |
| E3: grown, train only the new blocks | 36.0 / 31.8 / 30.8 / 30.2% | 72 / 46 / 45 / 50 | 9.6 | worse at L0 (p = 1e-4) and L3 (p = 0.03) |
| E4: widen main MLP 256 -> 512 (Net2Wider + 1% noise, 1.03M params) | 40.5 / 33.0 / 23.8 / 24.5% | 85 / 51 / 20 / 11 | 7.5 | worse at every level, p <= 0.04 |

- Depth growth with noise init is the only expansion that beats the control; when it happens (after stage 2 or
  right before GRPO) does not matter after RL, but growing after stage 2 already lifts 3b from 28 / 19 / 14 / 4% to
  33 / 30 / 26 / 22%.
- Shrink and perturb does not suit this model: GDN q.k products, gates and SwiGLU gate x up multiply weights, so
  scaling every matrix moves the output far (max logit change 14 at x 0.9, 20 at x 0.8 with no noise, 40 at the
  paper's x 0.4; the noise barely matters). Both settings cost course_schedule above L0.
- Freezing the old blocks (LLaMA Pro) learns slower (train accuracy still rising at step 400) and ends at the control.
- Width growth is cheaper at runtime (+8% per episode vs +28% for depth) but loses the hard course levels.
- circuit_logic is stable across all variants (68-87%); course_schedule at L1-L3 is what moves, so single-seed
  differences there carry the most noise.

## First design (single stage 3)

| stage | wall min | GPU kJ | peak VRAM GB | result |
|---|---|---|---|---|
| 1 pretrain: 80% WikiText-103 + 20% world prose, windows 128 B-1 KB | 12.4 | 72 | 1.4 | bpb WikiText 2.01, world prose 0.27 |
| 2 mid-train: long and variable context, windows 512 B-4 KB | 11.0 | 62 | 2.2 | bpb at 4-8 KB: WikiText 1.89, world prose 0.15 |
| 3 instruct + tool-call SFT | 7.1 | 77 | 6.6 | answers 27 / 22 / 20 / 7%, instructions 61 / 38 / 49 / 20% |
| 4 GRPO, engine rollouts with the real tool | 16.5 | 165 | 7.0 | answers 38 / 32 / 32 / 33%, 1.0 calls, 6.8 ms / episode |
| always the most common answer | | | | answers 27 / 29 / 27 / 30% |

Answers: task mean of exact correctness (Reasoning Gym verifier) at L0 / L1 / L2 / L3 over 400 test problems per
level, greedy episodes on the engine (W8A8, one pinned core) with the tool executed between turns.

Per task, stage 3 → stage 4 (most-common-answer baseline in brackets):

| task | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| circuit_logic | 71 → 77 (53) | 81 → 81 (57) | 80 → 80 (53) | 20 → **77** (59) |
| course_schedule | 36 → **74** (50) | 6 → 47 (54) | 1 → 48 (51) | 9 → 54 (54) |
| knights_knaves | 0 → 0 (1) | 0 → 0 (1) | 0 → 0 (1) | 0 → 0 (1) |
| mini_sudoku | 1 → 2 (3) | 1 → 1 (4) | 1 → 0 (4) | 0 → 0 (4) |

Stage 4 against stage 3 on the same problems (McNemar exact): L0 13 vs 58 problems right for only one, p = 6e-8;
L1 6 vs 47, p = 6e-9; L2 1 vs 47, p = 3e-13; L3 0 vs 102, p = 4e-31.

## What each stage showed

- **Stage 1.** World prose is learned almost exactly (0.27 bpb on held-out setups, L3 included); the 20% share
  costs ~0.05 bpb on general English.
- **Stage 2.** ~0.035 bpb better at every position out to 8 KB, slightly more past 2 KB. The recurrent model was
  already flat to 8 KB after stage 1, so most of this is more training.
- **Stage 3.** Teaches the protocol: valid episodes 95%, instruction following 61% at L0, tool feedback used on
  circuits (recovers after `n broken` 72-82% of the time). It breaks the 2-call budget (4.9 calls per episode,
  because training never showed a "no calls left" reply), and knights tool calls rarely parse (18%): the model
  cannot copy the names out of the prompt.
- **Stage 4.** Engine rollouts make GRPO cheap: 2,112 sampled episodes per step on 16 cores in ~1.6 s, 324 s of the
  989 s run. It fixes answering and the call budget, and finds real gains where stage 3's pass@16 showed room
  (circuits, course). Instruction following drops 61 → 40% at L0: RL trained only on tool episodes.

## Earlier designs (kept for the record)

- Stage 2 as worked-solution training, and stage 3 as worked-solution chat SFT: both did worse from the pretrained
  model than from scratch (stage 3: 12% vs 43% at L0). The from-scratch worked-solution SFT reached pass@16 90% at
  L0. Kenneth redefined the stages as above (stage 2 = long context, stage 3 = instruct + tool calls).

## Caveats and next

- One seed; per-task cells are 100 problems.
- Not yet tested: a skip control for stages 1-2 under the current stage 3 design.
- Next targets: knights (name copying breaks its tool calls), sudoku (no successful samples), instruct episodes
  mixed into GRPO against forgetting, the 2-call budget taught in stage 3.

## Reproduce

    uv sync --extra rg
    uv run --extra rg python examples/22_agent_pipeline.py pipeline runs/22      # stages 1-4 + summary, ~47 min
    uv run --extra rg python examples/22_agent_pipeline.py compare runs/22/s3.pt runs/22/s4.pt

Per-stage logs and engine evals are in this folder.
