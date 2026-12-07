# Latent thinking in the space H-Net's main network (2026-12-07)

Base: `runs/sweep10m/pool_e2d2.pt` (space 10M + pool + enc 2 / dec 2, Muon pretraining). SFT on direct-answer
episodes (question -> answer, no working, no tools), L0-L2, 1,000 steps, AdamW, same curriculum. Greedy accuracy on
100 test problems per task and level (torch, `examples/22_agent_pipeline.py think`). A thought = one main-network step
whose input is W_think(RMSNorm(its previous output)) + e_think, after the ASSISTANT byte's patch.

| model | effort (cap) | thoughts used | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|---|
| control (never thinks) | - | 0 | 61.8 | 55.2 | 49.0 | 36.5 |
| random K in {0,4,8,16} per batch | off / low / medium / high | 0-16 | 57-59 | 51.5-52.2 | 46.0-46.8 | 34.0-34.3 |
| trace-supervised + halt | off | 0 | 12.5 | 11.5 | 12.2 | 13.5 |
| | low (4) | 3.98 | 44.3 | 30.7 | 15.8 | 18.2 |
| | medium (8) | 7.23 | 68.5 | 48.7 | 31.8 | 28.2 |
| | high (16) | 9.36 | **68.5** | **56.2** | **50.2** | 36.2 |

- Random K: every thought decodes to the answer's first word (a fixed point); no gain, -3 points from the training.
- Trace-supervised (`--trace`): thought k is trained to decode trace word k through the byte decoder (fresh state),
  a halt head to stop after the last word. The answer then depends on the thoughts (off: 12%). At high effort vs the
  control, paired McNemar: L0 +6.7 (55 vs 28 discordant, p = 0.004), L1-L3 ties. Gains: knights L0 31 vs 21, sudoku
  L0 81 vs 64.
- Thought fidelity (exact trace word, 25 test problems per task): knights 75-94% at L0-L2 (but the `ok` verdict
  is usually wrong), course 32-72%, circuit 26-59%, sudoku 11-40%; L3 knights 0% (its 32 cases exceed the 16 cap).
  Examples in `thoughts_examples.txt`.

## Can pretraining alone train thinking? (small test, `pretrain_think_test.py`)

300 more steps from the pool + enc 2 / dec 2 checkpoint (WikiText + prose, 1-4 KB windows, Muon lr 1e-3), K in {0, 4, 8}
thoughts after the middle patch of every window, vs the same 300 steps with none. Held-out WikiText, 48 x 2 KB windows,
bpb of the second half:

| model | K = 0 | K = 4 | K = 8 | consecutive-thought cosine | thoughts decoded |
|---|---|---|---|---|---|
| trained with thoughts | 1.310 | 1.318 | 1.319 | 0.998 | Year, Yes, Yes, Yestern, Yestern, ... |
| control (no thoughts) | **1.284** | 1.310 | 1.321 | 0.573 | 2nd, Y, Ndalk, The, ... |

No: next-byte loss gives thoughts nothing to do. They collapse to one fixed point, more thoughts never help, and
training with them costs 0.026 bpb at K = 0 (and 2.8x the step time). Thinking has to be taught by SFT (trace targets)
and RL.

## GRPO straight from the pretrained model? (`pass_at_k.py`)

The pretrained pool + enc 2 / dec 2 model, one-shot prompt (a solved train problem of the same task, then the test
question), 16 samples at temperature 1, 25 problems per task at L0 and L1: pass@1 = pass@16 = 0 for every task.
Only 8-35% of samples even end their turn; they continue in pretraining styles (Hermes tool calls, prose). GRPO needs
groups with mixed rewards, so from this base it has no signal: SFT (or a format bootstrap) is needed first.
