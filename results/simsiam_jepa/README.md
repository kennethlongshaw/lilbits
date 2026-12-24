# SimSiam-JEPA pretraining: byte H-Net with a GDN main network (2026-12-23)

Script: `examples/38_simsiam_jepa_hnet.py` (reuses `DynamicChunker`, `cap_patches`, `LocalByteAttention`,
`_gdn_stack` from `lilbits`). Checkpoints (`.pt`) are not committed.

## Model (833,944 deployed params; +41K training-only projector/predictor)
bytes -> embed 64 -> causal sliding-window attention over the last 100 bytes + SwiGLU -> H-Net router (ratio loss,
target 4 bytes/chunk, weight 0.3, gradient-only; cap 16 bytes) -> bidirectional attention over each chunk's bytes
(encoder state + raw embedding), masked mean -> x STE confidence -> 3 GDN blocks (d 128, conv 4), one step per chunk
-> decoder: bytes of chunk c read the GDN output of chunk c-1 (chunk c's vector saw all its own bytes) + encoder
state -> causal sliding-window attention block -> tied head. Causality checked: changing byte t changes no logit
before t.

## SimSiam loss
K=8 anchor chunks per row. Online: predictor(projector(z_i)), z_i = GDN output at chunk i (seen only bytes before Y).
Target: Y = next chunk, encoded ON ITS OWN (own byte attention, own routing, fresh GDN state), same weights,
model.eval() + no_grad, mean over Y's chunks of projector(z). Loss 0.3 * (1 - cos) + 0.1 * variance hinge on the
L2-normalized online projector outputs (the target side has no gradient, so the penalty sits on the online side).

## Run: fineweb-edu, 3,000 steps x 16 x 512 bytes, AdamW 3e-3 cosine, 4 CPU threads, 41 min
| step | test bpb | bytes/chunk |
|---|---|---|
| 500 | 3.306 | 4.01 |
| 1000 | 2.659 | 3.74 |
| 1500 | 2.507 | 3.93 |
| 2000 | 2.415 | 3.94 |
| 2500 | 2.363 | 3.96 |
| 3000 | **2.352** | 3.96 |

Collapse monitors (means over log steps):
| steps | pred-target cos | target spread (1 = isotropic) | target pairwise cos | eff. rank raw target / online |
|---|---|---|---|---|
| 0-500 | 0.25 | 0.90 | 0.17 | 8.5 / 10.7 |
| 500-1000 | 0.49 | 0.81 | 0.34 | 3.6 / 4.1 |
| 1000-2000 | 0.30 | 0.94 | 0.11 | 2.3 / 2.8 |
| 2000-3000 | 0.39 | 0.94 | 0.12 | 2.2 / 2.9 |

- No collapse: normalized targets stay spread over all dims (spread ~0.94, pairwise cos ~0.1). One wobble at
  steps 450-1000 (pairwise cos up to 0.52) recovered on its own.
- No shortcut: pred-target cos stays 0.3-0.5, never near 1.
- Effective rank of the RAW (unnormalized) embeddings is ~2-3: a few directions dominate by norm, not by direction.
  The cosine loss ignores norm, so this is not collapse, but it is the one number to watch. The script now also
  logs rank of the normalized embeddings (`tgt_rank_norm`, `online_rank_norm`) and saves the weights; this run used
  the earlier version, so no checkpoint.
- Not measured: whether JEPA helps or hurts bpb. That needs the same run with `--jepa 0` (not run).

## Run 2: + VICReg covariance term (`--cov 0.1`), same seed and setup, 51 min
Covariance term = sum of squared off-diagonal covariances / d, on the same centered, L2-normalized (x sqrt(d)) online
projector outputs as the variance floor. Checkpoint: `jepa0.3_cov0.1_s0.pt`.

| step | test bpb, run 1 (no cov) | test bpb, run 2 (cov 0.1) |
|---|---|---|
| 500 | 3.306 | 2.985 |
| 1000 | 2.659 | 2.485 |
| 1500 | 2.507 | 2.326 |
| 2000 | 2.415 | 2.236 |
| 2500 | 2.363 | 2.174 |
| 3000 | 2.352 | **2.163** |

Bytes/chunk at the end: 3.96 (run 1) vs 3.70 (run 2).

Collapse monitors, run 2 (means over log steps):
| steps | pred-target cos | target spread | target pairwise cos | eff. rank raw target / online | normalized target / online |
|---|---|---|---|---|---|
| 0-500 | 0.80 | 0.36 | 0.83 | 37 / 57 | 38 / 59 |
| 500-1000 | 0.89 | 0.42 | 0.82 | 50 / 77 | 52 / 82 |
| 1000-2000 | 0.87 | 0.48 | 0.77 | 60 / 81 | 63 / 86 |
| 2000-3000 | 0.88 | 0.48 | 0.76 | 62 / 83 | 66 / 88 |

- Effective rank rose from ~2 to ~66 (target) and ~88 (online) of 128 and kept climbing all run.
- Catch: the embeddings now share a large common direction (pairwise cos ~0.76, spread ~0.48). Both VICReg
  terms act on centered embeddings, so they never penalize the mean. The variation around that mean is dense and
  decorrelated. But pred-target cos ~0.88 is partly inflated by the shared mean, so it says less about prediction
  quality than in run 1.
- Single seed, and no `--jepa 0` control, so the -0.19 bpb is not yet separated from seed noise or from
  JEPA-without-cov hurting run 1.

## Run 3: + batch-mean penalty (`--cov 0.1 --mean 0.1`), same seed and setup, 59 min
Mean term = ||batch mean of the L2-normalized online projector outputs||^2. Checkpoint: `jepa0.3_cov0.1_mean0.1_s0.pt`.

| step | run 1 (no cov) | run 2 (cov 0.1) | run 3 (cov 0.1 + mean 0.1) |
|---|---|---|---|
| 500 | 3.306 | 2.985 | 3.144 |
| 1000 | 2.659 | 2.485 | 2.589 |
| 1500 | 2.507 | 2.326 | 2.409 |
| 2000 | 2.415 | 2.236 | 2.307 |
| 2500 | 2.363 | 2.174 | 2.252 |
| 3000 | 2.352 | **2.163** | 2.239 |

Steps 2000-3000 means:
| | pred-target cos | target spread | target pairwise cos | online ||mean||^2 | eff. rank normalized target / online | bytes/chunk |
|---|---|---|---|---|---|---|
| run 1 | 0.39 | 0.94 | 0.12 | n/a | n/a (raw ~2 / 3) | 3.91 |
| run 2 | 0.88 | 0.48 | 0.76 | n/a | 66 / 88 | 3.68 |
| run 3 | 0.62 | 0.79 | 0.37 | 0.24 | 70 / 101 | 3.72 |

- The mean penalty did what it should: pairwise cos 0.76 -> 0.37, spread 0.48 -> 0.79, rank up a little more.
  Pred-target cos fell from 0.88 to 0.62, so it is a real prediction signal again rather than mostly the shared mean.
- The cone is not gone at weight 0.1 (||mean||^2 still 0.24, pairwise cos 0.37).
- Held-out bpb was 0.08 worse than run 2 at every eval, still 0.11 better than run 1. One seed each, no `--jepa 0`
  control.

## Optuna sweep (2026-12-24)
`benchmarks/tune_simsiam_jepa.py`: TPE (multivariate, 8 startup trials) + median pruner (evals every 250 steps),
4 workers x 1 CPU thread, 24 trials x 1,000 steps, objective held-out bpb. Each added term kept above a floor:
jepa 0.1-1.0, var 0.03-0.5, cov 0.02-0.5, mean 0.02-0.5 (all log scale), Y length 1-3 chunks. Trial 0 was run 3's
config. 14 trials completed, 10 pruned. All trials: `optuna/trials.json`.

Top completed trials (collapse metrics are means over the last 500 steps):
| trial | bpb @1000 | jepa | var | cov | mean | Y chunks | target pairwise cos | pred-target cos | norm. target rank |
|---|---|---|---|---|---|---|---|---|---|
| 7 | **2.744** | 0.40 | 0.078 | 0.33 | 0.089 | 2 | 0.92 | 0.96 | 65 |
| 20 | 2.757 | 0.18 | 0.070 | 0.16 | 0.069 | 2 | 0.85 | 0.91 | 68 |
| 9 | 2.806 | 0.17 | 0.044 | 0.24 | 0.023 | 2 | 0.95 | 0.97 | 59 |
| 13 | 2.827 | 0.43 | 0.048 | 0.32 | 0.065 | 1 | 0.94 | 0.97 | 42 |
| 10 | 2.829 | 0.73 | 0.082 | 0.19 | 0.029 | 3 | 0.97 | 0.97 | 49 |
| 0 (run 3) | 2.888 | 0.30 | 0.10 | 0.10 | 0.10 | 1 | 0.42 | 0.65 | 60 |
| 3 | 2.939 | 0.31 | 0.041 | 0.024 | 0.145 | 2 | **0.08** | 0.27 | **87** |

Pattern: lowest bpb goes with high covariance weight and a low batch-mean weight, i.e. with the cone back
(pairwise cos 0.85-0.97). The best trial without the cone is trial 3 (low cov, high mean). Y = 2 chunks is in 4
of the top 5.

Both re-run at 3,000 steps (1 CPU thread each, same seed; checkpoints `optuna_t7_3000.pt`, `optuna_t3_3000.pt`,
not committed):
| | bpb @3000 | bytes/chunk | target pairwise cos | pred-target cos | online ||mean||^2 | norm. rank target / online |
|---|---|---|---|---|---|---|
| run 2 (cov 0.1) | **2.163** | 3.70 | 0.76 | 0.88 | | 66 / 88 |
| run 3 (cov 0.1, mean 0.1) | 2.239 | 3.74 | 0.37 | 0.62 | 0.24 | 70 / 101 |
| trial 7 (best sweep bpb) | 2.177 | 3.68 | 0.81 | 0.90 | 0.69 | 70 / 82 |
| trial 3 (best cone-free) | 2.265 | 3.79 | **0.06** | 0.26 | **0.01** | **90 / 100** |

- The sweep did not beat the hand-picked configs at 3,000 steps: trial 7 is 0.014 behind run 2, trial 3 is 0.026
  behind run 3. Those gaps are inside the noise seen here: run 3's config scored 2.589 at step 1,000 with 4
  threads and 2.888 as sweep trial 0 with 1 thread, so 1,000-step rankings are noisy.
- The trade-off holds at 3,000 steps: about 0.09 bpb separates the best config with the cone (trial 7) from the best one spread over the full hypersphere
  (trial 3: pairwise cos 0.06, rank 90 of 128, mean gone).
- One seed per config.
