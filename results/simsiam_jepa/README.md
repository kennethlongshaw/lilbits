# SimSiam-JEPA pretraining: byte H-Net with a GDN main network (2026-12-23)

Script: `examples/37_simsiam_jepa_hnet.py` (reuses `DynamicChunker`, `cap_patches`, `LocalByteAttention`,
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
