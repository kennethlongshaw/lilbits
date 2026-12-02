# Causal Grassmann mixing vs attention (2026-12-02, FineWeb-Edu bytes)

`examples/20_grassmann_lm.py`, mixer in `src/lilbits/mixers/grassmann.py`, models in `src/lilbits/models/grassmann_lm.py`,
tests in `tests/test_grassmann.py`. Paper: Zhang Chong, *Attention Is Not What You Need: Grassmann Flows as an
Attention-Free Alternative for Sequence Modeling*, arXiv:2512.19428.

**Verdict.** The block as the paper writes it is far behind attention on byte LM (2.68 vs 1.97 bpb at matched
params). One change, a separate Plücker projection per offset at the same parameter count, closes almost all of the
gap: **1.995 vs 1.969 bpb (+1.3%)**. It also has a fixed 4 KB decode state and flat prefill speed as context grows.
Plain GDN at a smaller size is still better per parameter: d96 x 8 at 0.99M gets 1.955 (`results/flagship`).

## The block, and the two fixes to the paper

Per layer: z_t = W_red h_t (rank r). For each offset D in {1, 2, 4, 8, 12, 16}, the plane span(z_{t-D}, z_t) is
encoded by its Plücker coordinates p_ij = z_{t-D,i} z_{t,j} - z_{t-D,j} z_{t,i} and L2-normalized. The vectors are
averaged over the valid offsets and projected to d. The result is fused by a gate, alpha h_t + (1 - alpha) g_t.
Then LN, a GELU FFN of width 4d, and LN (the paper's post-LN layer).

1. **Causality.** The paper pairs z_t with z_{t+D}, a position to the right, and still calls the layer causal. For
   next-token LM that reads the future. Here every pair looks back, (z_{t-D}, z_t). Tests:
   `test_paper_future_pairing_leaks` shows the paper's pairing changes outputs before a perturbed byte.
   `test_lm_is_causal` and `test_grassmann_gradient_never_reaches_the_future` show the backward pairing does not:
   d logit_t / d input_s is exactly 0 for s > t. The receptive field is exactly layers x max offset
   (`test_receptive_field_is_offsets_times_layers`): 96 bytes for 6 layers.
2. **Shared projection = a bag of past vectors.** With the paper's single W_plu shared across offsets, and pairs
   that all share z_t, the layer computes W_plu p(u_t, z_t) with u_t = sum_D c_D z_{t-D}. That is one weighted sum
   of the past vectors, so the layer cannot tell which offset contributed what. Giving each offset its own W_plu
   (`--per-offset`, not in the paper) at rank 10 keeps the parameter count matched (1.27M vs 1.26M) and fixes it.

The same identity gives a fast exact implementation (`GrassmannMixer.fused`). The norms come from Lagrange's identity
|p(u, v)|^2 = |u|^2 |v|^2 - (u.v)^2, and W_plu p(u, z) is the bilinear form u^T A z with A the antisymmetric
expansion of W_plu. No Plücker vector is materialized. The explicit path is kept as `reference=True`, and the test
checks both paths agree to float64 precision. Training is 4 to 5x faster per step than the explicit path (r22: 0.41 vs 1.65 s, r32: 0.64 vs 3.29 s).

## Quality (20 bytes / param, batch 16 x 256, AdamW lr 2e-3, warmup 5% + cosine, one seed)

All models are d128 x 6 layers with learned positions, a tied byte head and the paper's post-LN backbone.
Held-out bpb: 64 x 8 x 256 bytes of the FineWeb-Edu test split.

| model | params | held-out bpb | train s / step, 1 thread |
|---|---|---|---|
| attention, 4 heads | 1.26M | **1.969** | 0.52 |
| Grassmann r10, per-offset W (this repo's fix) | 1.27M | 1.995 | 0.48 |
| Grassmann r32 (the paper's setting) | 1.46M | 2.616 | 0.61 |
| Grassmann r22 (paper block, matched params) | 1.25M | 2.678 | 0.47 |
| reference: no mixing at all (bigram), 1,250 steps | 1.25M | 3.64 | |
| reference: plain GDN d96 x 8, flagship recipe | 0.99M | 1.955 | |

The per-offset run's step time comes from its 1,250-step run on one thread. The machine restarted near the end
of its one-thread 20 bytes/param run, so the final run used 4 threads (0.16 s/step).

**Ablations at 1,250 steps (~4 bytes / param, same lr).** Only per-offset projections help.

| variant (Grassmann unless stated) | held-out bpb |
|---|---|
| r10, per-offset W | **2.313** |
| attention, lr 1e-3 (at lr 2e-3 with the short warmup, post-LN attention stalled at 4.58) | 2.868 |
| r22, paper block | 3.158 |
| r22, pre-norm residual layers | 3.225 |
| r22, offsets {1, 2, 4, 8, 16, 32, 64} (a 384-byte receptive field) | 3.240 |

Wider offsets do not help with the shared projection: the bag just gets bigger.

## CPU speed (1 thread, batch 1, eager PyTorch, untrained weights; one training job was running on another core)

| | attention | Grassmann r22 | Grassmann r32 | Grassmann r10 per-offset |
|---|---|---|---|---|
| prefill B/s at 256 / 1024 / 4096 | 23.2K / 18.0K / **9.6K** | 18.4K / 23.2K / 25.3K | 12.8K / 25.7K / 26.3K | **24.9K / 29.1K / 33.6K** |
| decode ms/B after 256 / 1024 / 4096 | **1.41** / 2.79 / 7.29 | 2.00 / 1.47 / 1.67 | 2.09 / 1.84 / 2.37 | 1.59 / **1.57 / 1.59** |
| inference state after 4096 bytes | 25 MB K/V (grows 6 KB/byte) | 8.4 KB | 12.3 KB | **3.8 KB** (fixed) |

Grassmann cost does not depend on context length, while attention's prefill and decode cost grows with it. At
256 bytes they are about even. These are eager-PyTorch numbers dominated by per-op overhead at batch 1, so they are
not comparable to the Rust engine's 76K B/s decode for the flagship. Small differences (r22 vs r32 at 256) are noise.

## Caveats

- One seed, no lr sweep for either mixer. Post-LN attention is sensitive to warmup (the short run at lr 2e-3 stalled).
- The Grassmann receptive field is 96 bytes (about 15 words) and attention sees the whole 256-byte window. The
  per-offset model is within 1.3% anyway, so most of what attention buys at this scale is local.
- Learned absolute positions (as in the paper) cap trained context at 256. The Grassmann mixer itself needs no
  positions, because the offsets carry order. A no-position variant would generalize to any length.

## Reproduce

    uv run python examples/20_grassmann_lm.py train runs/grass/attn.pt --arch attention
    uv run python examples/20_grassmann_lm.py train runs/grass/g22.pt --arch grassmann --rank 22
    uv run python examples/20_grassmann_lm.py train runs/grass/g10_per.pt --arch grassmann --rank 10 --per-offset
    uv run python examples/20_grassmann_lm.py speed --arch grassmann --rank 10 --per-offset --out runs/grass/speed.jsonl
    uv run python examples/20_grassmann_lm.py table runs/grass/*.pt

Raw results: `runs.json` (every run, with loss curves) and `speed.jsonl`.

## Over byte patches: Grassmann as the space H-Net's main network (2026-12-02)

`examples/flagship_edge_lm.py train ... --arch hnet --main-mixer grassmann [--main-rank R] [--main-shared]` swaps
the H-Net's main GDN stack for pre-norm Grassmann blocks (`models/space_hnet.py`, `GrassmannBlock`). The main network
steps once per word (5.9 bytes / patch), so offset 16 reaches about 16 words back. The flagship H-Net recipe was used:
enc 1x64, main 4x96, dec 3x64, conv 4, FineWeb-Edu, 20 bytes / param, one seed.

| main network | params | held-out bpb | train s / step |
|---|---|---|---|
| GDN (the flagship H-Net; reproduces its 2.1239) | 0.74M | 2.1239 | 0.52 |
| Grassmann r22, shared projection (paper) | 0.72M | 2.1249 | 0.52 |
| no token mixing at all (control: the main network is a per-word SwiGLU) | 0.73M | 2.1263 | 0.42 |
| Grassmann r10, per-offset projections | 0.73M | 2.1314 | 0.51 |

**All four tie, the control included.** At this size and data budget, the main network's mixing across words adds
nothing measurable. The per-byte GDN encoder and decoder carry the context, and the main network works as a per-word
MLP. So this setup cannot rank GDN against Grassmann. It also means the flagship H-Net could drop its main-network
mixer for free (fewer params and state), or that its main network needs more data or width before mixing pays off.

Eager speed (1 thread, untrained): Grassmann main prefill 19.4K / 28.8K / 26.3K B/s at 256 / 1024 / 4096 against
GDN's 17.2K / 23.3K / 23.6K. Streaming decode (conv 1) takes 1.27 vs 1.35 ms/B, because the per-byte encoder and
decoder dominate it. The main state is 2.5 KB (r10) or 5.6 KB (r22) against 37 KB.
