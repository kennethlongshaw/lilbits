# DeepSeek-V4 Muon vs AdamW on the 10M space H-Net (example 22 pretraining, 2026-12-06)

Same model (`--size 10m`, 10.32M params), data, seed and recipe as `runs/10m_lc_tools` (9,389 steps x 256 KB =
2.46 GB, windows 1 KB -> 16 KB, 5% Hermes FC, lr 4e-3 cosine, RTX 4090, bf16). `--optim muon_ds`: lilbits'
`DeepSeekMuon` (10 hybrid Newton-Schulz steps, update RMS matched to AdamW, so the same lr) on the 91 2D block
matrices (q k v o, SwiGLU, up / down / residual; 10.22M params), fused AdamW on the rest (byte embedding / tied head,
norms, GDN a / b gate rows, decay params, convs).

| optimizer | WikiText 4 KB | WikiText 16 KB | Hermes FC | optimizer state | peak VRAM |
|---|---|---|---|---|---|
| AdamW | 1.411 | 1.403 | 0.825 | 78.8 MiB | 6.8 GiB (200-step ref) |
| Muon | **1.388** | **1.380** | **0.765** | 39.8 MiB | 6.8 GiB (200-step ref) |

Training bpb at equal steps: Muon ahead by 0.054 at step 1,000, 0.025 at 6,750; AdamW reaches Muon's value ~15-25%
later. The full Muon run used the per-matrix loop (~130 ms per optimizer step, 62 min vs 43 min); its quality numbers
are the same as the fast version (identical updates; 200-step check: 1.703 vs 1.700 train bpb).

## Optimizer step cost (`opt_bench.log`, idle 4090, 10M model's parameters)

| optimizer step | ms |
|---|---|
| AdamW fused, all params | 0.33 |
| Muon, per-matrix loop | 87.0 |
| Muon, batched by shape (bmm + `_foreach`) | 11.9 |
| + `torch.compile` Newton-Schulz | 6.4 |
| CUDA graph of the whole step | 4.0 |
| CUDA graph + compiled Newton-Schulz (`--fast` default) | 3.2 |

The per-matrix loop was launch bound (~1,400 kernels per step, CPU time = wall time). What is left is the
Newton-Schulz math itself: 162 GFLOP per step (~4% of the ~3.9 TFLOP of a 256 KB training step). In training (200
steps each, same code): optimizer step 3.2 vs 1.0 ms, steady-state step 0.334 vs 0.324 s (+3%), train bpb at step 200
1.700 vs 2.145, GPU energy 22.1 vs 20.9 kJ (both including compile).

## Full run with the fast Muon (`runs/10m_muon_fast`)

Same recipe, `--fast` Muon (batched + CUDA graph + compiled Newton-Schulz): WikiText 1.384, Hermes 0.757 (the slow-loop
run: 1.388 / 0.765; the gap between the two is bf16 / seed-order noise, the math is the same). Wall 42.7 min vs AdamW
43.0 min, GPU energy 872 vs 876 kJ: Muon's quality gain comes at no measurable training cost.
