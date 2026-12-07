# Space 10M: one change at a time (overnight 2026-12-07)

Baseline `runs/10m_muon_fast`: space H-Net 10M (enc 1x128 / main 7x320 / dec 3x128 GDN, conv 4, align start, max
patch 16), DeepSeek Muon lr 4e-3, 9,389 steps x 256 KB (2.46 GB), windows 1-16 KB, 5% Hermes FC. Every run below
changes one thing (`run.sh`), same params (~10.3M) and per-byte cost unless noted. Full-test bpb (WikiText-103 test
in 4 KB windows, Hermes FC test). Run-to-run noise (two identical Muon runs): ~0.004 WikiText, ~0.008 Hermes.

| # | change | WikiText | d | Hermes | d | params | inference cost |
|---|---|---|---|---|---|---|---|
| - | baseline | 1.384 | | 0.757 | | 10.32M | 2.47 MMAC / B |
| 7 | patch_pool: + W mean(previous patch's encoder states) at each patch start | **1.338** | **-0.046** | **0.699** | **-0.058** | +16K | ~same (engine: needs the pooled input) |
| 5 | align end: main step on the first space-like byte after a word | **1.356** | **-0.028** | **0.728** | **-0.029** | same | same (engine supports it) |
| 2 | encoder 2 / decoder 2 (was 1 / 3) | **1.361** | **-0.023** | **0.720** | **-0.037** | same | same |
| 10 | warmup 10%, no wd on Muon matrices | 1.381 | -0.003 | 0.749 | -0.008 | same | same |
| 3 | Muon lr 6e-3 | 1.382 | -0.002 | 0.760 | +0.003 | same | same |
| 8 | main 6 x 320, head 80, MLP 1072 | 1.382 | -0.002 | 0.759 | +0.002 | 10.28M | same |
| 9 | max patch 12 | 1.387 | +0.003 | 0.766 | +0.009 | same | +2% patches |
| 4 | main 5 x 384 (wider, shallower) | 1.398 | +0.014 | 0.778 | +0.021 | 10.27M | same |
| 6 | multi-byte prediction, 3 heads (training only) | 1.410 | +0.026 | 0.830 | +0.073 | train only | same |

Three clear wins, each at the same parameter count and inference cost: pooling the previous patch into the main input,
stepping the main network after the word ends, and moving one block from decoder to encoder. Follow-ups
(`followup.sh`): the three stacked, and the same with encoder 3 / decoder 1.

| stack | WikiText | Hermes |
|---|---|---|
| pool + align end + enc 2 / dec 2 (`stack3`) | 1.342 | **0.678** |

Stacked, the three do not add up on WikiText (1.342 vs pool alone 1.338, within noise) but Hermes improves further
(0.678 vs 0.699): pooling and end alignment both give the main network the whole finished word, so they overlap.
| same with encoder 3 / decoder 1 (`stack3_e3d1`) | 1.341 | 0.677 |

Encoder 3 / decoder 1 ties encoder 2 / decoder 2 inside the stack.
| pool + enc 2 / dec 2, align start (`pool_e2d2`) | **1.331** | 0.694 |

Best WikiText overall (-0.053 vs the baseline at equal params and cost): the encoder change adds to pool when end
alignment (which overlaps with pool) is left out. End alignment still helps Hermes (0.678 with it).
