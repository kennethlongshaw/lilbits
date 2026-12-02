# Looped MoE + FiLM hypernetwork (example 20)

Question: GLM-style looping saves memory by spending more compute, and MoE saves compute without saving memory.
Does a looped MoE, made "easy to train" with the usual stabilizers plus a FiLM hypernetwork that makes each loop
act like a different layer, beat plain MoE, dense looped and dense models at the same stored params?

**Short answer: no, not at this scale.** At ~610K params and 20 bytes/param on FineWeb-Edu and Wiki40B bytes,
**the plain dense GDN stack is best on both corpora** (2.085 bpb on fineweb, mean of 2 seeds; 2.109 on wiki40b). The
best looped MoEs (unstabilized 2.115, best recipe variant 2.121, means of 2 seeds) are 0.03-0.04 bpb behind dense
and within seed noise of plain MoE (2.122).
**The hypernetwork learned nothing usable:** switching it off at test time changes bpb by < 0.001 in every run, and
|s| stayed at ~0.02-0.04 (never near its ±0.5 bound). **The stabilizer recipe made the loops converge:** 97% of
expert picks repeat from loop 2 to loop 3 and the residual stream stops changing after loop 2, so extra loops add
~nothing past loop 2. The unstabilized looped MoE keeps routing differently per loop and ties the best recipe
variant, but only works at its trained depth. Staged training cost 0.02-0.04 bpb against training everything at once.

## Setup

`examples/20_looped_moe_hyper.py`, model in `src/lilbits/models/looped_moe.py`, tests in `tests/test_looped_moe.py`.

All models are byte-level (vocab 256, tied embedding), width 96, GDN token mixer (4 heads, no short conv, so the
recurrent state is the whole decode memory), unique first and last GDN + SwiGLU(256) blocks. They differ only in the
middle:

| model | middle | params | trained loops |
|---|---|---|---|
| `lmoe_h` | **full recipe**: 1 shared GDN + MoE block (8 experts × SwiGLU 128, top-2), loop embedding in the router, per-loop aux-loss-free bias balancing, FP32 router + z-loss 1e-3, loop-boundary RMSNorm + input re-injection, sandwich norms, FiLM hypernetwork `W = U·diag(1 + s_t)·V` on every expert (`s = 0.5·tanh(H2 silu(H1 x + h_loop[l]))`, H2 zero-init, 0.2× lr, 7K params); staged: A (0-30%) 1 loop, B (30-65%) random 1-4 loops with backprop through the last 2, C (65-100%) hypernetwork on, base frozen for the first 10% of all steps | 618K | 1-4 |
| `lmoe` | `lmoe_h` without the hypernetwork (stages A, B, B) | 611K | 1-4 |
| `lmoe_cold` | `lmoe_h` with no stages: random loops, truncated backprop and hypernetwork from step 0 | 618K | 1-4 |
| `lmoe_h_lr1` | `lmoe_h` with the hypernetwork at 1× lr and no freeze (ablation) | 618K | 1-4 |
| `lmoe_naive` | looped MoE without stabilizers: fixed 4 loops, full backprop, no boundary norm / re-injection / sandwich norms, no hypernetwork | 610K | 4 |
| `moe` | plain MoE: 2 unique GDN + MoE blocks (3 experts each, matched params as closely as whole experts allow) | 584K | - |
| `dloop` | dense looped: 1 shared GDN + SwiGLU(1008) block, `lmoe`'s recipe and stages | 619K | 1-4 |
| `dloop_h` | `dloop` + the hypernetwork (on the 1008 hidden units) | 656K | 1-4 |
| `dense` | 3 more GDN + SwiGLU(256) blocks (5 in all) | 630K | - |

- Training: **20 bytes per parameter** of `lmoe_h` (12.4 MB = 3018 steps × 8 × 512 bytes, 0.12 epochs of the 100 MB
  train split) for every model, AdamW (0.9, 0.95), lr 3e-3, wd 0.01, 5% warmup + cosine to 10%, grad clip 1.0,
  one CPU thread per run, 4 runs in parallel on a 4-vCPU Xeon (2.1 GHz). Seed 0 unless noted.
- Held-out bpb: 16 × 8 windows of 512 bytes from the 5 MB test split. Looped models are scored at 4 loops (their
  max trained depth) and also at 1, 2, 3, 6.
- Decode: batch 1, 1 thread, PyTorch eager, 128 greedy bytes after a 512-byte prompt, prefill excluded, median of 3
  separate processes.
- Monitoring on a held-out batch (every 10% of training, and at test): residual RMS after each loop, expert share per
  loop, routing overlap between consecutive loops (share of a token's top-2 experts that repeat; chance is 0.25),
  |s| and the share of |s| > 0.45 (tanh saturation).

## Results

### Quality

| model | params | fineweb_edu bpb | wiki40b bpb | fineweb bpb at 1 / 2 / 4 / 6 loops |
|---|---|---|---|---|
| **dense** | 630K | **2.086** (seed 1: 2.084) | **2.109** | - |
| lmoe_naive | 610K | 2.119 (seed 1: 2.111) | - | 3.462 / 2.391 / 2.119 / 2.201 |
| lmoe_cold | 618K | 2.119 (seed 1: 2.123) | - | 2.130 / 2.117 / 2.119 / 2.120 |
| moe | 584K | 2.130 (seed 1: 2.113) | 2.128 | - |
| lmoe | 611K | 2.136 | 2.156 | 2.149 / 2.134 / 2.136 / 2.138 |
| dloop | 619K | 2.141 | 2.158 | 2.155 / 2.138 / 2.141 / 2.144 |
| lmoe_h_lr1 | 618K | 2.145 | - | 2.162 / 2.144 / 2.145 / 2.148 |
| lmoe_h | 618K | 2.160 | 2.191 | 2.175 / 2.158 / 2.160 / 2.161 |
| dloop_h | 656K | 2.160 | - | 2.173 / 2.157 / 2.160 / 2.163 |

Seed noise: the two seeds of `moe` differ by 0.017 bpb, the others by ≤ 0.008. Differences under ~0.02 are not
meaningful; dense's lead (0.03-0.05 over every MoE / looped model, on both corpora and both seeds) is.

### Hypernetwork

| run | bpb | bpb with the hypernetwork off at test | mean \|s\| per loop | share \|s\| > 0.45 |
|---|---|---|---|---|
| lmoe_h (fineweb) | 2.1595 | 2.1597 | 0.023, 0.018, 0.024, 0.017 | 0 |
| lmoe_h_lr1 (fineweb) | 2.1453 | 2.1454 | 0.018, 0.017, 0.015, 0.015 | 0 |
| lmoe_cold (fineweb) | 2.1192 | 2.1191 | 0.030, 0.033, 0.030, 0.028 | 0 |
| dloop_h (fineweb) | 2.1599 | 2.1602 | 0.038, 0.041, 0.043, 0.037 | 0 |
| lmoe_h (wiki40b) | 2.1913 | 2.1917 | 0.029, 0.023, 0.030, 0.022 | 0 |

The no-op start worked as designed: the hypernetwork never destabilized anything, and never saturated its bound.
But it also never mattered. It scaled expert hidden units by only ±2-4%, and removing it costs < 0.0005 bpb. The
lmoe_h vs lmoe gap (0.024 on fineweb, 0.035 on wiki40b) therefore comes from training, most likely stage C's frozen
base (300 steps with base lr 0), not from the hypernetwork at inference; with no freeze and full lr (`lmoe_h_lr1`)
the gap is 0.009, within noise.

### Do the loops do different work?

| model (fineweb) | routing overlap loop 1→2, 2→3, 3→4 | residual RMS after loops 1-4 | expert share per loop, max / min |
|---|---|---|---|
| lmoe | 0.89, 0.97, 0.98 | 2.26, 3.10, 3.06, 3.09 | 0.13 / 0.12 |
| lmoe_h | 0.89, 0.97, 0.98 | 2.33, 3.18, 3.13, 3.17 | 0.14 / 0.12 |
| lmoe_cold | 0.92, 0.98, 0.98 | 2.87, 3.67, 3.64, 3.68 | 0.14 / 0.12 |
| lmoe_naive | 0.64, 0.85, 0.89 | 2.85, 3.75, 4.61, 5.42 | 0.13 / 0.11 |

- **Balancing works.** With per-loop aux-loss-free biases, every loop spreads tokens evenly (each expert gets 11-14%
  of slots, ideal 12.5%) in every looped MoE. No per-loop collapse.
- **Routing per loop does not.** With the boundary norm + re-injection, the block settles to a near fixed point after
  loop 2: the residual stops changing and the same experts are picked again (overlap 0.97-0.98, chance 0.25). That
  is the "looping adds nothing" warning from the monitoring list, and the bpb curve agrees: 1 → 2 loops gains
  0.013-0.017, and 2 → 4 or 6 loops gains nothing. The loop embedding in the router is not enough to push loops apart,
  and neither is the hypernetwork.
- The naive loop keeps changing the state (residual RMS grows by ~0.8 per loop) and keeps routing differently
  (overlap 0.64-0.89), and its 4 loops are each worth something. But it has no early exit (3.46 bpb at 1 loop) and
  over-runs badly past its trained depth (2.20 at 6). Its quality ties the best recipe model, at 1.4× the train time
  per step (full backprop through 4 loops).

### Size, compute and CPU speed (fineweb checkpoints)

| model | params | fp16 / int8 weights | weights read per byte | train s/step | decode ms/byte at 1 / 2 / 4 loops | prefill bytes/s at max loops |
|---|---|---|---|---|---|---|
| dense | 630K | 1.26 MB / 0.63 MB | 630K | 1.05 | 2.60 | 12.5K |
| moe | 584K | 1.17 MB / 0.58 MB | 510K | 0.93 | 3.35 | 12.6K |
| lmoe | 611K | 1.22 MB / 0.61 MB | 389K / 510K / 754K | 0.94 | 2.77 / 3.77 / 6.28 | 8.9K |
| lmoe_h | 618K | 1.24 MB / 0.62 MB | 396K / 525K / 783K | 0.91 | 2.54 / 3.79 / 6.00 | 7.8K |
| lmoe_naive | 610K | 1.22 MB / 0.61 MB | 754K (always 4 loops) | 1.33 | (5.74 at its 4 loops) | 7.9K |
| dloop | 619K | 1.24 MB / 0.62 MB | 618K / 970K / 1673K | 0.93 | 1.91 / 2.95 / 4.71 | 7.9K |

- **Memory:** every model stores the same ~0.6 MB of int8 weights, which is what the comparison fixes. Looping
  stores one middle block, so the looped MoE has 8 experts where the plain MoE has 2 × 3; that extra expert
  capacity did not turn into quality here.
- **Compute:** looped MoE at 4 loops reads 754K weights per byte, 1.2× dense and 1.5× plain MoE; dense looped reads
  2.7× dense. GDN's state is fixed-size, so each loop adds a fixed 4 × 24 × 24 × 4 B state (9 KB) per loop instead of
  a growing KV cache; with attention the per-loop KV cost from the original question would apply.
- **CPU speed:** decode is PyTorch eager, dominated by per-op dispatch (MoE routing, gather and scatter are many
  small ops), so ordering is meaningful and absolute numbers are not. At the loop count that gives its best bpb
  (2-4), looped MoE decodes 1.4-2.4× slower than dense, and plain MoE is slower than dense despite reading fewer
  weights. None of these models is in the Rust engine.

## What this means

- **At 600K params and 20 bytes/param, the parameter budget is better spent on unique dense layers.** That matches
  examples 15 and 17: looping never beat a plain GDN stack at matched params here. MoE did not help either: with
  experts of 37K params, the same active FFN width per token as dense and one GDN mixer fewer, the added expert
  capacity bought less than dense's extra layer. The claims for looped MoE (SMELT, GLM-style looping) are at 100M-100B params, where knowledge capacity, not
  depth, is the binding constraint. This result says nothing about that regime; it says don't use this design for a
  sub-1 MB edge model.
- **The stabilizer recipe is too stabilizing for 1-4 loops.** Boundary norm + re-injection + random depth turns the
  loop into a fixed-point iteration, which buys test-time depth flexibility (no collapse at 6 loops) at the cost of
  each loop doing less. If looped MoE is revisited, the first things to try are dropping the boundary norm (keep
  re-injection), a per-loop learned scale on the re-injected input, or an explicit loss term that penalizes routing
  overlap, then watching the overlap metric.
- **FiLM modulation is safe and cheap but did nothing here.** It never destabilized training (the zero-init and the
  tanh bound did their jobs), but it learned only ±2-4% scales. A larger hyper lr, a less-converged loop to modulate,
  or a low-rank delta instead of a diagonal scale are the next steps if it is revisited.
- **Staging cost quality at a fixed budget.** Training everything from step 0 (`lmoe_cold`) beat the staged runs by
  0.017 (`lmoe`) and 0.040 (`lmoe_h`) bpb. Part of the larger gap is stage C's freeze (`lmoe_h_lr1` without it is
  0.015 better); stage A also spends 30% of the bytes at 1 loop.
  Staging is a safety net for large runs that can't be restarted, not a quality win.
- One note on the zero-init: zero-initializing H2 *and* gating the branch with a scalar initialized at 0 (as the
  recipe suggests) gives both a zero gradient, so the hypernetwork would never start. Only H2 is zero-initialized.

## Reproduce

    uv run python examples/20_looped_moe_hyper.py                       # smoke run, all models
    uv run python examples/20_looped_moe_hyper.py --corpus fineweb_edu --bytes-per-param 20 --models lmoe_h \
        --ckpt results/ckpt/20_fineweb_edu_lmoe_h.pt                    # one model, as in the tables
    uv run python examples/20_looped_moe_hyper.py --mode infer --ckpt results/ckpt/20_fineweb_edu_lmoe_h.pt
    uv run python results/looped_moe/collect.py                         # logs/ -> results.json + table

Each training run took 38-67 minutes on one core. Logs of every run are in `logs/` (`seed1/` for second seeds,
`infer{1,2,3}_*` for the decode re-timings).
