# Looped MoE + FiLM hypernetwork (example 20)

**Latest (v3, below): a 530K looped MoE (84% of dense's params) comes within 0.009 bpb of the 630K dense model
and beats a same-size dense model by 0.044**: each of 4 loops has its own GDN mixer, and one MoE FFN (4 experts, 2
active) is shared. It reads the same weights per byte as dense but decodes ~2.2x slower in PyTorch eager.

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

**v2 (below) fixed the parts of v1 that looked like implementation faults** (loop wiring, a starved
hypernetwork, fake staging) and added a loss against repeated routing. It reached the same verdict: best looped MoE
2.124, still 0.04 behind dense; the hypernetwork costs 0.013 when it learns; forcing loops onto different experts
makes bpb worse.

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

## v3: can a smaller looped MoE match dense?

The real question: match the 630K dense model (2.085 bpb) with fewer stored params by looping. No hypernetwork,
50% of experts active (k = E/2), same 12.4 MB of training bytes as dense. Model names read
`lm-E<experts>-k<active>-h<expert hidden>-L<loops>[-U1]-<fixed|rand>-<wiring>`; `U1` gives every loop its own
GDN token mixer and shares only the MoE FFN; `fixed-naive` is a fixed loop count with full backprop and no
stabilizers (v1's best looping), `rand-adapter` is v2's random-depth wiring. `dense-2` is the plain stack with one
block fewer (509K), the same-size control. Decode / prefill: batch 1, 1 thread, PyTorch eager, median of 3
processes, at the deployed loop count; decode state is the fixed GDN state (no KV cache, independent of context).

| model | params (% of dense) | int8 / fp16 | bpb (seeds) | loops | weights read / byte | prefill B/s | decode ms/B | decode state | train s/step |
|---|---|---|---|---|---|---|---|---|---|
| dense | 630K (100%) | 0.63 / 1.26 MB | 2.086 / 2.084 | 1 | 630K | 10.9K | 2.79 | 45 KB | 1.05 |
| dense-2 | 509K (81%) | 0.51 / 1.02 MB | 2.138 | 1 | 509K | 17.6K | 1.84 | 36 KB | 0.80 |
| moe | 584K (93%) | 0.58 / 1.17 MB | 2.130 / 2.113 | 1 | 510K | 12.1K | 3.74 | 36 KB | 0.93 |
| lm-E4-k2-h128-L4-fixed-naive | 462K (73%) | 0.46 / 0.92 MB | 2.132 | 4 | 753K | 6.6K | 6.99 | 54 KB | 1.68 |
| lm-E4-k2-h128-L4-rand-adapter | 482K (76%) | 0.48 / 0.96 MB | 2.136 | 4 | 826K | 7.0K | 8.21 | 54 KB | 1.09 |
| lm-E8-k4-h64-L4-fixed-naive | 463K (73%) | 0.46 / 0.93 MB | 2.161 | 4 | - | - | - | - | 1.65 |
| lm-E4-k2-h64-L4-fixed-naive | 389K (62%) | 0.39 / 0.78 MB | 2.181 | 4 | - | - | - | - | 1.66 |
| lm-E4-k2-h64-L4-U1-fixed-naive | 530K (84%) | 0.53 / 1.06 MB | 2.092 / 2.096 | 4 | 605K | 9.9K | 6.25 | 54 KB | 1.40 |
| lm-E2-k1-h128-L4-U1-fixed-naive | 530K (84%) | 0.53 / 1.06 MB | 2.117 | 4 | 604K | 7.9K | 6.02 | 54 KB | 1.27 |
| lm-E4-k2-h64-L3-U1-fixed-naive | 483K (77%) | 0.48 / 0.97 MB | 2.135 | 3 | 521K | 10.4K | 5.00 | 45 KB | 1.24 |

- **Yes, nearly: 530K params (84% of dense) gets 2.094 bpb (2 seeds), 0.009 from dense's 2.085.** The config is a
  loop of 4 with a unique GDN mixer per loop and one shared MoE FFN of 4 experts × 64 hidden, 2 active. The same-size
  plain dense model (`dense-2`, 509K) gets 2.138, so the looped MoE buys 0.044 bpb at equal size, and 81-84% of
  dense's stored size is enough to come within 0.01 of it.
- **Sharing the token mixer is what held v1 / v2 back.** With the whole GDN + MoE block shared, the best is 2.132 at
  462K (about the same as the 509K dense control, so still a win per byte stored, but 0.05 from dense). Giving each
  loop its own mixer (+46K per loop) and sharing only the FFN closes most of the gap. 3 loops (483K) gets 2.135;
  4 loops is needed.
- **Expert granularity:** 4 experts / 2 active beat 8 / 4 (2.161 vs 2.132 at equal params) and 2 / 1 (2.117 vs 2.094).
- **What it costs:** weights read per byte are about the same as dense (605K vs 630K), so FLOPs/byte are equal; prefill
  is ~10% slower; decode in PyTorch eager is 2.2× slower (6.3 vs 2.8 ms/byte), because 4 loops of small MoE ops pay
  more per-op overhead than dense's 5 blocks. Decode state is 54 KB vs 45 KB. Training is 1.33× slower per step (full
  backprop through 4 loops). The fixed-depth models only work at their trained loop count (no early exit).
- **Seeds:** dense and the 530K winner have 2 seeds each (spread 0.002-0.004); the other rows are one seed, where the
  spread seen elsewhere in this example is up to 0.017.

## v2: fixing the implementation (same size, same data)

After v1, three parts of the setup looked like the cause rather than the idea, so v2 changes them and reruns at
the same size, data and step count, 2 seeds each (`lmoe2_*` in the example):

- **Loop wiring.** v1 put the loop embedding only in the router and re-entered each loop as `norm(x) + e`. v2 feeds
  every pass `A[norm(x); e] + loop_emb[l]`: a learned adapter (initialized to `x + e`) plus a per-loop embedding
  on the hidden state, so every pass is a different function of the state.
- **Hypernetwork.** v1 shared one FiLM vector across experts, at 0.2x lr, switched on for the last 35% with a
  frozen base. v2 emits a separate vector per expert (hidden 16, 16K params), at full lr, with no freeze.
- **Staging.** v1's "stage A" trained the shared block from scratch at 1 loop. v2 (`lmoe2_h`) does the actual
  conversion: train a plain MoE with 2 unique blocks of 4 experts for 30% of steps, then tie it into the loop
  (all 8 experts and their router rows kept, GDN mixers and norms averaged) and train on with random loops.
- **Plus a direct fix for the fixed point** (`lmoe2_div`): a loss of 0.1 x the agreement between consecutive
  loops' router distributions, `mean_t sum_e p_l(e) p_l+1(e)`.

| model (fineweb_edu) | params | bpb, seed 0 / 1 (mean) | hypernetwork off | mean \|s\| | routing overlap loop 1→2, 2→3, 3→4 |
|---|---|---|---|---|---|
| dense (v1, for reference) | 630K | 2.086 / 2.084 (**2.085**) | - | - | - |
| moe (v1) | 584K | 2.130 / 2.113 (2.122) | - | - | - |
| lmoe_cold (v1) | 618K | 2.119 / 2.123 (2.121) | +0.000 | 0.03 | 0.92, 0.98, 0.98 |
| lmoe2_nohyp: v2 wiring, no hypernetwork, unstaged | 629K | 2.124 / 2.123 (2.124) | - | - | 0.94, 0.98, 0.98 |
| lmoe2_cold: v2 wiring + per-expert FiLM, unstaged | 647K | 2.136 / 2.138 (2.137) | +0.003 | 0.15-0.19 | 0.95, 0.98, 0.99 |
| lmoe2_h: lmoe2_cold, staged by tying a trained 2-block MoE | 647K | 2.157 / 2.149 (2.153) | +0.002 | 0.06-0.09 | 0.93-0.94, 0.97-0.98, 0.98 |
| lmoe2_div: lmoe2_cold + loop-diversity loss | 647K | 2.162 / 2.142 (2.152) | +0.002 | 0.18-0.23 | 0.66 / 0.28, 0.67 / 0.28, 0.73 / 0.66 |

What v2 shows:

- **The fixes didn't change the verdict.** The best v2 model (2.124) ties v1's best looped MoE and plain MoE, and
  is still 0.04 bpb behind dense. Both seeds agree to within 0.002.
- **The fixed point is what training prefers here, not a wiring bug.** With a loop embedding on the hidden state
  and a learned adapter, the passes still converge (overlap 0.98, residual flat after pass 2, no gain past 2
  loops). Forcing them apart with the diversity loss worked on routing (overlap down to 0.28 in one seed, chance is
  0.25) but made bpb worse (2.152) and the depth curve erratic (seed 1: 2.143 at 1 loop, 2.174 at 2, 2.139 at 3).
  At this size, different experts per pass is something the model has to be pushed into, and it doesn't pay.
- **The hypernetwork now learns, but still doesn't help.** At full lr, per expert, its scales grew 5-8x (|s|
  0.15-0.23, still far from the ±0.5 bound), yet switching it off costs only 0.002-0.003 bpb, and adding it made the
  model 0.013 worse than the same model without it (`lmoe2_cold` vs `lmoe2_nohyp`). The 16K params it adds would do
  more as ordinary weights.
- **Tying a trained MoE into the loop is a worse start than training the loop from scratch.** `lmoe2_h` keeps every
  expert from stage A, but it finishes 0.016 behind `lmoe2_cold` and 0.029 behind `lmoe2_nohyp`. Averaging two
  layers' GDN mixers and merging two routers is a large jump, and 30% of the budget went to a model that is then
  partly thrown away. The warm-start argument depends on having a large pretrained MoE for free, which a
  from-scratch edge model doesn't have.

So two implementations now agree: at ~600K params and 20 bytes/param, looped MoE with these stabilizers is no better
than plain MoE, and both lose to a dense GDN stack at equal stored size. The remaining untested axis is scale.

## Cost of every variant (fineweb_edu)

All train on the same 12.4 MB (3,018 steps of 8 x 512 bytes). bpb is the mean of 2 seeds where two were run (dense,
moe, lmoe_cold, lmoe_naive, all lmoe2_*). Weights read per byte = multiply-adds per byte (inference FLOPs ~2x).
Decode: batch 1, 1 thread, PyTorch eager, median of 3 quiet processes. Train time / RAM: one thread per run, 4 runs
sharing the 4-vCPU machine; RAM is the process's peak above baseline. Decode memory is a fixed 9 KB GDN state per
block application (dense 46 KB, moe 37 KB, a looped model at 4 loops 55 KB), whatever the context length.

| variant | params | fp16 / int8 size | bpb | weights read per byte at 1 / 2 / 4 loops | decode ms/B at 1 / 2 / 4 loops | train s/step | train time | train RAM |
|---|---|---|---|---|---|---|---|---|
| dense | 630K | 1.26 / 0.63 MB | **2.085** | 630K | 2.60 | 1.05 | 53 min | 823 MB |
| moe | 584K | 1.17 / 0.58 MB | 2.122 | 510K | 3.35 | 0.93 | 47 min | 707 MB |
| dloop | 619K | 1.24 / 0.62 MB | 2.141 | 618K / 970K / 1.67M | 1.91 / 2.95 / 4.71 | 0.93 | 47 min | 871 MB |
| dloop_h | 656K | 1.31 / 0.66 MB | 2.160 | 655K / 1.04M / 1.82M | 2.20 / 3.28 / 5.16 | 1.00 | 50 min | 1,100 MB |
| lmoe | 611K | 1.22 / 0.61 MB | 2.136 | 389K / 510K / 754K | 2.77 / 3.77 / 6.28 | 0.94 | 47 min | 757 MB |
| lmoe_h | 618K | 1.24 / 0.62 MB | 2.160 | 396K / 525K / 783K | 2.54 / 3.79 / 6.00 | 0.91 | 46 min | 799 MB |
| lmoe_h_lr1 | 618K | 1.24 / 0.62 MB | 2.145 | 396K / 525K / 783K | 2.38 / 3.84 / 5.95 | 0.76 | 38 min | 794 MB |
| lmoe_cold | 618K | 1.24 / 0.62 MB | 2.121 | 396K / 525K / 783K | 2.51 / 4.01 / 5.81 | 0.86 | 43 min | 798 MB |
| lmoe_naive | 610K | 1.22 / 0.61 MB | 2.115 | 754K (always 4 loops) | 5.74 (always 4 loops) | 1.33 | 67 min | 1,077 MB |
| lmoe2_nohyp | 629K | 1.26 / 0.63 MB | 2.124 | 407K / 547K / 828K | 2.46 / 3.62 / 6.61 | 1.04 | 52 min | 761 MB |
| lmoe2_cold | 647K | 1.29 / 0.65 MB | 2.137 | 425K / 583K / 900K | 2.73 / 4.07 / 6.50 | 1.19 | 60 min | 877 MB |
| lmoe2_h | 647K | 1.29 / 0.65 MB | 2.153 | 425K / 583K / 900K | 3.30 / 3.30 / 6.52 | 1.11 | 56 min | 872 MB |
| lmoe2_div | 647K | 1.29 / 0.65 MB | 2.152 | 425K / 583K / 900K | 2.97 / 4.45 / 6.79 | 1.13 | 57 min | 878 MB |

## Reproduce

    uv run python examples/20_looped_moe_hyper.py                       # smoke run, all models
    uv run python examples/20_looped_moe_hyper.py --corpus fineweb_edu --bytes-per-param 20 --models lmoe_h \
        --ckpt results/ckpt/20_fineweb_edu_lmoe_h.pt                    # one model, as in the tables
    uv run python examples/20_looped_moe_hyper.py --mode infer --ckpt results/ckpt/20_fineweb_edu_lmoe_h.pt
    uv run python results/looped_moe/collect.py                         # logs/ -> results.json + table

Each training run took 38-90 minutes on one core. Logs of every run are in `logs/` (`seed1/` for second seeds,
`v2/` for the v2 runs, `infer{1,2,3}_*` for the decode re-timings).
