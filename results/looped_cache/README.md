# Looped depth that keeps its weights in cache (example 15)

Question: looped (weight-shared) depth lost on CPU decode because every loop re-streamed weights from L3, and decode
is weight-bandwidth bound. If a looped block's unique weights fit in L2 and its loops run back to back per byte,
do loops 2..R run at L2 speed, and does that make looped depth beat a plain GDN stack of the same quality?

Short answer:
- **The cache fix works when the shared block fits the decoding cores' L2.** The same looped model with one weight
  copy decodes up to 2x faster than with per-loop copies (d200 on 1 thread; d512 with a 3.7 MB block on 4 threads,
  1.7x). Blocks larger than total L2 (8 MB here) gain 1.1-1.3x.
- **At matched quality, a plain stack is still cheaper per byte**: it has 2-4x fewer MACs per byte, and that outweighs
  the cache gain at every size measured.
- **Looping buys quality per stored parameter** at 20 bytes/param, so it fits when weight bytes are the constraint.
- **As test-time compute, a latent loop is cheap** (~1/16 of a decoded thinking byte at d512, 4 threads). Random-depth
  training makes depth selectable at test time, but bpb only improves up to the trained loop count and gets worse past it.

Setup: `examples/15_looped_cache_lm.py`. LeanLM GDN blocks, 4 heads; `loop:D,K,R` = K unique blocks applied R times
per byte, each application with its own GDN state; `plain:D,L` = the plain stack. Inference is the fused Rust engine
(W8A8). Looped layers' weight pointers alias one copy (**hot**), or each loop gets its own copy (**cold**, the same math
and identical greedy text, only the memory differs), so hot vs cold isolates the cache effect. No engine changes:
`FusedLM` layers are already pointers into numpy arrays. Decode = 2048 greedy bytes after a 512-byte prompt; medians
of 7 fresh processes run round-robin; CPU = process CPU per byte; RSS = whole process (numpy + ctypes, no torch).
Intel Xeon (Sapphire Rapids class), 4 vCPUs, 2 MB L2 per core.

## 1. The cache effect (sweep at ~1 byte/param, 1000 steps x 8 x 128 B Shakespeare)

Unrolled weights 5-11 MB, so cold reads come from L3. Decode ms/B, hot / cold:

| model | unique MB | streamed MB/B | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|---|
| loop:200,2,4 | 1.35 | 5.03 | **0.138** / 0.256 | 0.132 / 0.190 | 0.142 / 0.168 |
| loop:200,1,8 | 0.73 | 5.03 | **0.142** / 0.293 | 0.121 / 0.189 | 0.139 / 0.155 |
| loop:200,4,2 | 2.57 | 5.03 | 0.229 / 0.284 | **0.134** / 0.186 | 0.140 / 0.161 |
| loop:256,2,4 | 1.92 | 7.27 | 0.237 / 0.375 | **0.144** / 0.248 | 0.161 / 0.215 |
| loop:256,1,8 | 1.03 | 7.27 | **0.179** / 0.391 | 0.145 / 0.273 | 0.164 / 0.217 |
| loop:320,2,4 | 2.91 | 11.13 | 0.522 / 0.593 | **0.243** / 0.364 | 0.207 / 0.291 |

- When the unique block fits one core's L2 (≤ ~1.5 MB), sharing gives 1.9-2.2x on one thread: 5 MB per byte at
  ~36 GB/s effective instead of ~20 GB/s. The weights do stay hot across loops.
- Unique blocks bigger than one L2 (2.6-2.9 MB) gain little on 1 thread and a lot on 2 threads: the lockstep threads
  each own the same rows in every block application, so the block splits across the cores' L2s.
- At 4 threads the gap mostly closes for 5 MB models: the plain unrolled weights already fit in 4 x 2 MB of L2.
- CPU/B follows decode time; RSS drops by the copies not made (35 vs 39 MiB at 5 MB, 38 vs 46 MiB at 11 MB).

But quality (bpb64, held out) at this ratio, against plain stacks:

| model | unique params | bpb64 | decode ms/B, best thread count |
|---|---|---|---|
| plain:200,8 | 4.21M | **2.344** | 0.162 (4t) |
| plain:160,8 | 2.71M | 2.361 | 0.110 (2t) |
| plain:128,8 | 1.73M | 2.382 | **0.079** (2t) |
| loop:256,2,4 | 1.77M | 2.388 | 0.144 (2t, hot) |
| loop:200,4,2 | 2.13M | 2.392 | 0.134 (2t, hot) |
| plain:200,4 | 2.13M | 2.398 | 0.064 (2t) |
| loop:320,2,4 | 2.74M | 2.407 | 0.207 (4t, hot) |
| plain:200,2 | 1.09M | 2.409 | 0.030 (1t) |
| loop:200,2,4 | 1.09M | 2.430 | 0.121 (2t, hot) |
| loop:256,1,8 | 0.92M | 2.441 | 0.145 (2t, hot) |
| loop:200,1,8 | 0.57M | 2.476 | 0.121 (2t, hot) |

All of these models are undertrained (0.25-1.8 bytes/param). Every looped model is beaten by a plain one that is both
better and faster: plain:128,8 beats the best looped model (loop:256,2,4) on bpb and runs 1.8x faster. At equal unique
params, looping 4x was *worse* than not looping (loop:200,2,4 2.430 vs plain:200,2 2.409).

## 2. At 20 bytes per parameter (Chinchilla's 20 tokens/param, bytes as tokens)

Each model trains on 20 x its unique params bytes (8 x 128 B batches; steps = 20 P / 1024), so the looped and plain
models in a pair see the same data. Two corpora: Shakespeare (1.03 MB train, so 1.4-5.2 epochs), and the ~10 MB mixed
corpus (`lilbits.corpus`: Shakespeare + Gutenberg + webtext, 0.25-0.54 epochs, no repeats). The ratio caps models at
~270K params here, so every model's weights (<= 1 MB unrolled) sit in L2 hot or cold, and hot vs cold is within noise.

bpb64 (held out), with decode on 1 thread (the fastest at this size; more threads only add hand-off cost):

| model | params | MACs/B | Shakespeare bpb64 | mixed bpb64 | decode ms/B | CPU ms/B |
|---|---|---|---|---|---|---|
| plain:128,1 | 246K | 0.25M | 2.413 | 2.471 | **0.007-0.009** | 0.007-0.009 |
| loop:128,1,4 | 246K | 0.88M | 2.284 | 2.345 | 0.024 | 0.024 |
| plain:96,2 | 267K | 0.26M | 2.304 | 2.349 | 0.009-0.011 | 0.009-0.011 |
| loop:96,2,2 | 267K | 0.50M | **2.257** | **2.318** | 0.017-0.019 | 0.017-0.019 |
| plain:64,4 | 231K | 0.23M | 2.287 | 2.353 | 0.010-0.013 | 0.010-0.013 |
| plain:64,2 | 124K | 0.12M | 2.411 | 2.525 | 0.005 | 0.005 |
| loop:64,2,4 | 124K | 0.44M | 2.432 | 2.540 | 0.020-0.023 | 0.020-0.023 |
| loop:80,2,4 | 187K | 0.68M | 2.323 | | 0.030 | 0.030 |
| loop:96,1,4 | 146K | 0.50M | 2.406 | | 0.017 | 0.017 |
| loop:64,1,8 | 70K | 0.44M | 2.613 | | 0.020 | 0.020 |

(MACs/B = block applications x ~13 d^2 + 256 d for the head. Decode ranges are the two sweeps.)

- At this ratio looping helps per stored parameter, on both corpora: loop:128,1,4 beats plain:128,1 by 0.13 bpb,
  loop:96,2,2 beats plain:96,2 by 0.03-0.05. Narrow width is the exception: loop:64,2,4 is worse than plain:64,2.
- At matched quality, plain still wins on speed: plain:64,4 ties loop:128,1,4 (2.287 vs 2.284; 2.353 vs 2.345) at
  2-2.5x less decode time and CPU, because it has ~4x fewer MACs. The best looped model, loop:96,2,2, is 0.03 bpb
  better than plain:64,4 at ~1.7x the decode cost. Seed noise on bpb64 here was 0.01-0.03 (results/fused), so that
  0.03 is at the edge of noise; one seed was run.
- RSS is 33-34 MiB for every model at this size; the weights are < 1 MB.

## 3. At sizes that don't fit L2 (untrained weights; speed doesn't depend on training)

The trained models above are micro proxies, so their weights fit L2 either way. These widths are the regime they
stand in for. 1-step-trained models, W8A8, 512 decode bytes, medians of 5. Decode ms/B, hot / cold:

| model | unique MB | streamed MB/B | 1 thread | 4 threads |
|---|---|---|---|---|
| plain:512,8 | 28.0 | 28.0 | 1.459 | 0.663 |
| loop:512,1,2 | 3.7 | 7.2 | 0.355 / 0.369 | 0.086 / 0.119 |
| loop:512,1,4 | 3.7 | 14.2 | 0.655 / 0.720 | 0.187 / 0.290 |
| loop:512,1,8 | 3.7 | 28.0 | 1.224 / 1.476 | **0.340** / 0.582 |
| loop:512,2,4 | 7.2 | 28.0 | 1.392 / 1.451 | 0.438 / 0.680 |
| plain:768,8 | 62.5 | 62.5 | 3.339 | 1.155 |
| loop:768,1,4 | 8.2 | 31.5 | 1.568 / 1.626 | 0.467 / 0.698 |
| loop:768,1,8 | 8.2 | 62.5 | 3.127 / 3.357 | 0.967 / 1.272 |
| plain:1024,4 | 55.7 | 55.7 | 3.128 | 1.077 |
| loop:1024,1,2 | 14.3 | 28.1 | 1.370 / 1.422 | 0.559 / 0.538 |
| loop:1024,1,4 | 14.3 | 55.7 | 2.783 / 3.045 | 1.038 / 1.162 |

- The rule: shared weights pay off when the unique block fits the L2 of the cores decoding it (~1.5 MB fast per core
  here). A 3.7 MB block on 4 threads (0.9 MB per core) gets 1.6-1.7x; on 1 thread, or at 7-8 MB on 4 threads, 1.0-1.5x;
  a 14 MB block ~1.1x. Process RSS drops by the copies not made (40 vs 64 MiB at d512 x 8).
- Marginal cost of one more latent loop at d512, 4 threads, hot: ~0.042 ms. A plain d512 x 8 decoded byte (what a
  thinking token costs) is 0.66 ms, so a loop costs ~1/16 of a thinking token: 1/8 from running one block instead of
  eight, ~2x from L2.

## 4. Looping as test-time compute (random depth in training)

`rloop:D,K,R` trains with a loop count drawn uniformly from 1..R every step, so the loop count can be chosen at test
time. 20 bytes/param, mixed corpus. bpb64 (held out) vs test-time loops, with decode ms/B (1 thread, hot):

| model (params) | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| rloop:128,1,4 (246K) | 2.544 | 2.433 | **2.414** | 2.420 | 2.463 | 2.529 | 2.689 | 2.854 |
| rloop:128,1,8 (246K) | 2.654 | 2.453 | 2.406 | 2.389 | **2.383** | 2.393 | 2.429 | 2.477 |
| rloop:96,2,4 (267K) | 2.390 | 2.349 | **2.343** | 2.350 | 2.380 | 2.424 | 2.530 | 2.645 |
| rloop:160,1,6 (375K) | 2.550 | 2.342 | 2.304 | **2.295** | 2.302 | 2.324 | 2.389 | 2.467 |
| decode ms/B, rloop:128,1,8 | 0.009 | 0.014 | | 0.027 | 0.044 | 0.049 | | |
| decode ms/B, rloop:160,1,6 | 0.011 | 0.028 | | 0.037 | 0.060 | 0.073 | | |

Reference points on the same corpus and ratio: fixed loop:128,1,4 2.345, loop:96,2,2 2.318; plain:96,2 2.349,
plain:64,4 2.353 (0.010 ms/B), plain:128,1 2.471.

- Test-time depth works, but only inside the trained range: going from 1 to 3-4 loops gives most of the gain (0.11-0.25 bpb), it
  saturates around the mean-to-max trained depth, and it gets *worse* beyond the max trained count. Extra loops are
  not open-ended thinking with this recipe. Extrapolating would need a recurrence built for it (Huginn's input
  injection and random initial state, or an exit gate as in example 06), which this example does not have.
- Flexible depth costs quality at a fixed depth: rloop:128,1,8 at 4 loops gets 2.389, vs 2.345 for the model trained at
  exactly 4 loops.
- The best model here is rloop:160,1,6 at 4 loops (2.295, 375K params, 0.037 ms/B). It has more params than the plain
  references, so it isn't a matched comparison; a plain ~375K model was not trained.
- bpb on next-byte text is a weak probe of "thinking": most bytes don't need more compute. A fair test of loops vs
  thinking tokens needs a task where extra compute should help (example 12's tasks, example 06's depth curves), with
  a plain model allowed the same latency budget in decoded thinking bytes. Not run here.

## 5. Letting each loop re-read the input (input injection)

Sections 1-4 feed the byte embedding in once, before loop 1. After that a loop reads only the previous loop's output
and its own GDN state (its memory of earlier bytes at that depth). Huginn and TRM re-read their input every
iteration. `iloop:D,K,R` adds that: before each loop after the first, `h += P e` (one d x d projection, zero
init, computed once per byte, +d^2 params and MACs). Same recipe as section 4 (random depth, 20 bytes/param, mixed
corpus). bpb64 vs test-time loops, rloop → iloop:

| model | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| 128,1,8 | 2.654 → 2.707 | 2.453 → 2.435 | 2.406 → 2.380 | 2.389 → 2.363 | 2.383 → **2.358** | 2.393 → 2.370 | 2.429 → 2.407 | 2.477 → 2.451 |
| 160,1,6 | 2.550 → 2.527 | 2.342 → 2.322 | 2.304 → 2.282 | 2.295 → **2.273** | 2.302 → 2.282 | 2.324 → 2.306 | 2.389 → 2.367 | 2.467 → 2.434 |
| 96,2,4 | 2.390 → 2.387 | 2.349 → 2.329 | 2.343 → **2.319** | 2.350 → 2.324 | 2.380 → 2.353 | 2.424 → 2.394 | 2.530 → 2.489 | 2.645 → 2.587 |

- Re-reading the input improves every looped model by 0.02-0.03 bpb at its best depth, for +6-7% params and
  < 2% MACs. Worth keeping.
- It does **not** fix extrapolation: quality still peaks around the mean-to-max trained depth and degrades past
  it, just a little less (d128 at 16 loops: +0.093 over its best instead of +0.094; d96 x 2: +0.27 instead of +0.30). So
  input injection alone doesn't make extra loops open-ended thinking; TRM's deep supervision is the other half.
- Halting with injection (halting.md's head-to-head, all costs counted): acceleration ties fixed depth again (−0.000
  to +0.002), KL and the probe trail by 0.002-0.008. Fixed depth stays the most compute-efficient.
- The Rust engine has no injection yet (one extra add per loop of a precomputed vector), so no CPU timings for these.

## 6. On FineWeb-Edu (100 MB), 20 bytes/param

`--corpus fineweb_edu` (lilbits.corpus, 100 MB train / 5 MB held-out from the validation split; each model sees
~0.1 epoch, so no repeats). ~0.5M params each, so 9-10M training bytes. bpb64 is held out; decode is the Rust engine,
W8A8, 1 thread, medians of 7 (`rows_fineweb.json`). MACs/B as in section 2.

| model | params | MACs/B | bpb64 (best depth) | decode ms/B | prefill B/s |
|---|---|---|---|---|---|
| **plain:96,4** | 509K | 0.54M | **2.121** | **0.016** | 75,000 |
| loop:180,1,4 (fixed 4) | 470K | 1.85M | 2.144 | 0.046 hot / 0.076 cold | 26,600 |
| plain:128,2 | 458K | 0.49M | 2.174 | 0.012 | 103,400 |
| iloop:180,1,6 (input injection) | 502K | 1.9M at 4 | 2.188 (4 loops) | (no engine support) | |
| rloop:180,1,6 | 470K | 1.85M at 4 | 2.192 (4 loops) | 0.046 at 4 | 26,400 |

Test-time depth, bpb64: rloop 2.462 / 2.241 / 2.201 / **2.192** / 2.199 / 2.220 / 2.277 / 2.345 at 1/2/3/4/6/8/12/16
loops; iloop 2.426 / 2.231 / 2.197 / **2.188** / 2.193 / 2.210 / 2.255 / 2.307. The fixed-4 model collapses off its
trained depth (4.112 at 1 loop, 2.394 at 8).

- With real data diversity, **looping loses on quality per parameter too**: a plain 4-layer stack at width 96 beats a
  single 180-wide block looped 4x by 0.023 bpb at about the same params, with 3.4x fewer MACs and 2.9x faster decode.
  (On the 10 MB mixed corpus they tied; section 2.) Looping only beats the shallower plain:128,2, at 3.8x its MACs.
- Random-depth training costs 0.048 bpb against fixed-depth training at the same 4 loops here (0.04 on mixed).
  Input injection gives back 0.004 of it (0.02-0.03 on mixed), and extrapolation past the trained depth still
  degrades, a bit less with injection (+0.12 vs +0.15 at 16 loops).
- Halting (8 KB of the FineWeb test split, all costs counted): acceleration +0.000 / +0.001 vs fixed depth at the
  same MACs, KL +0.001 / +0.003, probe +0.002 / +0.003. Same ranking as before; fixed depth is the most efficient.
- Shared weights still pay where the unrolled weights exceed L2: loop:180,1,4 hot 0.046 vs cold 0.076 ms/B (2 MB
  unrolled, 1 thread).

## What this means for the flagship
- If the constraint is **decode speed or CPU per byte**, don't loop: at any quality we measured, a plain GDN stack is
  cheaper. Shared weights fix the re-streaming, but the loops' MACs stay.
- If the constraint is **stored weight bytes** (flash, download size) and the model is trained near 20 bytes/param, a
  wide block looped 2-4x gives better bpb per stored byte. Keep loops' weights aliased (one copy) in the engine: it
  costs nothing and saves the 2x on any model whose unrolled weights exceed L2.
- **Batching loop iterations doesn't apply to decode.** Loop r+1 of a byte needs loop r's output, and the next byte
  needs the last loop's argmax, so there is nothing independent to batch. Prefill already batches across bytes (64
  per weight pass), and looped prefill was 1.6-3x slower than plain at matched quality too.
- For test-time compute: a latent loop is ~1/16 the cost of a decoded thinking byte at d512 (section 3), and random-
  depth training lets you choose depth at test time, but gains stop at the trained depth. Train with the largest loop
  count you will want to use at inference, and plan an extrapolating recurrence (input injection) if open-ended
  thinking is the goal.
- Not tested: the bandwidth-bound regime *at* 20 bytes/param (needs > ~1.5M params, so > 30 MB of unique text and
  hours of CPU training per model); input injection per loop (Huginn style); multiple seeds.

## Reproduce
    R="--bytes-per-param 20 --batch 8 --seq 128 --mode train"
    uv run python examples/15_looped_cache_lm.py $R --models plain:96,2 loop:96,2,2 plain:64,4 --ckpt runs/a.pt
    uv run python examples/15_looped_cache_lm.py $R --corpus mixed --models plain:128,1 loop:128,1,4 --ckpt runs/b.pt
    uv run python examples/15_looped_cache_lm.py _merge runs/all.pt runs/a.pt ...     # same --corpus only
    uv run python examples/15_looped_cache_lm.py --mode test --ckpt runs/all.pt
    uv run python examples/15_looped_cache_lm.py --mode infer --ckpt runs/all.pt --threads-list 1,2,4 --repeats 7 \
        --gen 2048 --out results/looped_cache/rows.json
Sweep 1: `--steps 1000 --batch 8 --seq 128` with the models in table 1. Each model's init is seeded from (seed, spec),
so groups trained in parallel and merged equal one process training them all. Raw rows: `rows_s0.json` (sweep 1),
`rows_r20_shakespeare.json`, `rows_r20_mixed.json`, `rows_speed_big.json` (section 3: `--steps 1` models),
`rows_rloop_mixed.json` (section 4: `rloop:` models with `--test-loops`).

Side note: in the bench worker, numpy's idle OpenBLAS threads spun during engine decode and inflated CPU per byte
~4x at 1 thread (0.16 vs 0.03 ms/B on plain:200,2). The worker sets OPENBLAS_NUM_THREADS=1.
