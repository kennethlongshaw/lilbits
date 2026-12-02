# Example 13: router-free hybrid vs the routed operator loop (2026-12-02)

Example 13 used to be a looped model whose every loop was one routed instruction (Gumbel router over filter / point /
topk / sum / mean / max / count / attend / mix / noop, register slots, load balance, router teacher forcing). It is
now `examples/13_hybrid_lm.py`: a plain stack of hybrid blocks (`models/hybrid.py`). Each block sums several mixers
side by side, each with one learned scalar gain, then a SwiGLU. Nothing routes. The old code is at commit 3046751.

Same budget for every model: d 96, batch 8 x 200 bytes, AdamW lr 2e-3 cosine. Stage 1 is a pretrain of 644 steps,
one pass over the Shakespeare train bytes, half the rows Shakespeare and half dense op streams. Stage 2 is 500 steps
on mixed problems from every task. The old models used their router warm-up with teacher-forced op targets here.
The new models use plain SFT. Stage 3 is 500 SFT steps per task (count, lookup), each starting from the stage-2
weights. Runs used 2 threads with two runs at once. bpb is next-byte bits per byte on the first 40 KB of the
Shakespeare test split, measured after pretraining. Decode was timed on 1 thread: a 200-byte prefill, then 64
greedy bytes with each model's cache, taking the median of 5. The old operator loop was timed in hard routing, its
inference mode. The comparison scripts are not checked in, because they import the removed operator loop.

| model | branches per block | blocks | params | bpb | pretrain wall s | prefill 200 B ms | decode ms / byte | count | lookup |
|---|---|---|---|---|---|---|---|---|---|
| old ops loop | routed ops, 4 loops over a GDN encoder | 1 + 4 loops | 361k | 3.10 | 1052 | 67.9 | 4.91 | 0.41 | 0.01 |
| old attend loop | attention, 4 loops over a GDN encoder | 1 + 4 loops | 360k | 2.74 | 85 | 14.1 | 5.04 | 0.41 | 0.01 |
| **hybrid** | gdn + attn + conv | 2 | 378k | **2.41** | 89 | 8.7 | 2.19 | 0.41 | 0.05 |
| hybrid + reread | gdn + attn + conv + reread | 2 | 452k | **2.40** | 78 | 10.8 | 2.88 | 0.41 | 0.03 |
| attention only | attn | 3 | 357k | 2.66 | 42 | 5.0 | 1.26 | 0.41 | 0.04 |
| attention only | attn | 4 | 468k | 2.59 | 47 | 6.4 | 1.49 | 0.41 | 0.03 |

`reread`: the hidden state projects a query, attention reads the byte embeddings again (keys and values from the
input, not from the hidden state), and the result is added back into the hidden state.

## Findings

- The hybrid gives the best language model at this size: 2.41 bpb vs 2.66 for attention alone at equal parameters
  and 2.59 at 30% more parameters. The old models are worse: the attend loop gets 2.74 and the routed ops loop 3.10.
- The routed operator loop was the costliest model on every axis: pretraining took 12x as long as the hybrid, and
  prefill was 8x and decode 2.2x slower. It also had the worst bpb. Removing the router removes all of that.
- Decode: the hybrid costs 2.19 ms / byte, 1.7x the size-matched attention stack. That buys 0.25 bpb.
- The re-read branch adds nothing measurable here: 2.40 vs 2.41 bpb, with 20% more parameters and 31% slower decode.
  On lookup, the task it targets, its answer loss is lower (1.35 vs 1.42), but the exact-match score is no better.
  It stays in the model as an optional branch (`--branches gdn,attn,conv` drops it).
- Learned gains after stage 2. The gains are scalars, and branch output scales also change, so read them as a rough
  guide. Hybrid: block 1 gdn 0.26, attn 0.09, conv 0.50; block 2 gdn 0.36, attn 0.47, conv 0.54. Hybrid + reread:
  block 1 gdn 0.18, attn 0.06, conv 0.42, reread 0.14; block 2 gdn 0.36, attn 0.32, conv 0.39, reread 0.35.
  The first block leans on the local conv and barely uses attention. The second block uses every branch, the
  re-read included.
- None of the models learns the tasks in one epoch. Count 0.41 is always answering the most common count, and
  lookup scores sit at 0.01 to 0.05. So the task scores rank nothing. The old operator loop's 1-epoch summary
  (`13_epoch_summary.md`) showed the same.
- bpb after the task stages rises to 10 to 12 for every model, because those stages train only answer bytes.
  That is why bpb is reported after pretraining.

## Re-read at equal parameters (2026-12-02)

To match the 378k hybrid, the re-read hybrid was narrowed from d 96 to d 88, giving 380k params. It was trained on the
same budget and data with 3 init seeds (0, 1, 2). Decode was timed on 1 thread, interleaved with the hybrid over 15
rounds, median.

| model | params | bpb (per seed) | lookup answer loss | lookup | count | decode ms / byte |
|---|---|---|---|---|---|---|
| hybrid, d 96 (gdn + attn + conv) | 378k | 2.407 (seed 0) | 1.42 | 0.05 | 0.41 | 2.28 |
| hybrid + reread, d 88 | 380k | 2.419 / 2.420 / 2.420 | 1.23 / 1.25 / 1.29 | 0.06 / 0.06 / 0.09 | 0.41 | 2.82 |

- At equal parameters the re-read is slightly worse on bpb, by 0.013. The spread across seeds is 0.001, so the
  gap is larger than the seed noise. The hybrid without re-read has only one seed, though.
- On lookup, the retrieval task the re-read targets, it is better on all 3 seeds: answer loss 1.23 to 1.29 vs 1.42,
  and exact match 0.06 to 0.09 vs 0.05. These scores are still near the floor (100 problems each).
- Decode is 24% slower at this size: one more branch costs more than the narrower width saves.

## Gated re-read, first try (2026-12-02): superseded, three setup bugs (see the next section)

`--gate-reread` adds one per-byte gate per block on the re-read, sigmoid(w . h + b), that scales its output. In
training the gate is soft, with a usage penalty of 0.05 x mean gate. At inference the re-read is skipped below 0.5,
and then only the byte's key / value is cached. Two variants share one pretrain per seed. "Penalty" uses the usage
penalty alone. "Penalty + task" adds `--gate-task` in the mixed and SFT stages: a BCE that pushes the gate open on
lookup answer bytes and shut on every byte of the other tasks. Setup: d 88, 380k params, the same budget, 3 seeds.
"Open" is the share of (block, byte) gates at 0.5 or above.

| | always-on re-read | gated, penalty | gated, penalty + task |
|---|---|---|---|
| bpb (seeds 0 / 1 / 2) | 2.419 / 2.420 / 2.420 | 2.428 / 2.433 / 2.432 | (same pretrain) |
| open on Shakespeare test text | 100% | 1.5 / 1.6 / 1.7% | (same pretrain) |
| open after mixed: lookup answers | 100% | 33 / 33 / 33% | 10 / 18 / 35% |
| open after mixed: count answers | 100% | 25 / 25 / 25% | 14 / 21 / 25% |
| open after mixed: argmax / sort / path answers | 100% | 1 to 2% | 0 to 0.5% |
| open after mixed: prompts | 100% | 2 to 10% | 0% |
| lookup SFT: open on answers | 100% | 33% | 100% |
| lookup answer loss | 1.23 / 1.25 / 1.29 | 1.35 / 1.33 / 1.36 | 1.37 / 1.33 / 1.29 |
| lookup exact match | 0.06 / 0.06 / 0.09 | 0.04 / 0.04 / 0.03 | 0.03 / 0.02 / 0.05 |
| count exact match | 0.41 | 0.41 | 0.41 |

Decode was timed on 1 thread, interleaved, over 20 rounds. This VM is noisy, so the minimum is used. Results:
re-read never skipped 2.98 ms / byte, always skipped 2.71, always-on re-read 2.63, hybrid without re-read (d 96)
2.04.

- With the usage penalty alone, the gate learns on its own to open inside answers. It opens in the first block,
  and on the answer bytes after the first one: on lookup it opens for the second digit and the newline. It stays
  shut in the second block (seed 0, checked byte by byte). It opens on under 2% of Shakespeare text and on 1 to 2%
  of the other tasks' answers.
- The task target closes the gate on prompts and on argmax / sort / path. It does not teach the gate to tell
  lookup answers from count answers: after the mixed stage both open about equally (10 to 35% vs 14 to 25%).
  Per-task SFT then sets the gate fully open (lookup) or fully shut (count), because each task's SFT trains
  only one target.
- Gating does not help lookup. Answer loss is 1.29 to 1.37 against 1.23 to 1.29 always on, and exact match is
  0.02 to 0.05 against 0.06 to 0.09. Text bpb also rises by 0.011.
- Gating barely saves decode time at this size. A skipped step still computes the gate and caches the byte's
  key / value (projection, norm, RoPE). So skipping every step saves only about 9%, and the gated model is
  no faster than the always-on one. Per-step cost here is mostly op overhead, not FLOPs.

## Gated re-read, fixed (2026-12-02)

The first try had three bugs:
1. The usage penalty ran during pretraining. The gate shut (1.5% open on text) before the re-read had learned
   anything, so the re-read stayed undertrained.
2. The gate target was imbalanced. A mixed batch has a few lookup answer bytes marked "open" against thousands of
   bytes marked "shut", so the BCE was almost all "shut".
3. A skipped decode step still ran the key / value projection.

The fixes:
1. No penalty in pretraining.
2. A balanced BCE, where the open and shut classes each count half.
3. The re-read's keys / values depend only on the byte, because RoPE is applied after, so `new_cache` builds a
   256-row table per block and decode looks them up.

Same setup otherwise: d 88, 380k params, 3 seeds.

| | always-on re-read | gated, penalty | gated, penalty + task |
|---|---|---|---|
| bpb (seeds 0 / 1 / 2) | 2.419 / 2.420 / 2.420 | 2.410 / 2.427 / 2.420 | (same pretrain) |
| open on text after pretrain (no penalty yet) | 100% | 42 / 53 / 39% | (same pretrain) |
| open after mixed: lookup answers | 100% | 49 / 82 / 53% | **100 / 100 / 100%** |
| open after mixed: count answers | 100% | 25 / 92 / 67% | 52 / 56 / 75% |
| open after mixed: argmax / sort / path answers | 100% | 7 to 21% | 6 to 13% |
| open after mixed: prompts | 100% | 9 to 30% | 4 to 16% |
| lookup answer loss after mixed (no task SFT) | - | 1.48 / 1.47 / 1.48 | 1.48 / 1.47 / 1.48 |
| lookup answer loss after lookup SFT | 1.23 / 1.25 / 1.29 | 1.34 / 1.32 / 1.41 | 1.31 / 1.34 / 1.25 |
| lookup exact match after lookup SFT | 0.06 / 0.06 / 0.09 | 0.02 / 0.05 / 0.03 | 0.03 / 0.02 / 0.04 |
| count exact match | 0.41 | 0.41 | 0.41 |

Train soft, test hard: with the 0.5 skip threshold vs the soft gate everywhere, lookup answer loss is unchanged on
3 of 4 checked models. The exception is penalty-only seed 0: 1.27 soft vs 1.34 hard.

Decode was timed on 1 thread, interleaved, over 20 rounds, with the median reported. This VM is noisy (min vs
median differ by up to 30%). Never skip: 3.77 ms / byte. Always skip: 3.20. Always-on re-read: 3.74. Hybrid
without re-read (d 96): 2.68. The trained penalty + task gate (seed 0) opens on 7.6% of Shakespeare text bytes.

- The task signal now works on routing. The gate opens on every lookup answer byte on all 3 seeds. It opens on half
  to three quarters of count answers, on 6 to 13% of the other tasks' answers and on 4 to 16% of prompts.
- It does not make lookup better. Answer loss after lookup SFT is 1.25 to 1.34 vs 1.23 to 1.29 always on, and
  exact match is lower. Every model is near the floor on exact match at this budget, so lookup quality is
  unresolved at this scale.
- bpb is the same as always-on (2.410 to 2.427 vs 2.419 to 2.420).
- Skipping now saves about 15% of a decode step. The gated model at 7.6% open on text is still about 20% slower
  than the hybrid without a re-read. At 380k params a step's cost is mostly per-op overhead: the gate, the table
  lookup, RoPE and the cache append still run on a skipped byte.
