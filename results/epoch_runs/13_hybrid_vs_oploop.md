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
