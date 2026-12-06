# Context-vector cross-attention with GNN aggregation (example 23)

`models/context_agg.py`, `examples/23_context_agg.py`. One block in SpaceHNet's main network (after main block 2 of 4),
run once per patch:

    read     r_p = norm(encoder output at the patch's boundary byte)
    context  c_p = silu(W_c [norm(z_p); r_p])                      from the read and the main hidden state
    scan     e_pj = sigmoid(q(c_p) . k(h_j) / sqrt(d) + bias)        every input byte j <= the boundary (causal)
    agg      sum:  sum_j e_pj v(h_j)     mean: the same / (b + 1)    softmax: plain cross-attention (reference)
    update   z_p <- z_p + W_o agg                                     (W_o zero-initialised)

## Result (2026-12-06): no gain at 0.77M params

FineWeb-Edu, 20 bytes / param, batch 16 x 256, AdamW lr 3e-3, flagship H-Net (enc 1x64, main 4x96, dec 3x64, align
start, no conv). Equal params: the baseline's main SwiGLU is 288 wide instead of 256 (768,576 vs 767,780 params).
Two seeds each; held-out bpb on 64 x 8 windows. Speed and memory: torch, one thread, idle 4-core machine.

| model | params | bpb, 256 B windows (s0 / s1 / mean) | bpb, 1 KB windows (mean) | linear + scan MACs / byte | prefill B/s (2 KB) | decode ms / B, ctx 256 | decode ms / B, ctx 4K | decode state, ctx 256 / 4K | train s / step | train step extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline (no block) | 768,576 | 2.141 / 2.127 / **2.134** | 2.114 | 324K | 23.9K | 1.34 | 1.31 | 53 / 53 KB | 0.60 | 461 |
| sum | 767,780 | 2.127 / 2.139 / **2.133** | 2.125 | 333K | 17.6K | 1.44 | 2.13 | 184 / 2,150 KB | 0.63 | 465 |
| mean | 767,780 | 2.129 / 2.141 / **2.135** | 2.117 | 333K | 18.5K | 1.51 | 2.01 | 184 / 2,150 KB | 0.63 | 460 |
| softmax | 767,780 | 2.125 / 2.136 / **2.131** | 2.111 | 333K | 20.7K | 1.52 | 1.84 | 184 / 2,150 KB | 0.64 | 460 |

- **Quality: a wash.** The four means sit within 0.004 bpb; the seed-to-seed swing is ~0.014. Seed 0 had every
  block variant ahead of the baseline by 0.012-0.016, seed 1 had the baseline ahead by 0.009-0.014.
- **Sum vs mean.** Equal at the training window (256 B). At 1 KB windows sum falls behind (2.125 vs 2.117 mean):
  its aggregate grows with the number of bytes, so longer contexts than trained on push it off its scale. Mean and
  softmax don't have that problem.
- **Cost.** +3% linear MACs per byte, but the block keeps a (k, v) cache per byte (64 floats), so decode state goes from
  53 KB fixed to 184 KB at 256 B and 2.1 MB at 4 KB. Torch decode is 7-13% slower at 256 B of context and 40-60%
  slower at 4 KB (the per-patch scan grows with the context; the baseline stays flat). Prefill is 13-27% slower (the
  scan is a dense patches x bytes matrix per head). Training step time is +5%, training memory unchanged.
- Speed is torch, batch 1, one thread (min of 3 streams, mean of the 2 seeds' checkpoints, ~±10% run to run); the
  Rust engine does not support the block, so there are no engine numbers.

## Caveats and next steps

- Small model, short context (256 B training windows: ~43 patches, so the scan covers little that the GDN state
  can't already hold). The block's case is long-range recall the fixed-size GDN state loses; a fair test needs
  longer training windows (1-4 KB) or a recall-heavy eval, ideally at the 10M size on the GPU.
- AdamW, not DeepSeek Muon, to match the flagship rows; one block placement (after main block 2) and one width (64).

Raw rows: `bench.json` (per checkpoint), `runs.json` (configs and training curves).
