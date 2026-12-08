# 8 main heads (head dim 40) vs the 5-head space 10M base (2026-12-08)

Same recipe as the space base (enc 1 / dec 3, main 7 x 320, Muon pretraining), only `heads_main` 5 -> 8. Then the
agent pipeline: 3a general SFT, 3b check + repair SFT, GRPO 400 (Muon, repeat cost 1.0).

| | WikiText test bpb | 3b acc L0/L1/L2/L3 | GRPO acc L0/L1/L2/L3 |
|---|---|---|---|
| 5 heads (runs/10m_rep) | 1.384 | 54 / 45 / 37 / 30 | 76 / 49 / 41 / 26 |
| 8 heads (runs/par/h8) | 1.389 | 58 / 48 / 30 / 22 | 71 / 54 / 39 / 36 |

Paired McNemar after GRPO (compare_h8.log): L0 p = 0.12, L1 p = 0.15, L2 p = 0.66 (ties), L3 +9 points p = 1e-4.
Pretraining step time about 10-15% slower on the GPU (smaller heads).

Engine (W8A8, batch 1, 2 KB prompt, 1,024 greedy bytes, best of 5, idle machine, i9-13900KF, threads not pinned;
`engine_heads_bench.py`, bench_heads.log), decode us/B:

| threads | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| 5 heads | 106.5 | 71.8 | 61.8 | 59.5 | 118.1 | 121.4 | 118.7 |
| 8 heads | 107.2 | 70.3 | 60.6 | 56.2 | 120.4 | 144.7 | 173.9 |

More heads did not fix the scaling: both peak at 4 threads and fall off a cliff at 5. The engine does not pin its
threads, and lockstep waits for the slowest one, so the likely cause is threads landing on E-cores / being migrated,
not the head split. Quality: 8 heads is free (ties at L0-L2, better on unseen L3).

## Thread budget, not head count (follow-up)

Inside WSL every vCPU runs equally fast alone (no visible P/E split; the host scheduler places vCPUs), so threads
cannot be pinned to P-cores from the guest. Pinning the process to 8 vCPUs with 8 main + 4 byte-layer threads made it
far worse (8 heads: 7.8 ms/B): too many spinning threads for the cores. The cliff is the total thread count: the
byte layers had `outer_threads = threads` (capped at 4), so main 5 + outer 4 = 9 spinning threads > 8 P-cores.
With the byte layers on 1 thread (decode us/B):

| main threads | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| 5 heads | 56.9 | 52.2 | 50.7 | 49.6 | 51.8 |
| 8 heads | 50.2 | 51.3 | 50.4 | **48.0** | 54.4 |

No cliff. Best 48 us/B (20.8 KB/s), 2.2x the single thread; past 4-5 main threads the sequential per-byte encoder /
decoder dominates. Byte-layer threads do not help decode (4 + 4 threads: 56-60 us/B).

## Engine fix (same day)

The real cause of the cliff: `pool::get(n)` kept one process-wide pool and recreated it whenever n changed. The main
stack (min(threads, heads)) and the per-byte stacks (min(threads, 4)) ask for different n once threads > 4, so the
pool spawned and tore down its threads several times per byte. Now the pool only grows and each caller runs on its
first n threads (`PoolN`), and a single decode byte runs the per-byte stacks on one thread (prefill blocks still
use outer threads). Default config (outer = threads), us/B:

| threads | 1 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| 5 heads prefill / decode | 24.4 / 104.4 | 12.7 / 54.9 | 12.3 / 49.9 | 12.2 / 49.4 | 12.5 / 53.2 | 12.6 / 56.1 |
| 8 heads prefill / decode | 23.6 / 105.6 | 13.5 / 51.1 | 12.6 / 53.7 | 12.7 / 49.2 | 12.7 / **47.5** | 13.1 / 48.3 |

No cliff; prefill 81 KB/s and decode ~21 KB/s at 6-8 threads (2.2x decode, 2x prefill vs 1 thread). Past ~5 threads
decode is bound by the sequential per-byte encoder / decoder.

Note on the decode numbers above: the SFT checkpoints decode into puzzle-like digit strings after any prompt
(2.4 bytes per main step), so their per-byte cost is ~2x prose. On the pretrained checkpoints with a 2 KB WikiText
prompt (~5 bytes per main step), decode us/B at 1 / 4 / 6 / 8 threads: 5 heads 62.9 / 44.5 / 41.6 / 45.2, 8 heads
59.2 / 39.5 / **38.8** / 39.1 (25.8 KB/s); prefill 26 -> 13 us/B. Same peak as before the fix (~25 KB/s at 4 threads),
now holding at 6-8 threads instead of collapsing.

## Range-parallel prefill (`FusedHNet(..., ranges=n)`, `stack_ranges` in lib.rs)

Each prefill block's rows are split into n ranges, one thread each. The GDN update is affine in the state
(S_t = decay_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T), so a range runs from a zero state while tracking
A_t (dk x dk) and c_t = A_t^T q_t; the start states are chained on one thread and each range adds S0^T c_t to its
pre-norm outputs. Layer by layer, so the next layer sees exact inputs; the short conv reads the previous range's raw
rows. Exact in f32 (max logit difference 4e-5 vs sequential, test_range_parallel_prefill_matches_sequential). With
W8A8 the ~1e-5 reordering differences sometimes flip an int8 activation rounding: 16 KB WikiText bpb 1.3670 vs 1.3664.

8-head pretrained model, 32 KB WikiText slice, KB/s (best of 3, idle machine):

| prompt | heads split, 8 threads (block 256) | ranges 4 | ranges 6 | ranges 8 (block 4096) |
|---|---|---|---|---|
| 2 KB | 79 | 63 | 95 | 90 |
| 8 KB | 83 | 64 | 76 | 104 |
| 32 KB | 77 | 60 | 72 | 92 |

Only +15-25%. Single thread is 42-43 KB/s, ranges 2 is 38 KB/s: a tracking range costs ~2.3x a sequential one. So
the GDN recurrence (scalar head_step, dk^2 per head per byte) is ~40% of single-thread prefill, not the ~5% assumed,
and tracking A triples it. The machine itself scales: 8 independent single-thread prefills run at 37 KB/s each
(296 KB/s total). Next lever: a chunked (WY / UT) recurrence that turns the per-byte dk^2 updates into small matmuls;
it speeds up the sequential path and makes the range correction cheap.

### Update: faster state kernels and the denormal fix (same day)

Per-phase timing of single-thread prefill (32 KB) showed the GDN recurrence at 35% (291 ms of 842), the matmuls at
~60% and already near the int8 peak. Two fixes:

1. State kernels in SIMD with 8-wide column blocks accumulated together (the read pass was bound by FMA latency):
   a head step at head size 32 went from 132 to 109 ns, a tracked step from 274 to 171 ns; reductions (dot, rms, L2
   norm) use 8 partial sums. Single thread 39-43 -> 46-49 KB/s.
2. The tracked map A_t (a product of decays and contractions) runs into denormal floats a few hundred rows into a
   range, which made tracked rows ~4x slower. Tracking stops per head once every entry of A is below 1e-20 (the start
   state no longer reaches the outputs), and the correction is skipped from that row on.

Prefill KB/s, 8-head pretrained model, WikiText (prefill_ranges_bench.py, best of 3, idle machine):

| prompt | 1 thread | heads split, 8 threads | ranges 4 | ranges 8 (block 4096) |
|---|---|---|---|---|
| 2 KB | 48 | 88 | 128 | 185 |
| 8 KB | 49 | 93 | 135 | **222** |
| 32 KB | 47 | 90 | 135 | **220** |
| 128 KB | 48 | 92 | 136 | **216** |

Ranges 8 is 2.4x the head split and 4.6x one thread, flat from 8 to 128 KB. Exactness unchanged (f32: max logit
difference 3.5e-5 vs sequential; W8A8 bpb 1.3670 vs 1.3663 from int8 rounding flips). A chunked (WY/UT) recurrence
was not needed for this.
