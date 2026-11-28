# Looped depth over MiniMax Sparse Attention (example 17)

Question: example 15 found that looping a GDN block buys little, because every loop only sees its own compressed
state. If the looped core is instead an attention block that reads a K/V cache **sparsely** (MiniMax Sparse
Attention, arXiv 2606.13392), each loop can fetch different context blocks. Does that make looping pay off, and what
does it cost against a plain GDN stack?

Short answer (first design): **no, at this scale.** Sparse looped attention was the worst model in the comparison. Looping dense
attention 3x gained 0.022 bpb over 1 loop but only tied a plain GDN stack with the same params, at about 1.5x its
decode time and with a cache that grows with context. Training sparse cost about 0.05 bpb compared with dense, and the
indexer never learned to match the main attention well (index KL ~1.1 nats at the end). One seed.

Second design (below): looping one wide GDN+MSA block, example 15's recipe, works much better. Attention makes
the loop worth 0.02-0.05 bpb over looped GDN at the same params, and dense looped GDN+attention comes within 0.013 of
plain GDN on the mixed corpus, but plain GDN is still best there and about 3x faster to decode. On fineweb-edu at
~500K params, looped GDN + dense attention is the best model, 0.014 bpb ahead of plain GDN (within seed noise), at
about 3.5x plain's decode time. Sparse MSA stays about 0.03 bpb behind dense everywhere.

## Setup

`examples/17_looped_msa.py`, model in `src/lilbits/models/looped_msa.py`.

- msa_l3: embed, 2 GDN blocks (prelude), then one shared core looped 3x: MSA attention over a K/V cache plus SwiGLU,
  with a learned per-loop embedding. K, V and the index keys are written to the cache once per byte from the
  prelude output, so a loop costs Wq, Wq_idx, Wo and the MLP plus the attended keys, never another K/V projection.
- MSA as in the paper: one index query head per GQA group (2 groups, 4 heads, head dim 32), one shared index key
  head (d_idx 32), token index scores max-pooled per key block, top-k blocks per query and group with the query's own
  block forced. The index branch is trained by KL to the group-averaged, detached main attention, with stop-gradient
  on its inputs. Dense attention + KL for the first 20% of steps (the paper's warmup), then sparse.
- Byte-scale sizes: block 16 bytes, k = 4, so at most 64 of up to 512 cached bytes per query (mean 53.5 in training).
- msa_l1: the same model, 1 loop. dense_l3: msa_l3 with dense attention throughout. gdn_p: plain GDN at matched
  params (3 layers). gdn_c: plain GDN with 5 layers, the same block applications per byte as msa_l3.
- Width 128. **20 bytes per parameter** (Chinchilla's 20 tokens/param, bytes as tokens): msa_l3 has 650K params, so
  every model trains on the same 13.0 MB (3172 steps x 8 x 512 bytes, 1.31 epochs of the ~10 MB `lilbits.corpus`
  train split). gdn_c has more params, so it sees 11.9 bytes/param.
- Held-out bpb: 16 x 8 windows of 512 bytes from the test split. Decode: batch 1, PyTorch eager, 1 thread, 256 greedy
  bytes after a 512-byte prompt, prefill excluded, 3 fresh processes. Intel Xeon 2.1 GHz, 4 vCPUs, 2 MB L2 per core.

## Results

| model | params | bytes/param | held-out bpb | decode ms/B | CPU ms/B | memory that grows with context |
|---|---|---|---|---|---|---|
| gdn_c (5 GDN) | 1.10M | 11.9 | **2.008** | 2.8-3.2 | 3.1-3.5 | none (80 KB state) |
| dense_l3 | 650K | 20 | 2.034 | 2.4-3.3 | 2.6-3.6 | 320 B/byte K/V + index keys (FP16) |
| gdn_p (3 GDN) | 671K | 19.4 | 2.040 | **1.9-2.1** | **2.0-2.2** | none (48 KB state) |
| msa_l1 | 649K | 20 | 2.056 | 2.1-2.7 | 2.3-3.0 | 320 B/byte |
| msa_l3 | 650K | 20 | 2.085 | 3.8-4.3 | 4.1-4.7 | 320 B/byte |

msa_l3 at other test-time loop counts: 1: 2.312, 2: 2.117, **3: 2.085**, 4: 2.100, 5: 2.134 (no extrapolation past the
trained depth). msa_l3 with sparsity switched off at test time: 2.077, so the selection itself costs only 0.008; most of
the 0.05 gap to dense_l3 comes from training under sparse attention.

Peak process RSS for infer was 850-877 MiB for every model, nearly all torch and the corpus; the MSA models used
about 25 MiB more than GDN.

## What this means
- Looping attention adds a little quality (dense_l3 beats msa_l1 by 0.022), but not more than spending the same
  params on GDN layers does (gdn_p 2.040). That matches example 15: at 20 bytes/param, looping helps per stored
  parameter at best slightly, and never on decode time.
- Sparsity doesn't help here and can't on CPU decode. At 512-768 bytes of context, a dense pass over the whole cache
  is cheaper than the index scores + top-k + gather, so msa_l3 decoded slower than dense_l3. MSA pays off when the
  context is far longer than k x block (the paper's 1M tokens vs a 2,048-token budget). Byte LMs on this CPU don't
  get there, and GDN's fixed state already makes decode cost independent of context length.
- Decode is weight-bandwidth bound, and these timings are PyTorch eager, so they are mostly per-op overhead (a few
  ms/B, against 0.01-0.03 ms/B for example 15's models in the fused Rust engine). The ordering is meaningful, the
  absolute numbers are not. Attention isn't in the Rust engine, so no engine numbers here.

## Second try: one wide looped GDN+MSA block (example 15's recipe)

Example 15 found what makes looped GDN pay: loop ONE wide block with its own GDN state per loop, and train with a
random loop count so depth is chosen at test time. The first design above looped only a small attention core after
a 2-block prelude that held most of the params. So the second design loops the whole block:

- hyb: one block = GDN (own recurrent state per loop) + MSA + SwiGLU, looped 1-6 times (random per training step),
  the byte embedding re-injected each loop through a zero-init projection (Huginn-style; example 15 is testing the
  same thing on GDN). K, V and index keys are written once per byte at loop 0, and every loop reads them with its
  own queries. Same MSA settings as above (block 16, k 4, 20% dense warmup with KL).
- hyb_dense: hyb with dense attention. rgdn: the same looped block without attention, widened to the same params.
  plain2: plain 2-layer GDN, widened to the same params.
- Width 128 (hyb 325K params). Each model trains on 20 bytes per its own parameter (6.5-6.8 MB, 4 x 512-byte
  windows per step, under one epoch of the mixed corpus). Same eval and decode setup as above.

| model | params | width | best held-out bpb (loops) | bpb at 1 / 2 / 3 / 4 / 6 / 8 loops | decode ms/B at 1 / 4 / 6 loops |
|---|---|---|---|---|---|
| plain2 | 334K | 108 | **2.250** | | **1.2-1.9** |
| hyb_dense | 325K | 128 | 2.263 (4) | 2.420 / 2.291 / 2.267 / 2.263 / 2.276 / 2.299 | 1.3-1.5 / 4.5-5.1 / 6.5-7.5 |
| hyb | 325K | 128 | 2.292 (4) | 2.453 / 2.320 / 2.296 / 2.292 / 2.303 / 2.322 | 1.6-1.7 / 5.6-6.1 / 8.6-9.4 |
| rgdn | 330K | 144 | 2.316 (4) | 2.558 / 2.368 / 2.327 / 2.316 / 2.321 / 2.341 | 0.5-0.7 / 2.6-2.7 / 3.6-4.2 |

- **Attention is what makes the loop worth something.** At the same params, adding MSA to the looped block gains
  0.024 bpb (sparse) or 0.053 (dense) over looped GDN alone, and the gap is there at every loop count. Looped
  GDN+dense attention at 4 loops comes within 0.013 of plain GDN, against 0.066 for looped GDN alone.
- **Plain GDN still wins**, on bpb and on speed (about 3x faster than hyb_dense at 4 loops). One seed. Example 15's
  seed noise was 0.01-0.03, so hyb_dense vs plain2 is within noise, but the decode gap is not.
- **Sparse still costs about 0.03 bpb** compared with dense, and still decodes slower at 768 bytes of context. The
  indexer did better this time (KL 0.66 at the end, against 1.1), and switching sparsity off at test time made the
  sparse-trained model slightly worse (2.297 at 4 loops), so the model has adapted to its selection.
- Depth behaves as in example 15: most of the gain by 3-4 loops, worse past the mean trained depth even with
  input injection.
- Memory: each loop keeps its own GDN state (16 KB per loop at d128), and hyb/hyb_dense add a 320 B/byte cache.

Reproduce:

    for m in hyb hyb_dense rgdn plain2; do
      uv run python examples/17_looped_msa.py --mode train --models $m --d 128 --batch 4 --bytes-per-param 20 \
          --ckpt runs/$m.pt
      uv run python examples/17_looped_msa.py --mode test --ckpt runs/$m.pt
      uv run python examples/17_looped_msa.py --mode infer --gen 256 --ckpt runs/$m.pt
    done

### On the 100 MB fineweb-edu corpus

The same four models at width 160 (hyb 494K params), trained on `--corpus fineweb_edu` (FineWeb-Edu bytes from the
corpus loader in PR #1, 100 MB train, 5 MB held-out from the validation split), 20 bytes per own parameter
(9.7-10.1 MB, a tenth of an epoch, no repeats). Held-out bpb on fineweb-edu's own test split:

| model | params | width | best held-out bpb (loops) | bpb at 1 / 2 / 3 / 4 / 6 / 8 loops | decode ms/B at 1 / 4 / 6 loops |
|---|---|---|---|---|---|
| hyb_dense | 494K | 160 | **2.140** (4) | 2.269 / 2.162 / 2.143 / 2.140 / 2.149 / 2.167 | 1.1-1.8 / 4.7-4.9 / 7.2-7.7 |
| plain2 | 490K | 132 | 2.154 | | **1.2-1.4** |
| rgdn | 503K | 180 | 2.155 (4) | 2.470 / 2.208 / 2.165 / 2.155 / 2.161 / 2.181 | 0.8 / 2.6-3.5 / 3.5-4.6 |
| hyb | 494K | 160 | 2.174 (4) | 2.326 / 2.201 / 2.178 / 2.174 / 2.182 / 2.201 | 1.7-1.9 / 5.5-5.8 / 8.1-8.8 |

- At this size and data, looped GDN with dense attention is the best model: 0.014 bpb better than plain GDN at the
  same params. That is inside example 15's seed noise (0.01-0.03), and it costs about 3.5x plain's decode time at 4
  loops. Looped GDN alone ties plain GDN (2.155 vs 2.154), so looping alone pays more here than on the mixed corpus.
- Attention still adds 0.015 bpb (dense) over looped GDN alone. Sparse MSA is still 0.034 worse than dense and
  slower to decode at 768 bytes of context; index KL ended at 0.74.
- Training took ~85 min for the looped models (4 in parallel on 4 cores); doubling params at 20 bytes/param is ~4x that.

Reproduce: the commands above with `--corpus fineweb_edu --d 160` (needs the fineweb_edu source in
`lilbits.corpus`).

## Not tested
- Several seeds (example 15 measured 0.01-0.03 bpb seed noise, so the msa_l1 vs gdn_p gap is within noise; the
  msa_l3 gap is not).
- Long-context tasks (needle recall, example 12) where attention over far context should beat a fixed GDN state.
- A longer dense warmup or a larger k: the indexer's KL stayed high, so better selection may close part of the
  sparse-vs-dense gap.

## Reproduce
    for m in msa_l3 msa_l1 dense_l3 gdn_p gdn_c; do
      uv run python examples/17_looped_msa.py --mode train --models $m --d 128 --bytes-per-param 20 --ckpt runs/$m.pt
      uv run python examples/17_looped_msa.py --mode test --ckpt runs/$m.pt
      uv run python examples/17_looped_msa.py --mode infer --gen 256 --ckpt runs/$m.pt
    done
