# Qwen Sparse Attention vs dense attention vs MSA (example 20)

Question: Qwen3.8-Flash-Next (the Qwen4 architecture preview, Aug 2026) replaces full attention in a 3 GDN : 1 attention
hybrid with **Qwen Sparse Attention (QSA)**. Example 17 found MiniMax Sparse Attention (MSA) lost to dense attention at
our context lengths. Does QSA do better, and is any attention layer worth adding to the flagship?

Short answer: **QSA is the best sparse attention we have tried, and it matches dense attention on bpb, but at
0.5M params and 512-byte training windows nothing beats the plain GDN flagship on the things that matter most
(CPU and memory).** At matched params the gaps are within one-seed noise: QSA ties dense (-0.003 to +0.006 bpb) and
beats MSA by 0.009 to 0.035. QSA's indexer learns to track the main attention 8-10x more closely than MSA's (index KL
~0.09 vs 0.66-0.88, 8-10x lower). On decode, sparse attention only pays past ~4-8K bytes of context. At 128K bytes, a QSA step costs
0.97 ms against 3.65 ms dense and 2.16 ms MSA, and its indexer cache is 1/4 of MSA's. But GDN alone has no growing
cache at all.

## What QSA is (as implemented, `src/lilbits/models/qsa.py`)

From "On the Design of Qwen3.8-Next Architecture" (arXiv 2608.30320) and Qwen's release notes:

- **Micro-blocks of r = 4 tokens.** MSA uses 128-token blocks and DeepSeek's DSA single tokens.
- **Keys are compressed before scoring.** The indexer key head's outputs are mean-pooled per block, RMSNorm'd and
  RoPE'd at the block's first position, so the indexer reads one key per 4 bytes. MSA scores every token and max-pools
  the scores.
- **MQA indexer.** H_idx RMSNorm'd query heads with partial RoPE and one shared key. Score = sum over heads of
  ReLU(q·k_block). The indexer picks one block set per query for all heads (MSA picks one per GQA group).
- **Block-causal.** Only complete blocks are candidates, and the query's own micro-block is always attended.
- **Indexer trained by KL** to the main attention, summed over heads, max-pooled per block and renormalized. Dense
  attention + KL for the first 20% of steps, then sparse with the KL over the selected blocks.

Byte-scale settings: r = 4 (the paper's value), 15 selected blocks + the own block = at most 64 attended bytes, the
same budget as example 17's MSA (4 blocks of 16 bytes, own included). The indexer has 2 heads x 32 dims with RoPE on
16 (the paper uses 128 dims with RoPE on 64). My own choices where the paper is silent: scores are scaled by
1/sqrt(d_idx), ties at ReLU = 0 go to the more recent block, and the indexer reads detached inputs (as in example 17),
so its loss never reaches the backbone.

## Setup

`examples/20_qsa.py`. FineWeb-Edu (`--corpus fineweb_edu`, ~100 MB train). Every model trains on **20 bytes per
own parameter** (about 10 MB, a tenth of an epoch, no repeats), batch 8 x 512 bytes, AdamW 3e-3, warmup + cosine.
Held-out bpb comes from 32 x 8 windows of 512 bytes from FineWeb-Edu's own test split. One seed.

- **Qwen layout at flagship size** (d96, 4 layers, ~0.5M params): `flag` is the flagship BEST (plain GDN d96 x 4, conv 4),
  retrained here at 512-byte windows. `q_dense`, `q_msa` and `q_qsa` use 3 of the flagship's GDN blocks + 1 attention
  block (4 heads, 2 K/V groups, its own SwiGLU).
- **Example 17's looped hybrid** (d160, ~494K params): one GDN + attention + SwiGLU block looped 1-6x (random per step),
  with K/V written once per byte at loop 0. Here it is trained at batch 8 rather than example 17's batch 4, so it gets
  half the steps on the same bytes. Its bpb is therefore worse than example 17's 2.140, but the same for all three.
- Decode: batch 1, PyTorch eager, 1 thread, 256 greedy bytes after a 512-byte and after a 4,096-byte prompt, prefill
  excluded, 3 fresh processes. Intel Xeon, 4 vCPUs, idle machine.

## Results

| model | params | held-out bpb | sparsity off at test | index KL (end) | decode ms/B at 768 / 4,352 B context | cache growth per context byte (FP16) | fixed state |
|---|---|---|---|---|---|---|---|
| **q_dense** (3 GDN + dense) | 502K | **2.104** | | | 3.4-4.0 / 3.4-3.6 | 192 B | 27 KB |
| **q_qsa** (3 GDN + QSA) | 502K | 2.110 | 2.114 | **0.086** | 3.8-4.1 / 3.6-4.5 | 208 B | 27 KB |
| flag (4 GDN, conv 4) | 512K | 2.113 | | | **3.4-3.6 / 3.4-3.7** | **0** | 37 KB* |
| q_msa (3 GDN + MSA) | 502K | 2.119 | 2.121 | 0.66 | 3.5-3.9 / 3.9-4.2 | 256 B | 27 KB |
| **hyb_qsa** (looped, QSA) | 494K | **2.182** (4 loops) | 2.194 | **0.088** | 5.1-5.5 / 5.1-5.7 | 336 B | 100 KB |
| hyb_dense (looped, dense) | 494K | 2.185 (4 loops) | | | 3.9-4.5 / 4.5-4.7 | 320 B | 100 KB |
| hyb_msa (looped, MSA = ex 17 hyb) | 494K | 2.217 (4 loops) | 2.224 | 0.88 | 4.8-5.7 / 4.9-5.5 | 384 B | 100 KB |

\* plus the conv history (3 inputs x 3 convs per layer) in the engine. Looped models: bpb at 1 / 2 / 3 / 4 / 6 test loops:
hyb_qsa 2.345 / 2.208 / 2.186 / **2.182** / 2.192, hyb_dense 2.320 / 2.207 / 2.187 / **2.185** / 2.195,
hyb_msa 2.397 / 2.248 / 2.222 / **2.217** / 2.227. Raw numbers: `runs.json`.

### Attention step alone vs context (`benchmarks/qsa_attn_step.py`, d96, 1 thread, `attn_step.jsonl`)

| context bytes | dense ms | MSA ms | QSA ms | K/V cache | MSA index keys | QSA index keys |
|---|---|---|---|---|---|---|
| 512 | **0.14** | 0.26 | 0.33 | 96 KB | 32 KB | 8 KB |
| 2,048 | **0.22** | 0.31 | 0.33 | 384 KB | 128 KB | 32 KB |
| 8,192 | 0.47 | 0.43 | **0.36** | 1.5 MB | 512 KB | 128 KB |
| 32,768 | 1.10 | 0.80 | **0.52** | 6 MB | 2 MB | 512 KB |
| 131,072 | 3.65 | 2.16 | **0.97** | 24 MB | 8 MB | 2 MB |

## What this means

- **QSA fixes what made MSA lose.** At the same budget of 64 attended bytes, QSA ties dense attention on bpb in both
  layouts, while MSA costs 0.015 (stack) to 0.032 (looped). The difference is the indexer. QSA scores pooled 4-byte
  blocks with a ReLU-sum MQA indexer, and its KL to the main attention ends 8-10x lower than MSA's. Sparsity-off at test
  time makes QSA slightly *worse* (+0.004 / +0.012), so the model has adapted to its own selection.
- **QSA is also the cheapest sparse decode, and its index memory is 1/r.** The indexer reads one key per 4 bytes, so its
  cost grows 4x slower than MSA's. Per step it beats MSA somewhere between 2K and 8K bytes of context and is 2.2x faster at 128K, and its
  index cache is 1/4 of MSA's (8 B/byte vs 64 B/byte at d_idx 32). Against dense, QSA wins from ~4-8K bytes and is 3.8x
  faster at 128K. Below 2K bytes, dense is 1.5-2.3x faster per step, because top-k and gather cost more than reading
  the whole cache.
- **For the flagship's priorities, plain GDN still wins.** The best attention model (q_dense) is 0.009 bpb better than
  the flagship, which is inside one-seed noise (0.01-0.03 in example 15). It adds 192 B of FP16 cache per context
  byte (0.8 MB at 4K bytes, 25 MB at 128K) against the flagship's fixed ~37 KB. The attention layer is not in the Rust
  engine, and end-to-end PyTorch decode here is per-op overhead (3-5 ms/B, against 0.013 ms/B for the flagship on the
  engine), so these decode columns rank the models but say nothing about engine speed.
- **If we ever need attention** (long-context recall, the looped hybrid where attention made looping pay), QSA is the
  sparse attention to use. It costs nothing in bpb next to dense, and from ~8K bytes it is the fastest and smallest.

## Not tested
- Several seeds. Every bpb gap here except MSA's in the looped layout is within example 15's seed noise.
- Long-context quality, such as needle recall (example 12) at 8K+ bytes, where sparse vs dense vs GDN should actually
  differ. Training windows here are 512 bytes.
- QSA in the Rust engine, W8A8. Block sizes other than 4 and other budgets.
- The paper's indexer-only warmup (indexer trained alone on a frozen, already dense-trained model). Here the backbone
  and indexer train together from scratch.

## Reproduce

    for m in flag q_dense q_msa q_qsa hyb_dense hyb_msa hyb_qsa; do
      uv run python examples/20_qsa.py --mode train --models $m --bytes-per-param 20 --ckpt runs/qsa/$m.pt
      uv run python examples/20_qsa.py --mode test --eval-batches 32 --ckpt runs/qsa/$m.pt
      uv run python examples/20_qsa.py --mode infer --gen 256 --ckpt runs/qsa/$m.pt
    done
    uv run python benchmarks/qsa_attn_step.py

Training took 50-80 min per model at 1 thread with 4-6 runs sharing 4 cores. The looped models took 1.7-2.0 s/step,
the stack models 1.0-1.3 s/step. Within a wave, the sparse models trained 5-15% slower per step than dense
(index scores + KL).
