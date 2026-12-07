# A pointer network sorts the text before prediction (example 24)

Question: if a pointer network puts the input in a different order before the patch-level network reads it, does a
tiny byte LM predict better at equal params?

Short answer: **no. At ~0.73M params and 20 bytes/param on FineWeb-Edu, no ordering beats text order: not a fixed sort,
not a learned pointer, not a two-pass pointer, not SoftSort, and not at the word-chunk level.** Every arm is within
seed noise of its text-order twin. The byte-block arms vary by ~0.03 bpb between seeds alone (text order: 2.188 vs
2.160). The pointers do learn non-trivial orders (they are never the identity, and they move each byte ~2.5 places).
They cost 1-4% more MACs per byte, and the two-pass readers train 7-11% slower than the chunk baseline that ran beside them. What mattered was where the blocks are cut: space-rule patches
(SpaceHNet and every chunk arm, ~2.105) beat fixed 8-byte blocks (~2.18) by 0.07-0.08 bpb, whatever the order inside.

## Setup

`examples/24_pointer_sort.py`, models in `src/lilbits/models/pointer_sort.py`. Every model is a two-level GDN byte
LM with the flagship H-Net's widths (outer 64, main 96, 4 heads, conv 1). Each was pretrained from scratch on the
FineWeb-Edu train split for 20 bytes per own parameter (batch 16 x 256, ~3,600 steps, ~0.15 epochs). Training used
DeepSeek Muon on the 2D linears, AdamW on the rest, lr 3e-3 with warmup and cosine, on CPU. bpb is measured on
64 x 8 x 256 held-out bytes. Seed 0 unless marked.

**Byte-block arms** (`PointerSortLM`): the text is cut into 8-byte blocks. When a block is finished, its 8 bytes are
put in some order and read by a 1-layer GDN encoder. The encoder's state after the block goes to a 4-layer main GDN,
one step per block. A 3-layer GDN decoder reads the bytes in text order, plus the main output of the last finished
block, and predicts the next byte. Each byte carries a tag for its position in the block, so no order loses
information (the original position IDs are kept and only the reading order changes, as in XLNet).

| arm | order of each block's bytes |
|---|---|
| none | text order (the baseline) |
| sort | by byte value |
| reverse | back to front |
| ptr | learned pointer: slot queries (slot embedding + block mean) point at bytes; Sinkhorn makes a soft permutation; the forward pass uses the hard one (greedy pointer decoding), and straight-through gradients come from the soft one, so training and inference see the same order |
| ptr2 | the same pointer with a **two-pass reader**: a small GDN (width 32) reads the block, then rereads it from the state the first read ended in, so every key has seen the whole block. Bidirectional context from 2 causal passes, with no bidirectional encoder |
| ssort2 | score-then-sort: the two-pass reader gives each byte one score and the block is sorted by it (SoftSort relaxation, straight-through) |

**Chunk arms** (`ChunkPointerLM`): two H-Net levels. Bytes merge into word chunks by SpaceHNet's space rule (align
start, ≤16 bytes, 5.9 bytes/chunk). A 2-layer chunk GDN reads them in text order. Then each finished group of 4 chunks
is reordered by the pointer and read by level 2: a 1-layer encoder over the reordered chunks, then a 1-layer main GDN
once per group. The decoder gets the current chunk's output and the last finished group's output. The chunk arms are
c_none (text order), c_ptr, c_ptr2 and c_ssort2. **hnet** is SpaceHNet with the same widths and total depth, no
reordering.

Tests (`tests/test_pointer_sort.py`) check that no arm leaks future bytes (every prefix's logits are unchanged when
later bytes change), that the batch-1 streaming decoders match the parallel forward, and that the pointers get
gradients.

## Results

| arm | params | bpb | bpb seed 1 | identity share | mean displacement | MACs / byte | train bytes/s | train peak RSS MiB |
|---|---|---|---|---|---|---|---|---|
| none | 728,128 | 2.188 | 2.160 | 1.00 | 0 | 291K | 4,826 | 559 |
| sort | 728,128 | 2.181 | | 0.00 | 2.55 | 291K | 4,899 | 549 |
| reverse | 728,128 | 2.185 | | 0.00 | 4.00 | 291K | 4,633 | 548 |
| ptr | 732,544 | 2.178 | 2.179 | 0.00 | 2.54 | 294K | 4,906 | 558 |
| ptr2 | 737,908 | 2.185 | | 0.00 | 2.70 | 304K | 3,881 | 647 |
| ssort2 | 735,636 | 2.168 | 2.189 | 0.00 | 2.73 | 304K | 3,718 | 666 |
| c_none | 738,336 | 2.105 | | 1.00 | 0 | 296K | 4,163 | 633 |
| c_ptr | 744,704 | 2.113 | | 0.03 | 1.29 | 297K | 4,018 | 636 |
| c_ptr2 | 750,068 | 2.105 | | 0.03 | 1.29 | 298K | 3,987 | 663 |
| c_ssort2 | 746,900 | 2.105 | | 0.03 | 1.20 | 298K | 3,956 | 676 |
| hnet (SpaceHNet) | 731,712 | **2.104** | | | | 310K | 4,796 | 665 |

The two-seed means are none 2.174, ptr 2.178 and ssort2 2.178. Train throughput was measured with 5-6 runs sharing
4 cores, so compare it only within a round: none / sort / reverse / ptr / hnet ran together, and so did ptr2 /
ssort2 / chunk arms. Mean displacement is the average |slot - original position| (a random order of 8 gives 2.6; of
4 chunks, 1.25). The pointers' "same element in this slot in every block" share was 0.15-0.45, so the orders depend
on content and are not one fixed shuffle.

Inference was batch 1, 1 thread, PyTorch eager, median of 3 runs on an idle machine. Encode is a parallel forward
over 4,096 bytes. Decode streams 2,048 bytes one at a time, carrying states. Python overhead dominates the eager
decode, and repeats vary by ±20%, so MACs per byte is the reliable cost column. A Rust engine port would be needed for
real decode numbers. Every arm's fixed decode state is 52 KB in FP32.

| arm | encode bytes/s | decode bytes/s | decode CPU ms / byte | infer peak RSS MiB |
|---|---|---|---|---|
| none | 26,144 | 818 | 1.28 | 54 |
| sort | 23,806 | 658 | 1.62 | 56 |
| reverse | 23,540 | 754 | 1.41 | 54 |
| ptr | 21,965 | 625 | 1.72 | 54 |
| ptr2 | 23,556 | 627 | 1.70 | 57 |
| ssort2 | 21,718 | 554 | 1.92 | 56 |
| c_none | 24,659 | 576 | 1.86 | 55 |
| c_ptr | 23,226 | 483 | 2.21 | 58 |
| c_ptr2 | 22,845 | 526 | 2.04 | 58 |
| c_ssort2 | 20,644 | 539 | 1.98 | 57 |
| hnet | 20,309 | 520 | 2.04 | 55 |

## Reading

- **Order inside a block does not matter here.** With position tags every order is lossless, and a 1-layer GDN
  encoder can summarize 8 bytes (or 4 chunks) equally well in any of them. Even the order chosen to be easy (ptr) and
  the one built to be hard (reverse) tie.
- **The pointers learn content-dependent orders but no gain.** Straight-through Sinkhorn and SoftSort both train
  stably, and their orders are far from the identity. The next-byte loss gives no signal that pulls them toward a
  better order. A two-pass reader (bidirectional context for ~10K extra MACs/byte) does not change that.
- **Cutting at word boundaries is the lever.** The space-rule models (hnet and all chunk arms) beat the fixed 8-byte
  blocks by 0.07-0.08 bpb at lower or similar MACs. Adding a second level on top of chunks (c_none) ties SpaceHNet at
  4% fewer MACs/byte, which may be worth a look at larger scale on its own.

## Reproduce

```bash
for m in none sort reverse ptr ptr2 ssort2 c_none c_ptr c_ptr2 c_ssort2 hnet; do
  uv run python examples/24_pointer_sort.py --mode train --models $m --bytes-per-param 20 --ckpt runs/ps/$m.pt
done
uv run python examples/24_pointer_sort.py --mode test --ckpt runs/ps/ptr.pt
uv run python examples/24_pointer_sort.py --mode infer --gen 2048 --prompt 4096 --ckpt runs/ps/ptr.pt
```

Each training run takes ~50 min on one CPU core. Raw metrics: `runs.json` (seed 0: train / test / infer / size),
`seed1.jsonl`, `timing_raw.txt` (3 infer repeats).
