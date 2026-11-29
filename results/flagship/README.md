# Flagship edge LM: current best and the runs behind it

`examples/flagship_edge_lm.py` is a living example: its `BEST` config is the model with the lowest CPU and memory
per byte at about equal held-out bits per byte (bpb) found so far. When an experiment beats it, update `BEST` and add a row here.

## Current best (2026-11-29, FineWeb-Edu)

**Plain Gated DeltaNet, d96 x 4 layers, 4 heads, with a width-4 causal conv on q / k / v**, trained from scratch on
~100 MB of FineWeb-Edu at 20 bytes / param, W8A8, run by the standalone Rust CLI (`rust/lilbits_fused/src/bin/lilbits.rs`,
one `.lbm` file, no Python). The conv's last 3 inputs per layer live in the decode state next to the GDN states.

| | **best: plain d96 x 4, conv 4** | plain d96 x 4 | H-Net enc 1x64 / main 4x96 / dec 3x64, conv 4 | H-Net, same, no conv |
|---|---|---|---|---|
| params | 0.51M | 0.51M | 0.74M | 0.73M |
| held-out bpb, W8A8 on the engine | **2.074** | 2.117 | 2.124 | 2.139 |
| decode, 1 thread | 0.013 ms/B (~76K B/s) | 0.012 ms/B | **0.011 ms/B** | 0.012 ms/B |
| prefill, 1 thread | 109K B/s | 128K B/s | **148K B/s** | 134K B/s |
| bundle (weights on disk) | **0.60 MB** | 0.58 MB | 0.87 MB | 0.84 MB |
| process RSS (whole CLI process) | **3.8 MiB** | 3.8 MiB | 4.3 MiB | 4.3 MiB |
| recurrent state | 51 KB | 37 KB | 77 KB | 54 KB |

At the same decode cost as the mixed-corpus best (the H-Net), it is 0.05 bpb better, with 30% fewer weights and 0.5 MiB
less RSS. The H-Net still decodes ~13% faster, but on the plain frontier 0.002 ms/B buys only ~0.02 bpb.
Checkpoint and bundle: `/mnt/project-files/flagship/best_fineweb_plain_d96x4_conv4.{pt,w8a8.lbm}`.

    uv run python examples/flagship_edge_lm.py train runs/flagship/best.pt     # ~25 min on one core
    uv run python examples/flagship_edge_lm.py export runs/flagship/best.pt
    cargo build --release --manifest-path rust/lilbits_fused/Cargo.toml
    rust/lilbits_fused/target/release/lilbits runs/flagship/best.w8a8.lbm --prompt "The water cycle" -n 300 --temperature 0.7

Sample (temperature 0.7, top-k 40, seed 1):

    The water cycles of portion of this discontinuing the discovering to have made up on the concept for mile blocks
    more in the Royal of the world. In a way or species to be currently makes to a mark seems the original composition
    of the network like a survey a result of women think students then at the time of the i

## FineWeb-Edu round (2026-11-29, 20 bytes / param, W8A8 on the engine)

Idle machine, all benches in one pass (median of 3 CLI processes). Raw export results: `fineweb_edu.json`.

| model | params | train bytes / param | linear MACs / byte | bytes / patch | held-out bpb (torch) | W8A8 bpb (engine) | bundle | decode ms / B | decode CPU ms / B | prefill B/s | RSS MiB | train s / step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain GDN d64 x8, 4 heads | 0.45M | 20.0 | 0.44M | 1.00 | 2.1311 | 2.1321 | 0.55 MB | 0.015 | 0.015 | 104,115 | 3.7 | 0.87 |
| plain GDN d96 x4, 4 heads | 0.51M | 20.0 | 0.51M | 1.00 | 2.1160 | 2.1165 | 0.58 MB | 0.012 | 0.010 | 127,567 | 3.8 | 0.62 |
| **plain GDN d96 x4, 4 heads, conv 4** | 0.51M | 20.0 | 0.51M | 1.00 | 2.0737 | 2.0744 | 0.60 MB | 0.013 | 0.015 | 108,622 | 3.8 | 0.57 |
| plain GDN d128 x4, 4 heads | 0.88M | 20.0 | 0.88M | 1.00 | 1.9840 | 1.9850 | 0.99 MB | 0.021 | 0.019 | 85,217 | 4.4 | 0.76 |
| plain GDN d96 x8, 4 heads | 0.99M | 20.0 | 0.99M | 1.00 | 1.9549 | 1.9555 | 1.11 MB | 0.026 | 0.024 | 56,132 | 4.4 | 1.31 |
| plain GDN d160 x4, 4 heads | 1.38M | 20.0 | 1.37M | 1.00 | 1.9034 | 1.9043 | 1.52 MB | 0.033 | 0.034 | 51,890 | 5.0 | 1.08 |
| plain GDN d128 x8, 4 heads | 1.73M | 20.0 | 1.73M | 1.00 | 1.8595 | 1.8605 | 1.91 MB | 0.043 | 0.044 | 41,367 | 5.3 | 1.63 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64 | 0.73M | 20.0 | 0.32M | 5.90 | 2.1379 | 2.1389 | 0.84 MB | 0.012 | 0.010 | 134,106 | 4.3 | 0.54 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | 0.74M | 20.0 | 0.32M | 5.90 | 2.1239 | 2.1245 | 0.87 MB | 0.011 | 0.010 | 148,421 | 4.3 | 0.52 |
| space H-Net (start) enc 1x80, main 4x128, dec 3x80 | 1.23M | 20.0 | 0.50M | 5.90 | 2.0336 | 2.0349 | 1.46 MB | 0.017 | 0.015 | 100,734 | 5.0 | 0.72 |
| space H-Net (start) enc 1x96, main 4x160, dec 2x96 | 1.76M | 20.0 | 0.63M | 5.90 | 1.9966 | 1.9981 | 1.93 MB | 0.020 | 0.019 | 89,869 | 5.5 | 0.67 |
| space H-Net (start) enc 1x96, main 4x160, dec 3x96 | 1.88M | 20.0 | 0.75M | 5.90 | 1.9556 | 1.9570 | 2.06 MB | 0.024 | 0.024 | 77,498 | 5.7 | 0.84 |

- **The H-Net scales, but slower than plain per param.** H-Net 0.73M / 1.23M / 1.88M: 2.139 / 2.035 / 1.957. Plain
  0.51M / 0.99M / 1.73M: 2.117 / 1.956 / 1.860. **At equal decode cost they tie** (H-Net 1.88M 1.957 at 0.024 ms/B,
  plain d96 x 8 1.956 at 0.026), so the H-Net's 1.4x speed edge on the mixed corpus did not carry over.
- Likely reasons (not ablated): the main network holds most of the weights but steps once per ~5.9 bytes, so at
  20 bytes/param it sees only ~3-4 words per param; and the narrow byte decoder has to spell longer words from one main
  vector (5.9 bytes / patch here vs 5.4 on the mixed corpus). Dropping a decoder layer cost 0.04 bpb (1.998 vs 1.957).
- **Conv 4 on q / k / v**: -0.043 bpb on plain d96 x 4, -0.015 on the H-Net. Decode cost: +6% plain, none measurable on
  the H-Net (the engine runs it 16 lanes at a time; a first scalar version cost +27%). Prefill is ~15% slower on plain.
- 4 layers beat 8 at equal cost: d128 x 4 (1.985 at 0.021) vs d96 x 8 (1.956 at 0.026), roughly on one line.

## Mixed corpus round (2026-11-28): the H-Net was best

**Space-patched H-Net of Gated DeltaNet blocks** (`models/space_hnet.py`), trained from scratch, W8A8, run by the
standalone Rust CLI (`rust/lilbits_fused/src/bin/lilbits.rs`, one `.lbm` file, no Python):

    bytes -> embed (64, tied head) -> encoder: 1 GDN block x 64            every byte
          -> main: 4 GDN blocks x 96, one step per word (SpaceByte rule)    ~0.19 steps per byte
          -> decoder: 3 GDN blocks x 64 (input: main output + residual)     every byte

| | best: H-Net (enc 1x64, main 4x96, dec 3x64) | plain GDN d64 x 8 at the same bpb |
|---|---|---|
| params | 0.73M | 0.45M |
| held-out bpb, W8A8 on the engine | **2.158** | 2.163 |
| decode, 1 thread | **0.012 ms/B (~83K B/s)** | 0.017 ms/B (~59K B/s) |
| decode CPU / byte | **0.010 ms** | 0.015 ms |
| prefill, 1 thread | **133K B/s** | 85K B/s |
| linear MACs / byte | **0.33M** | 0.44M |
| bundle (weights on disk) | 0.84 MB | 0.55 MB |
| process RSS (whole CLI process) | 4.3 MiB | 3.8 MiB |
| recurrent state | 54 KB | 33 KB |

Same quality, 1.4x faster decode and 1.6x faster prefill on one core. It costs 0.3 MB more weights and 0.5 MiB more RSS.
Checkpoint and bundle: `/mnt/project-files/flagship/best_hnet_o64m96d3.{pt,w8a8.lbm}` in the project files.

    uv run python examples/flagship_edge_lm.py train runs/flagship/best.pt     # ~35 min on one core
    uv run python examples/flagship_edge_lm.py export runs/flagship/best.pt
    cargo build --release --manifest-path rust/lilbits_fused/Cargo.toml
    rust/lilbits_fused/target/release/lilbits runs/flagship/best.w8a8.lbm --prompt "HAMLET:" -n 240 --temperature 0.7

Sample (temperature 0.7, top-k 40):

    HAMLET:
    The hole of the two bellow them in the content.

    BECKINGHAD IV:
    The copest of them to everybody on the book of the
        offered with a father's cool and the king.

## Setup

- Data: `lilbits.corpus`. FineWeb-Edu round: ~100 MB train / 5 MB test of FineWeb-Edu (`--corpus fineweb_edu`).
  Mixed round: ~10 MB of English: tiny-shakespeare, the NLTK gutenberg books (bible and Moby Dick capped
  at 1 MB each) and NLTK webtext. The last 5% of every document is held out.
- Budget: **20 training bytes per parameter** (`--bytes-per-param 20`, bytes counted as tokens, Chinchilla style),
  capped at 4 epochs. That sets each model's steps: 0.5-1.7 epochs here. Batch 16 x 256 bytes, AdamW lr 3e-3
  cosine, wd 0.01, seed 0, one CPU thread per run, 4 runs in parallel.
- bpb: 64 x 8 x 256 held-out bytes (the same rows for every model), in torch and through the engine (W8A8).
- Speed: `examples/flagship_edge_lm.py bench`, which runs the CLI in 3 fresh processes (median) on one thread.
  Each process does a 512-byte prompt, then 2,048 greedy decode bytes, best of 5. RSS is the whole CLI process.
  Sapphire Rapids-class Xeon VM.
- Single seed. Seed noise on similar runs was 0.01-0.03 bpb (results/fused), so gaps under ~0.03 are not settled.

## Mixed corpus: all runs at 20 bytes / param (W8A8 on the engine)

| model | params | linear MACs / byte | held-out bpb | decode ms / B | decode CPU ms / B | prefill B/s | bundle | RSS MiB |
|---|---|---|---|---|---|---|---|---|
| plain GDN d48 x 8 | 0.26M | 0.25M | 2.443 | 0.015 | 0.015 | 88,844 | 0.43 MB | 3.5 |
| plain GDN d56 x 8 | 0.34M | 0.34M | 2.275 | 0.018 | 0.019 | 72,539 | 0.48 MB | 3.6 |
| plain GDN d64 x 8 | 0.45M | 0.44M | 2.163 | 0.017 | 0.015 | 85,282 | 0.55 MB | 3.8 |
| H-Net enc 1x48, main 4x80, dec 3x48 | 0.48M | 0.20M | 2.354 | 0.011 | 0.010 | 140,108 | 0.70 MB | 4.1 |
| H-Net enc 1x64, main 4x80, dec 2x64 | 0.52M | 0.24M | 2.265 | **0.010** | 0.010 | **173,607** | 0.70 MB | 4.1 |
| **H-Net enc 1x64, main 4x96, dec 3x64** | 0.73M | 0.33M | **2.158** | 0.012 | 0.010 | 133,481 | 0.84 MB | 4.3 |
| H-Net enc 1x80, main 4x96, dec 2x80 | 0.78M | 0.37M | **2.149** | 0.014 | 0.015 | 115,449 | 0.95 MB | 4.5 |
| H-Net enc 1x64, main 4x112, dec 2x64 | 0.85M | 0.30M | 2.196 | 0.011 | 0.010 | 146,329 | 1.09 MB | 4.6 |

All H-Nets use `align="start"`: the main network steps on a word's first byte, as in SpaceByte. W8A8 cost 0.0007-0.002 bpb on every model.

- **At equal speed the H-Net wins clearly.** H-Net 64/80 decodes at 0.010 ms/B with 2.265 bpb. The looped-depth thread's
  plain d64 x 4 on the same corpus (results/looped_cache) also decodes at 0.010 ms/B, with 2.353 bpb.
- **At equal bpb the H-Net is about 1.4x faster** (best row vs plain d64). It needs ~60% more params, so at 20 bytes/param
  it also trains on more bytes (14.6 vs 8.9 MB). Training wall time per run was about the same (0.56 vs 0.84 s/step).
- **Decoder depth beat encoder width.** dec 3x64 (2.158) beat dec 2x64 with a wider main (2.196), and nearly matched
  2x80 (2.149) at lower cost. Widening the main network bought the least.
- Everything fits in ~4 MiB of process memory, and the weights are 0.4-1.1 MB.

## Earlier rounds (kept for the record)

- **Under-trained (1,500 steps = 6 MB, 1-4 bytes/param).** Plain d128 x 8: 2.106 bpb, 0.056 ms/B, 5.5 MiB RSS.
  H-Net enc 2x128, main 6x256, dec 2x128 (6.1M params, 1 byte/param): 2.174 bpb, 0.084 ms/B, 10.6 MiB. "start"
  alignment beat "end" (main step on the trailing space) by 0.015. Too little data for the bigger model, which is why the
  budget is now set in bytes per parameter.

## Not in the flagship (measured elsewhere)

- Speculative / multi-byte decoding: slower on CPU at this size (results/byte_patching.md).
- LittleBit and looped depth: worse at matched quality (results/lean, results/looped_cache).
- Reading the prompt 2-3 times (Just Read Twice): no gain with conv-free GDN blocks, which cannot learn the lookup.
  With a width-4 short conv on q / k / v, the H-Net learns it, and 2 reads raise 1-shot recall from 89% to 98%. The
  conv is now in the engine and in BEST (above). The 2-read prefill is not in the CLI yet
  (results/multipass, example 19).
- Learned (H-Net router) and entropy patches: space patches were cheaper at equal loss (results/byte_patching.md).

## Next

- Multi-thread decode for the H-Net path (the engine's lockstep threads only cover the plain stack).
- int4 / ternary QAT for the main network, which is most of the weights.
- Test whether the H-Net's main network is data-starved: train it at 20 bytes per param of the main network's own
  steps (about 2x the bytes).
- A `--reads 2` prefill flag in the CLI (Just Read Twice, now that the conv lets the model use it).
