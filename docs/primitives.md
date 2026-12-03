# Primitives for a lean train + inference model

Goal: a model that is cheap both to train and to run. This repo is meant to be a collection of building
blocks for the architecture below (prelude → index → looped core → coda → verify). Each block is
testable on its own and has a dense FP reference.

## Status by architecture component

| component | primitive | status | where |
|---|---|---|---|
| Compressed linears | LittleBit low-rank binarized linear (residual paths, STE, SVD+ITQ init) | ✅ | `layers/littlebit.py` |
| | BitNet b1.58 ternary linear (absmean weights, 8-bit activations) | ✅ | `layers/bitnet.py` |
| | Bit-packed export: 1-bit signs (LittleBit), 2-bit codes (BitNet) | ✅ | `inference/packed.py`, `layers/bitnet.py` |
| | Lookup-table (T-MAC style) CPU kernels for packed LittleBit and BitNet decode: AVX-512 / AVX2 / scalar, fused scales | ✅ 5–35× faster than FP32 dense at 1 token | `inference/lut.py`, `inference/lut_kernel.c`, `benchmarks/lut_bench.py` |
| | Helion kernels for packed LittleBit | ✅ interpret mode only, GPU speed unmeasured | `inference/helion_kernels.py` |
| | INT8 h, g, l scales (one FP16 step per vector), straight-through in training, packed + LUT support | ✅ at width 128 and 1 bpw: rank 15 → 23 and weight error 0.72 → 0.66 at equal size; negligible at 2048 (`results/scale_bits_bench.md`) | `layers/littlebit.py` (`scale_bits=8`), `benchmarks/scale_bits_bench.py` |
| | Uneven bpw allocation per layer (calibrated, same total bits; greedy knapsack on Dual-SVID error curves) | ✅ (primitive; 10–15% lower summed layer error on mixed-spectrum layers, but worse end to end on an untrained looped core, so uniform stays the default) | `layers/bpw_alloc.py` |
| Prelude / core mixer | Gated DeltaNet (fixed-size state, FP gates option) | ✅ naive per-token loop | `mixers/recurrent.py` |
| | Other recurrent mixers: Mamba2 (SSD), GLA / RWKV-6 style, xLSTM mLSTM, minGRU | ✅ naive loops, smoke-tested only | `mixers/recurrent.py` |
| | Chunked GDN for training speed (chunkwise WY form, exact vs the naive loop incl. gradients) | ✅ 5–16× faster fwd+bwd, ~3× less memory (`results/gdn_bench.md`) | `mixers/recurrent.py`, `benchmarks/gdn_bench.py` |
| | State carry / rollback API (`initial_state` in, final state out) | ✅ every mixer; conv state not carried (use `conv_size=1`) | `mixers/recurrent.py`, `examples/03_state_rollback.py` |
| Embed | Tied embedding / LM head | ✅ (looped LM) | `models/recurrent_depth.py` |
| | Byte-level input with dynamic patching instead of a tokenizer: BLT entropy patches, H-Net learned chunks | ✅ | `models/byte_latent.py`, `examples/07_byte_level_patching.py` |
| Looped core | Shared-weight block applied N times (prelude / core / coda, input injection, sandwich norm) | ✅ | `models/recurrent_depth.py`, `examples/06_looped_reasoning_lm.py` |
| | Sampled depth + truncated backprop (Huginn); learned exit gate (Ouro) | ✅ | `models/recurrent_depth.py` |
| | Per-loop FP scales (h, g, l) over shared LittleBit signs | ✅ | `layers/loop_scaled.py` |
| | LUT kernels in the looped core: signs packed once, per-loop effective scale sets for the fused kernel | ✅ greedy decode identical to native | `inference/lut.py` (`LUTLoopScaledLinear`), `examples/09_looped_index_lm.py --kernel lut` |
| | Per-loop GDN state (shared weights, FP gates) | ✅ | `models/looped_index.py` |
| | Loop memory: attend over passes 1..i of the same token | ✅ | `mixers/loop_memory.py` |
| | Adaptive exit: freeze a position's state when KL between steps is small, or gate CDF ≥ q | ✅ (full-sequence; no KV-cache sharing across loops yet) | `models/recurrent_depth.py` |
| | Halting for decode, copying state forward into skipped loops' GDN | ✅ (relative state change threshold) | `models/looped_index.py` |
| Index / retrieval | 4-bit K/V cache with GQA (one KV head) | ✅ | `mixers/sparse_index.py` |
| | sign(K) signatures + XOR/popcount scoring | ✅ | `mixers/sparse_index.py` |
| | Block summaries every 64 tokens (shallow from prelude, deep from final loop) | ✅ | `mixers/sparse_index.py`, `models/looped_index.py` |
| | Top-k exact attention with dense fallback when scores are flat | ✅ (inference gathers and dequantizes only the selected rows: one decode step at 64k context is 1.6 ms vs 71 ms masked, `benchmarks/index_bench.py`; training keeps the masked form) | `mixers/sparse_index.py` |
| | Indexer trained to match dense attention (KL on block mass) | ✅ | `mixers/sparse_index.py` |
| Coda | Higher-precision tail layers | ✅ FP GDN coda | `models/looped_index.py` |
| | Sequential MTP heads for k drafts | ✅ | `models/looped_index.py` |
| Verify | k-position parallel verify, accept the longest prefix, roll back index/state | ✅ output identical to greedy (tested) | `models/looped_index.py`, `examples/09_looped_index_lm.py` |
| | Adaptive k from acceptance rate | ✅ | `models/looped_index.py` |
| Decision models (Jev-style) | Stateful blocks, state fork per question, typed readout over tied code rows, per-type temperature | ✅ | `models/decision.py`, `examples/04_decision_model.py` |
| | Proper scoring (log loss, CRPS, Brier), ECE, code-swap flip rate | ✅ | `models/decision.py` |
| | MoE FFN with FP router, per-question halting | ⬜ | |
| Training objectives | LLM-JEPA: JEPA embedding loss next to next-token loss, [PRED]-token predictor, block-causal packing, EMA target, loss dropout | ✅ | `models/jepa.py`, `examples/08_llm_jepa.py` |
| Training | Fabric loop, Muon / DeepSeek Muon, FP warm start → LittleBit conversion, Optuna | ✅ | `train.py`, `training/optim.py`, `training/tune.py` |
| | Staged curriculum (looped FP → LittleBit → index → MTP → halting) with a dense FP reference | ✅ smoke-tested | `examples/09_looped_index_lm.py` |
| Eval | Wall, CPU, peak RSS, RAM, disk for any code block (`Meter`, `size_report`) | ✅ | `measure.py` |
| | Loss vs stored size frontier, full train/inference compare, all examples side by side | ✅ | `benchmarks/` |
| | Long-context recall and multi-hop tasks | ✅ generator; nothing trained long enough to pass them yet | `data.py` (`RecallSource`) |

## What the measurements so far say for this design

- At d_model 128, LittleBit below 1 bpw loses to BitNet b1.58 at matched size (`results/frontier`). The
  FP16 scale vectors cost 16·(in+out)/(in·out) bpw per path, which is 0.25 at 128 wide and 0.008 at 4096.
  Sub-1-bit cores need wide layers, or cheaper scales: INT8 scales (`scale_bits=8`) buy rank 15 → 23 at width 128, 1 bpw.
- A looped core with shared signs and per-loop FP scales fits LittleBit well: the signs are the large
  part and get stored once, and the per-loop scales are what makes each pass different.
- `pack_signs` already produces the bit layout needed for sign(K) signatures, so XOR/popcount retrieval
  can reuse it.

The whole design is assembled in `models/looped_index.py` (`LoopedIndexLM`) and trained stage by stage in
`examples/09_looped_index_lm.py`. Still open: a training run long enough to measure recall, and checking uneven bpw
(`--bpw-alloc greedy`) on a trained model.

## Build order (matches the training stages)

1. Tied embeddings; looped GDN core with a fixed N; loop memory; chunked GDN. Train in FP.
2. LittleBit core with shared signs and per-loop scales; INT8 scales.
3. 4-bit GQA K/V cache, sign signatures, block summaries, top-k retrieval layer, indexer distillation.
4. MTP heads and the verify / rollback loop.
5. Halting for decode.

Every stage needs a long-context recall / multi-hop synthetic task to be measurable, so that task
generator should come first.

## Beyond the lean decoder

| primitive | what it is | status | where |
|---|---|---|---|
| Pocket LM | bytes → exact byte-pair router (space-patching init, capped patches) → the looped index body once per patch → byte decoder, MTP byte drafts with exact verify; every piece a switch | ✅ decode 1.2× (14 MiB) to 1.9× (53 MiB) faster than an FP16 byte LM of equal deployed size with ~6× the parameters; slower at 4 MiB; prefill 4–6× and training 6–12× costlier; quality unmeasured (`results/pocket_bench.md`) | `models/pocket.py`, `examples/10_pocket_lm.py`, `benchmarks/pocket_bench.py` |
| Energy-based thinking | predict by gradient descent on candidate logits under a learned energy (after Energy-Based Transformers, 2025); random steps / step size, Langevin noise, self-verification; GDN backbone once, small energy head per step | ✅ mechanics (energy falls per step; decode 1.5× / 2.5× / 3.8× slower than a plain LM at 1 / 4 / 8 steps) | `models/energy.py`, `examples/11_energy_thinking.py` |
| Hybrid mixer block | GDN + causal attention + short conv + input re-read summed in parallel (one learned gain each), then SwiGLU; re-read always on, or routed by a per-byte gate (skipped below 0.5, keys / values from a 256-row byte table); cached decode for every branch | ✅ always-on re-read has the best lookup loss at 380k; gating opens on every lookup answer but does not beat it (`results/epoch_runs/13_hybrid_vs_oploop.md`) | `models/hybrid.py`, `examples/13_hybrid_lm.py` |
| Post-training | sequence log-probs, sampling, GRPO (group-normalized advantages, KL to reference), DPO | ✅ | `training/preference.py`, `examples/12_shakespeare_tasks.py` |
| Toy Shakespeare data | tiny-shakespeare bytes, 4,400 exactly scored QA pairs, needle / copy / sort / count / who-said / who-answers tasks, a search / next tool over the corpus, DPO pairs | ✅ | `shakespeare.py`, `data/shakespeare/` |

Faster decode for every looped model: `LoopScaledLinear` caches its folded ±1 factors in eval (no re-binarizing per
call), size-1 `ShortConv` is a per-channel scale, and LUT prefill uses low-rank matmuls over signs unpacked once
(no dense FP32 weight per loop). Body step at d=512: 61 → 8 ms.
