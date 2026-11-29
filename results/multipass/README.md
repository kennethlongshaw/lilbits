# Example 19: multi-pass prompt reading (Just Read Twice, Arora et al. 2024, arXiv:2407.05483)

A recurrent model has to choose what to keep in its fixed-size state when it reads each byte, before it knows what
will be asked. Reading the prompt again with the state from the first read lets it store things knowing what comes
later. This is the recurrent analog of example 16's sleep, and it costs prompt bytes only: decode speed and state
size do not change (`examples/19_multipass_prompt.py`).

    stream (N reads)   prompt SEP prompt SEP ... prompt continuation        (SEP = 0x1E, never in the corpus)

**Result (updated): with the flagship's conv-free GDN blocks, re-reading does nothing, because the model cannot do
the lookup at all. With a width-4 short conv the H-Net learns it, and reading the prompt twice at inference raises
1-shot recall from 89% to 98% (see the short-conv section). The rest of this paragraph covers the conv-free runs.** None of the from-scratch models learned
example 16's few-shot lookup in 20 bytes per parameter, with or without repeated prompts. Reading the prompt
2-3 times at inference adds only 1-2 points of recall to a model that has not learned the lookup. It does not
help text, and it costs N times the prefill. Training with repeated prompts made recall and text slightly
*worse* (by 0.01 bpb), at 1.6-1.8x the training compute per step.

## Setup

- Models: the flagship's `BEST` H-Net (enc 1x64, main 4x96, dec 3x64; 731,712 params) and plain GDN d64 x 8
  (445,184 params), the flagship table's baseline at the same bpb. Both were trained from scratch.
- Data: `lilbits.corpus` (~10 MB), with 25% of steps on example 16's few-shot key → value maps (8 keys, "cKaF...").
  The budget is **20 training bytes per parameter**, counting unique row bytes: the repeated reads are compute, not
  data. Batch 16 x 256, AdamW lr 3e-3 cosine, wd 0.01, seed 0, one CPU thread per run, 4 runs in parallel.
- Training with 2 passes: each batch is cut at a random p in [64, 192]. The model reads x[:p], then SEP, then the
  whole row. The loss is on pass 1's prompt bytes (first sight) and on the final pass's bytes after the prompt, so
  every byte of the row is a target exactly once, as in a plain LM, and the re-read prompt is never a copy target.
- Inference-only: every model, including the current flagship checkpoint (text only, no maps), is read with
  N = 1 / 2 / 3. The separator is 0x1E. A newline separator was also tried for the 1-pass models and was worse.
- Continuation bpb: the 64 x 8 held-out rows of the flagship eval. The first 192 bytes are read N times, then the
  last 64 bytes are scored.
- Few-shot recall: prompts of 16 / 32 / 64 / 128 map bytes, then 64 query bytes. It is the accuracy on each key's
  first query, bucketed by how often the prompt showed that key (chance is 1/26 ≈ 4%). That makes 4,046 items.
  "In-sequence" is example 16's metric: one pass over 256-byte map sequences, by earlier shots.
- Engine: W8A8 export, run through the Rust engine (`lilbits.inference.fused_hnet` / `fused`, one thread). Prefill
  is the median of 21 runs of reading a 512-byte prompt N times. This VM is slower than the flagship README's machine:
  the CLI prefills the flagship at 93K B/s here, against 133K there.

## Results

| model | trained reads | bpb64 (1 read) | read N | continuation bpb | recall 0 / 1 / 2 / 4 / 6+ shots | recall, all | engine recall | prefill, 512 B prompt (engine) |
|---|---|---|---|---|---|---|---|---|
| flagship checkpoint (text only) | 1 | 2.156 | 1 | 2.132 | 0 / 0 / 0 / 0 / 0% | 0% | 0% | 5.4 ms |
| | | | 2 | 2.134 | 0 / 0 / 0 / 0 / 0% | 0% | 0% | 10.7 ms |
| | | | 3 | 2.135 | 0 / 0 / 0 / 0 / 0% | 0% | 0% | 15.5 ms |
| H-Net, 25% maps | 1 | 2.249 | 1 | 2.227 | 3 / 8 / 11 / 14 / 12% | 11% | 11% | 6.1 ms |
| | | | 2 | 2.228 | 3 / 9 / 13 / 16 / 13% | 12% | 12% | 10.6 ms |
| | | | 3 | 2.228 | 3 / 10 / 14 / 16 / 14% | **13%** | 12% | 15.3 ms |
| H-Net, 25% maps | 2 | 2.256 | 1 | 2.239 | 4 / 7 / 7 / 7 / 9% | 8% | 7% | 5.4 ms |
| | | | 2 | 2.239 | 4 / 6 / 7 / 7 / 9% | 8% | 7% | 10.4 ms |
| | | | 3 | 2.239 | 4 / 7 / 7 / 6 / 9% | 7% | 8% | 15.8 ms |
| plain GDN d64 x 8, 25% maps | 1 | 2.234 | 1 | 2.218 | 6 / 8 / 7 / 9 / 10% | 8% | 8% | 7.5 ms |
| | | | 2 | 2.218 | 5 / 9 / 9 / 9 / 12% | 9% | 9% | 14.4 ms |
| | | | 3 | 2.218 | 5 / 9 / 8 / 10 / 12% | 9% | 9% | 22.7 ms |
| plain GDN d64 x 8, 25% maps | 2 | 2.243 | 1 | 2.224 | 3 / 4 / 5 / 3 / 5% | 4% | 4% | 7.5 ms |
| | | | 2 | 2.224 | 3 / 4 / 6 / 3 / 6% | 4% | 5% | 15.4 ms |
| | | | 3 | 2.224 | 3 / 4 / 6 / 3 / 6% | 5% | 4% | 24.9 ms |

In-sequence accuracy (example 16's metric) at 4 / 6+ shots: H-Net 1 read 15% / 16%, H-Net 2 reads 10% / 11%,
plain 1 read 10% / 11%, plain 2 reads 3% / 4%. Example 16's attention model got 17% / 23% without sleep and
97% / 99.8% with it.

| cost | H-Net 1 read | H-Net 2 reads | plain 1 read | plain 2 reads |
|---|---|---|---|---|
| training s / step (1 thread, 4 runs in parallel) | 0.66 | 1.17 | 1.06 | 1.68 |
| bytes read per training row | 256 | 385 (mean) | 256 | 385 |
| engine bpb64, W8A8 | 2.250 | 2.257 | 2.235 | 2.244 |
| W8A8 bundle / recurrent state | 0.84 MB / 54 KB | same | 0.54 MB / 33 KB | same |

The prefill cost is linear in the number of reads: about 5.3 ms per extra read of a 512-byte prompt for the H-Net,
and 7-8 ms for the plain GDN. Decode speed is unchanged.

## Read

- **The mechanism needs a model that can do the lookup at all, and none of these could.** Re-reading helps a
  recurrent model decide *what* to store. All four models stayed near chance on the map task, with 1 read or 2,
  in the same way that example 16's model without sleep did (17% at 4 shots). With no lookup to improve, a second
  read only nudges the 1-read H-Net from 11% to 13%.
- **Training with repeated prompts hurt a little.** At the same unique-data budget, both 2-read models came out
  about 0.01 bpb worse on text and lower on recall. A likely cause is that the step budget is the same while about
  a third of every training stream is a re-read prompt with no loss on it, so the model gets less signal on text per
  unit of compute. One seed, so gaps under ~0.03 bpb are not settled (results/fused). The recall gap of 8% against
  11% (H-Net) is about 4-5 standard errors over 4,046 items, though items in the same row are correlated.
- **Text does not benefit.** Continuation bpb moves by 0.002 or less at N = 2 or 3 for every model. For the
  text-only flagship it gets slightly worse (+0.002 at N = 2, +0.003 at N = 3), because the restarted prompt is
  out of distribution for it.
- **Why the lookup is hard here.** All GDN blocks in these models use `conv_size=1`, so there is no short
  convolution or token shift. To write "key → value" into the state at the value byte, the key's identity first
  has to reach that position through another layer. The models in the JRT paper (Based, Mamba, GLA) all have short
  convolutions, which make one-hop induction easy. In the H-Net, the map sequences have no spaces, so the main
  network only steps every 16 bytes (the `max_patch` cap), and the per-byte decoder has to do the lookup alone.

## Rerun on FineWeb-Edu (~100 MB, `--corpus fineweb_edu`)

These are the same four models with the same 20 bytes/param, 25% few-shot maps and seed. The text comes from
FineWeb-Edu instead of the 10 MB mix, and bpb is measured on FineWeb-Edu's own held-out set, so bpb is not comparable
with the table above. Each run sees 9-15 MB of text, under 0.15 epochs, so no text is repeated.

| model | trained reads | bpb64 | engine bpb64 (W8A8) | continuation bpb, N = 1 / 2 / 3 | recall all, N = 1 / 2 / 3 | recall at 4 shots, N = 1 / 2 / 3 | prefill 512 B, N = 1 / 2 / 3 |
|---|---|---|---|---|---|---|---|
| H-Net | 1 | 2.212 | 2.213 | 2.174 / 2.174 / 2.174 | 10 / 9 / 9% | 13 / 11 / 11% | 4.8 / 10.7 / 15.9 ms |
| H-Net | 2 | 2.211 | 2.212 | 2.179 / 2.179 / 2.179 | 11 / 11 / 11% | 15 / 15 / 16% | 5.3 / 11.8 / 16.3 ms |
| plain GDN d64 x 8 | 1 | 2.193 | 2.193 | 2.153 / 2.153 / 2.153 | 7 / 7 / 7% | 6 / 7 / 7% | 7.8 / 14.6 / 24.2 ms |
| plain GDN d64 x 8 | 2 | 2.192 | 2.193 | 2.147 / 2.147 / 2.147 | 4 / 4 / 4% | 3 / 3 / 3% | 8.3 / 15.5 / 23.6 ms |

**Same conclusion with 10x the data.** No model learned the few-shot lookup: the best is 16% at 4 shots, and chance
is 4%. Extra reads at inference change recall by 1 point or less and continuation bpb by under 0.001. Training
with 2 reads no longer costs bpb here (2.211 vs 2.212 and 2.192 vs 2.193), so the 0.01 gap on the 10 MB mix was
probably noise. It still costs 1.6-1.8x the training compute and N times the prefill. The bottleneck is the missing
lookup (no short conv), not the amount of data.

Files: `fineweb_edu/`.

## With a short conv (`--conv-size 4`, FineWeb-Edu)

These runs use the same four models, data, budget and seed as the FineWeb-Edu runs above. The only change is a causal depthwise conv of width
4 on every GDN block's q / k / v, which is the standard GDN layout and the one the JRT paper's models use. It adds
5,760 params to the H-Net and 4,608 to the plain GDN. These are torch numbers. The engine has since gained the conv: see the next
section.

| model | trained reads | bpb64 | continuation bpb (N = 1) | recall at 1 shot, N = 1 / 2 / 3 | recall at 4 shots, N = 1 / 2 / 3 | recall all, N = 1 / 2 / 3 | in-sequence at 4 shots |
|---|---|---|---|---|---|---|---|
| H-Net + conv | 1 | **2.172** | 2.134 | 89 / **98** / 98% | 98 / 99 / 99% | 85 / **88** / 88% | 99% |
| H-Net + conv | 2 | 2.180 | 2.140 | 81 / 93 / 97% | 98 / 100 / 100% | 83 / 87 / 88% | 99% |
| plain GDN + conv | 1 | 2.168 | 2.130 | 9 / 11 / 11% | 13 / 13 / 12% | 11 / 11 / 11% | 13% |
| plain GDN + conv | 2 | **2.161** | 2.122 | 5 / 7 / 7% | 9 / 8 / 7% | 7 / 7 / 7% | 9% |
| *without conv, for reference: H-Net / plain, 1 read* | 1 | 2.212 / 2.193 | 2.174 / 2.153 | | 13 / 6% | 10 / 7% | 12 / 7% |

12% of the scored items have 0 shots and are unpredictable, so "recall all" tops out near 88-89%.

- **The short conv is what made the lookup learnable.** The 1-read H-Net with the conv learned it around step
  1,250-1,500, about 5 MB into training, and ends at 99% at 4 shots. Without the conv it stayed at 13%. The plain
  GDN with the conv had not learned it after 9 MB. It is a single seed, and when a model learns the task varies
  between seeds, as noted for example 16.
- **With a model that does the lookup, re-reading works as the JRT paper says.** Reading the prompt twice at
  inference took 1-shot recall from 89% to 98% (on 770 items). Overall recall went from 85% to 88%, which is the
  ceiling. A third read adds nothing. Short prompts gain the most: a 32-byte prompt went from 81% to 86%. Text bpb
  does not change (+0.0003). The cost is twice the prefill.
- **Training with repeated prompts did not beat plain training with re-reading at inference.** The 2-read H-Net needs
  3 reads to match what the 1-read model gets with 2, and its text is 0.008 bpb worse. For the plain GDN, 2-read
  training gave 0.007 better text and worse recall. Both gaps are within seed noise.
- **The conv is also a large text win: −0.040 bpb for the H-Net and −0.025 for the plain GDN.** That is bigger than
  any gap in the flagship table. It costs about 3 x 4 x d MACs per byte per layer, which is tiny next to the linears,
  plus a 3-byte history of q / k / v per layer in the state. The engine does not support it yet.

**Proposed for the flagship's living config:**
1. `conv_size 4` in every GDN block of BEST. This needs a conv step in the Rust engine (`hnet.rs` and the plain stack)
   and the export, then a re-train and a bench to confirm the speed cost.
2. Optional 2-read prefill for recall-heavy prompts. It needs no training change, works with the 1-read checkpoint,
   and costs 2x the prefill.

Files: `fineweb_edu_conv4/`.

## On the engine and the CLI, with the flagship's BEST (2026-11-29)

The Rust engine now runs the conv (its last 3 q / k / v inputs per layer live in the state), and the CLI reads a prompt
N times with `--reads N`. Both 1-read models were retrained with 25% few-shot maps on FineWeb-Edu at 20 bytes / param,
with the same seed and recipe as above. One is the H-Net + conv from the table above. The other is the flagship's new
BEST, plain GDN d96 x 4 + conv 4 (`--arch flagship --conv-size 4`). Recall is the W8A8 engine's; torch agreed to
within 0.3 points everywhere.

| model | bpb64 (engine) | reads | continuation bpb | recall 1 shot | recall 4 shots | recall, 32-byte prompts | recall all | prefill, 512 B prompt |
|---|---|---|---|---|---|---|---|---|
| **BEST: plain d96 x 4 + conv** (0.51M) | 2.117 | 1 | 2.0805 | 82% | 99% | 78% | 83.3% | 5.0 ms |
| | | 2 | 2.0803 | **92%** | 100% | 84% | 86.5% | 9.4 ms |
| | | 3 | 2.0805 | 94% | 100% | 85% | 87.1% | 14.0 ms |
| H-Net + conv (0.74M) | 2.173 | 1 | 2.1298 | 88% | 98% | 83% | 85.0% | 4.0 ms |
| | | 2 | 2.1300 | **98%** | 100% | 87% | 88.0% | 7.7 ms |
| | | 3 | 2.1301 | 98% | 100% | 87% | 88.1% | 11.9 ms |

- **The flagship's BEST learns the lookup too.** Plain d64 x 8 + conv had not learned it (11%), but plain d96 x 4 +
  conv did, at 83% overall and 99% at 4 shots. A second read takes 1-shot recall from 82% to 92%, and a third read
  to 94%. The H-Net result above reproduces on the engine: 88% to 98%.
- **Text is unchanged by re-reading** (±0.0002 bpb), here and on the text-only checkpoints. BEST trained on text only
  gets 2.0373 continuation bpb at 1, 2 and 3 reads. Text-only models never saw the maps and score 0% recall with
  any number of reads, so re-reading only helps a lookup the model has already learned.
- **The maps cost text quality at a fixed budget.** 25% of steps on maps moves BEST's bpb64 from 2.074 to 2.117.
  The flagship's BEST stays text-only.
- **Cost:** each extra read adds one prefill of the prompt, about 4.5 ms per 512 bytes for BEST on one core. Decode
  speed and state size do not change.

    lilbits best.w8a8.lbm --prompt "$PROMPT" --reads 2      # prompt 0x1E prompt, then generate

Files: `engine_conv4/` (`*.mp.json` torch, `*.mp_engine.json` engine, train logs). Checkpoints and bundles are in the
project files, under `flagship/{flag,hnet}_c4_p1.*`.

## Next, if this is worth another round

- Loss on the re-read prompt with a small weight, or a 1-read / 2-read mix during training, so that the extra
  compute is not spent without signal.

Files: `*.mp.json` (torch eval), `*.mp_engine.json` (engine eval and prefill), `*_train_log.jsonl`.

    uv run python examples/19_multipass_prompt.py train runs/19/hnet_p1.pt --arch hnet --passes 1   # ~40 min
    uv run python examples/19_multipass_prompt.py train runs/19/hnet_p2.pt --arch hnet --passes 2   # ~70 min
    uv run python examples/19_multipass_prompt.py train runs/19/plain_p1.pt --arch plain --passes 1
    uv run python examples/19_multipass_prompt.py train runs/19/plain_p2.pt --arch plain --passes 2
    uv run python examples/19_multipass_prompt.py eval runs/19/*.pt
    uv run python examples/19_multipass_prompt.py eval runs/flagship/best_hnet_o64m96d3.pt --seps 30 10
    uv run python examples/19_multipass_prompt.py engine runs/19/*.pt runs/flagship/best_hnet_o64m96d3.pt
    uv run python examples/19_multipass_prompt.py table runs/19/*.pt
    # FineWeb-Edu rerun: add --corpus fineweb_edu to each train command (eval / engine read it from the checkpoint)
    # short-conv runs: add --corpus fineweb_edu --conv-size 4; the flagship's BEST: --arch flagship --conv-size 4
