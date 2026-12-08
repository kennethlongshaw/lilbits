# Speculative decoding / MTP for the space H-Net engine: does it pay? (2026-12-08)

No, not on one CPU core at 10M. Measured on the Rust engine (space 10M, W8A8, idle machine): decode 55.5 us/byte;
bytes fed in calls of 1 / 2 / 4 / 8 / 16 / 64: 64.4 / 55.0 / 50.9 / 40.4 / 36.4 / 25.0 us/byte. A verify of k drafts
is such a call, so even free drafts that are always right cap the gain at 1.09x (k = 4) and 1.37x (k = 8).

Acceptance (`accept.py`): the model drafts with its own byte encoder / decoder and the last word's latent (no new
main step), greedy, 256 held-out WikiText positions. Accepted drafts per verify: k = 2: 1.87, k = 4: 3.29,
k = 8: 4.66, k = 16: 5.05 (bytes per pass = accepted + 1). Drafts carry on past word boundaries (the first new patch
comes at byte 2.75 on average) because the decoder spells the next word well from the stale latent.

Cost per pass at k = 8 (us): drafting 8 bytes with the per-byte layers (~20 each) 160 + verifying 9 bytes (~39 each)
351 + snapshot ~36 + on a partial accept (mean 4.66 of 8) a replay of the accepted bytes ~280 = ~830 us for 5.66
bytes = ~145 us/byte, vs 55.5 for plain decode. Without the replay still ~90 us/byte. Verify (~40 us/byte) plus draft
(~20 us/byte) already exceeds plain decode: the per-byte layers are compute-light and the main network runs once per
word, so batching saves little weight traffic. The win needs a decode step that is weight-bandwidth bound (much larger
models, several threads, or a GPU), as for DeepSeek-V3 / Qwen4 MTP and EAGLE.
