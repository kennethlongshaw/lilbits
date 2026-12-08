# Which pretrained 10M architecture reasons best? (2026-12-08)

Every pretrained checkpoint (all Muon, same data and recipe) goes through the same direct-answer SFT (question ->
answer, no tools, 1,000 steps, AdamW, L0-L2 curriculum; `22_agent_pipeline.py think <src> <out> --no-think`) and the
same greedy torch eval on 100 test problems per task and level (L3 = difficulty never trained). Average of the 4 tasks.

| architecture | WikiText bpb | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|
| space base (enc 1 / dec 3), seed 1 / seed 2 | 1.384 | 69.8 / 71.8 | **67.7 / 67.2** | **61.5 / 60.8** | **47.2 / 44.5** |
| pool | 1.338 | **71.3** | 64.5 | 56.2 | 43.8 |
| 2-stage Grassmann + enc 3 | 1.433 | 69.3 | 65.7 | 59.3 | 44.0 |
| align end | 1.356 | 69.3 | 58.8 | 55.5 | 38.3 |
| pool + align end + enc 2 / dec 2 | 1.342 | 69.5 | 63.5 | 53.5 | 35.0 |
| enc 2 / dec 2 | 1.361 | 64.5 | 56.2 | 48.5 | 38.8 |
| pool + enc 2 / dec 2 (best bpb), 3 SFT runs | 1.331 | 61.8-68.5 | 55.2-60.3 | 49.0-53.0 | 34.7-37.5 |
| wide main 5 x 384 | 1.398 | 56.8 | 50.7 | 45.8 | 40.3 |
| 2-stage GDN | 1.475 | 53.0 | 45.0 | 43.5 | 34.7 |

SFT seed noise: the space base's two seeds differ by <= 3 points, all McNemar p > 0.15. Against the space base,
pool + enc 2 / dec 2 loses at L1-L3 in both of its seeds (p <= 1.5e-5), enc 2 / dec 2 at every level (p <= 0.006),
wide main and 2-stage GDN everywhere (p <= 0.003); pool and 2-stage Grassmann + enc 3 are within noise
(pool: L2 p = 0.03 only).

Better bpb does not mean better reasoning. The gap is almost all mini sudoku: space base 97 / 93 / 78 / 57, pool +
enc 2 / dec 2 75 / 49 / 32 / 9 (seed 2: 84 / 65 / 36 / 18); knights, circuits and courses are within a few points.
Every model with a 2-block byte decoder (enc 2 / dec 2) is weak on sudoku, whose answer is a 31-byte grid that must
be written byte-exactly: the third decoder block seems to matter for structured output, while the bpb gain from a
second encoder block comes from ordinary text. Keep decoder depth 3 for reasoning; pool is neutral.
