# Exact-key word n-gram memory (2026-12-09)

`lilbits.models.ngram`: word unigram (32K) and bigram (64K) tables built from 64 MB of WikiText with the space rule's
words (`22_agent_pipeline.py ngram-build`, 8 s). Keys are the words' bytes (exact 64-bit hashes, same in torch and
Python): every entry decodes to text, stores the most frequent next word (a speculative-decoding draft), and can be
added / changed / removed (`NgramTable.set / remove`, `NgramMemory.sync`). At each patch boundary the two words just
completed are looked up and a gated projection of their embeddings (64-d) is added to the main network's input.
+6.3M table parameters (lookups only), no extra compute per word. Tables on AdamW. Tests: tests/test_ngram.py.

WikiText-103 test bpb, 8-head 10M recipe, equal steps:

| run | steps | control | + n-gram memory |
|---|---|---|---|
| short screen | 1,972 | 1.576 | 1.477 (-0.099) |
| full length | 9,401 | 1.389 (runs/par/h8) | **1.328 (-0.061)** |

The largest single gain at 10M so far (bigger GDN state: 1.337; screen winners combined: 1.356).

## Bigger table: all of WikiText train + Hermes train (262K unigrams, 1M bigrams; 81M table parameters)

| model | WikiText test (full) | WikiText stage-1 eval | Hermes tool-call test | train bpb, last 1k steps |
|---|---|---|---|---|
| no table (runs/par/h8) | 1.389 | 1.454 | 0.762 | |
| small table (32K + 64K, 64 MB of WikiText) | 1.328 | 1.405 | 0.664 | |
| big table (runs/ngram/bigfull) | **1.326** | **1.393** | **0.596** | lowest by ~0.04 |

On WikiText test the big table ties the small one (1.326 vs 1.328) even though its training loss is ~0.04 lower: most
of the extra entries memorize training-text phrases that do not recur in the test articles. On the Hermes tool-call test
split (unseen conversations) it gains a lot (0.596 vs 0.664 vs 0.762): tool-call text reuses the same phrases (field
names, JSON structure), so a table built from that domain transfers. More entries pay where phrases repeat across
documents; for open-domain prose, entry selection by predictiveness may matter more than count.

## Agent pipeline on the big-table model (4 logic tasks, LILBITS_TASKS=logic; runs/ngram/pipe)

| | 3b SFT L0 / L1 / L2 / L3 | GRPO 400 L0 / L1 / L2 / L3 |
|---|---|---|
| 8-head control (runs/par/h8) | 58 / 48 / 30 / 22 | 71 / 54 / 39 / 35 |
| + big n-gram table | 50 / 40 / 35 / 36 | 72 / 54 / 41 / 35 |

Paired McNemar after GRPO: every level a tie (p = 0.78, 1, 0.36, 1). By task the table model is better on circuits
(93 / 96 / 90 / 90 vs 75 / 81 / 80 / 88) and worse on sudoku (65 / 38 / 14 / 6 vs 83 / 45 / 16 / 9). The bpb gain
(1.326 vs 1.389) does not turn into reasoning accuracy at 10M; it trades sudoku (digit grids, no word n-grams) for
circuits.
