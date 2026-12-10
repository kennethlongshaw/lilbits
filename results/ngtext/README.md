# Editable memory in pretraining (2026-12-10)

8-head 10M, short screens from scratch, WikiText-103 test bpb (full split, 4096-byte windows).

## Product-key memory fixes (2,350 steps)
| arm | bpb | entries used (of 65k) |
|---|---|---|
| no memory | 1.553 | |
| pk_mem=256 (as before) | 1.552 | 16.8k |
| + 10x value lr, no wd | 1.549 | 21.2k |
| + gated read (memory+) + query BatchNorm | 1.545 | 30.8k |
| + 10x key lr | 1.550 | 9.0k |
| 8 heads x top-32 | OOM | |

## Exact-key n-gram table with text values (1,972 steps, align=start; runs/ngram table: 32K + 64K entries)
Value of an entry = the model's own encoding of its stored next word, re-encoded every 250 steps (ngram_text).
| arm | bpb | bpb with corrections zeroed | edit test: new word gain (bits) / old word change / new beats old before -> after |
|---|---|---|---|
| no table | 1.576 | | |
| learned values (not decodable) | 1.477 | | |
| text values | 1.541 | | +1.07 / -0.65 / 16.8% -> 25.4% |
| text + learned corrections (ngram_delta=0.1) | 1.477 | 1.981 | +0.58 / -0.69 / 14.5% -> 18.4% |
| + 50% correction dropout | 1.510 | 1.564 | +1.12 / -0.56 / 15.0% -> 21.1% |

Edit test: 512 bigram entries (w1, w2) -> next word, prompt "The w1 w2 ", replacement = another entry's next word;
the edit re-encodes the new word into the entry and zeroes its correction. Corrections are ~5-8% of a value's size,
but the model puts the information there (zeroing them all: +0.50 bpb). Edits move predictions about 1 bit, rarely
flip them: in pretraining the table is a hint next to what the weights memorize.
