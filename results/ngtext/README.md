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

## Full length (9,401 steps): text values + corrections, 50% correction dropout (runs/ngtext/full)
WikiText-103 test 1.344 bpb (no table 1.389, learned-value table 1.328); corrections zeroed 1.389.
Edit test: new word +0.75 bits, old -0.65, new beats old 14.3% -> 18.4%.

## Fine-tuning with facts in the same table (examples/34_table_sft.py, from runs/ngtext/full, 2,000 steps)
1,000 trained names x 3 facts with answers redrawn every step, 200 new names added after training, WikiText replay.
The whole table is re-encoded with the final weights before evaluation (an edit is a re-encode).
| arm | trained facts, answers changed | new names | table off | WikiText bpb | word-pair edits flip |
|---|---|---|---|---|---|
| no refresh (stale values at eval, then refreshed) | 100% | 85% | 0.3% | 1.365 stale / 1.586 refreshed | 20% |
| encoder grad, no refresh | 100% | 91% | 0% | 1.363 stale / 1.861 refreshed | |
| **frozen encoder + up-projection, refresh every 200** | **100%** | **99.7%** | **0.3%** | **1.362** | 17.8% |
| encoder grad + refresh every 200 | 100% | 99.7% | 0% | 1.389 | 19.3% |
| refresh every 200 | 100% | 99.7% | 0.3% | 1.369 | 18.4% |

Lesson: the encoder is the codec of the store. If fine-tuning moves it, every stored value goes stale and an edit
(re-encode) no longer matches what the model learned to read; freezing it keeps the whole table editable.
