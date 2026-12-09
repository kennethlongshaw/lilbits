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
