# Fact memory: facts only in an editable text table (2026-12-09)

`examples/25_fact_memory.py`, 8-head 10M base (runs/par/h8/s12.pt). 3,000 synthetic facts (1,000 names x 3 (name, verb,
thing) from Reasoning Gym's needle vocabulary) stored only in a table keyed by the exact word pair (name, verb). Values
= the model's own encoding of the answer text (byte encoder state after " thing ", up-projected like a main input),
recomputed from the current weights; a gated projection adds the matched value to the main input at the answer's
word boundary (SpaceHNetConfig.fact_memory). SFT 2,000 steps on "Complete: Ross adores" -> "pandas". Greedy exact match.

| | trained facts (300) | new facts (600, names never trained, added after training) | edited facts (200, answer changed after training) | trained facts, table off |
|---|---|---|---|---|
| with the table | 100% | **99.3%** | **99%** new answer (1% old) | 0.3% |
| same SFT, no table | 100% (memorized in weights) | 0.3% | - | - |

The table model reads the table instead of memorizing: switching it off drops trained facts to 0.3%, new entries work
with no retraining, and edits override training. Without the table the model memorizes all 3,000 trained facts and
cannot know new ones. Single-word answers, key words quoted in the prompt: the easiest case (next: numbers / dates as
values, question forms, reconstruction loss, copy path; see the plan doc).
