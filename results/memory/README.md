# Key-value memory as a transition table: three proofs of concept (2026-12-10)

8-head 10M base (runs/par/h8/s12.pt), SFT 3,000 steps each, greedy exact match. Every table entry is key words ->
answer text; values (and, in PoC 3, keys) are the model's own encoding of that text, recomputed from the current
weights and added, gated, to the main input (SpaceHNetConfig.fact_memory).

## PoC 1: facts and state machines in one table (examples/26_transition_memory.py)

Facts (name, verb) -> thing and random Mealy machines (machine, state, bit) -> "out next-state" share one table
(6,027 rows trained, 7,601 with entries added after training). The model answers "Run M12 from s0 on 1 0 1" by
writing its own trace, one lookup per line: `M12 s0 1 = 0 s4`.

| | trained machines | new machines | edited transition | longer inputs (10-12 bits, trained 1-6) | table off | facts trained / new |
|---|---|---|---|---|---|---|
| a | 100% | 97% | 100% (old 0%) | 0% | 0% | 99.3 / 99.7% |
| tape (remaining input on every line) | 100% | 97% | 100% | 0% | 1% | 99.3 / 99.7% |

Long inputs fail on input tracking, not lookups: every looked-up transition in the failed traces is right; the model
skips input bits (a) or truncates the copied remaining input to ~6 bits (tape). Ordinary length generalization.

## PoC 2: rules with a variable plus overrides (--rules)

12 shared rules (state, bit) -> value hold for any machine; each machine stores only 3 exceptions (machine, state,
bit). Lookup tries the 3-word key first, then the 2-word rule.

| trained | new machines | edit one machine | edit one shared rule | table off | facts |
|---|---|---|---|---|---|
| 100% | 99.3% | 100% | 99% follow the edited rule (old 0%) | 0.3% | 99.7 / 99% |

## PoC 3: encoded keys and a learned query (examples/27_encoded_keys.py)

Keys are text ("Ross adores") encoded like values and projected; every patch's main input is projected to a query and
attends over all keys (cosine, learned temperature). Each training step redraws the facts' answers, so memorizing in
the weights cannot work, and a retrieval loss asks some patch of each row to attend to its key. Templates: T0
"Complete: Ross adores", T1 "What does Ross adore?", T2 "Ross adores what?", T3 held out "Which thing does Ross
adore?". T1 and T3 never contain the exact key words.

| | T0 | T1 | T2 | T3 held out | new facts T0 / T1 / T2 / T3 | table off |
|---|---|---|---|---|---|---|
| encoded keys | 97.7% | 97.7% | 95% | **97.7%** | 95 / 94.3 / 93.7 / **94%** | 1.7% |
| exact keys | 99.7% | 0% | 99.7% | 0% | 99.3 / 0.3 / 99.3 / 0.3% | 0% |

A first run without redrawn answers or the retrieval loss memorized the facts in the weights instead (table off 99.7%)
and never learned to read the encoded keys (new facts 0%): with a learned lookup, training must make memorizing useless.
