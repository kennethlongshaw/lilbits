# Needle-in-a-haystack at 10M (2026-12-09)

Task: Reasoning Gym `needle_haystack` (statements "Name verbs thing.", question "Who verbs thing?"), haystacks of
10-20 / 30-50 / 60-100 / 150-250 statements at L0 / L1 / L2 / L3 (~0.5 / 1.5 / 3 / 6 KB; L3 never trained). Added as a
fifth agent-world task (check tool = exact quote). Every model: 8-head space 10M recipe, then needle-only direct-answer
SFT (`22_agent_pipeline.py think --no-think --tasks needle`), greedy accuracy on 100 test problems per level.

In the full agent pipeline (3a + 3b SFT on 5 tasks) the 8-head model scored 0% at every level and pass@16 0%; it
answers with plausible names that are not in the haystack.

| model | needle SFT | L0 | L1 | L2 | L3 | final SFT loss | WikiText bpb (stage-1 eval) |
|---|---|---|---|---|---|---|---|
| baseline (8 heads) | 1k steps | 0 | 0 | 0 | 0 | 0.88 | 1.454 |
| baseline (8 heads) | 10k steps | 0 | 0 | 0 | 0 | 0.47 | 1.454 |
| + attention layer over words (8 heads, before main block 4) | 10k | 2 | 4 | 1 | 0 | 0.43 | 1.449 |
| + bigger GDN state (one main layer 2 heads x 160) | 10k | 8 | 2 | 2 | 0 | 0.33 | **1.432** |
| + log-linear attention over words | 10k | 3 | 0 | 2 | 0 | 0.39 | 1.448 |
| + word-level copy head (added to the pretrained base) | 3k | 2 | 7 | 4 | 2 | - | - |

Chance is ~1 / number of names (~7% at L0, ~0.5% at L3). No retrieval mechanism makes the 10M model solve the task:
they all lower the SFT loss (the model learns the answer format and the name distribution) but none learns the
two-hop lookup (match "verbs thing", then return the name *before* it). The copy head always answers with a name from
the haystack (gate 0.94) but usually the wrong one. The bigger GDN state gave the best language model.

Note: an earlier attempt at the attention and bigger-state runs repeated `--set`, which kept only the last override
(the "attention" model had no attention layer); fixed (`--set` is now repeatable) and rerun (runs/needle/x*/v2).
