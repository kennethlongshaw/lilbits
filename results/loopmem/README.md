# Looped memory reads (examples/28_looped_memory.py), 2026-12-10 — work in progress

8-head 10M base, 3,000 steps (diagnostics 2,000), fresh random world every step: entries "Ross friend" -> "Ana",
"Ana adores" -> "pandas"; questions two-hop ("Complete: the friend of Ross adores"), one-hop, link ("... is" -> name).
Keys and values encoded from text by the model; reads = attention over keys with a learned query.

| run | arm | two-hop | one-hop | link | notes |
|---|---|---|---|---|---|
| a (soft read, unseen names) | 3 loops, every loop reads | 0% | 22% | 0% | |
| | 1 read | 0.4% | 41% | 0% | |
| | 3 loops, no reads | 0.4% | 42% | 1% | |
| d_hop1 | 1 read, one-hop only | | 81% | | the question mix hurts |
| d_hop1_top4 | 1 read, one-hop only, top-4 | | 92% | | top-k sharper than a soft read over ~2,400 keys |
| d_link | 1 read, link only, top-4, unseen names | | | 0.2% | one vector cannot spell a name never written |
| b (top-4, known names, new facts) | 3 loops, every loop reads | 1.7% | 30% | 27% | lowest train loss (0.05) but collapses on the 7x larger eval table |
| | 1 read | 3% | 77% | 90% | |
| | 3 loops, no reads | 1.7% | 72% | 72% | |

Lessons: latent two-hop reads do not work yet at this size (explicit written steps, example 26, work at 97-100%);
retrieval must be trained at the table size it is used with; single-vector values only carry familiar answers
(reading entries back in as text is the alternative).
