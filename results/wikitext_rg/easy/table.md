### Pretraining (WikiText-103, GPU) and CPU inference (W8A8 engine, one thread)

| model | params | bytes / param | train MB | train wall s | train MB/s | linear PFLOP | GPU kJ | peak GPU MiB (alloc / reserved) | test bpb (engine) | bytes / patch | MACs / byte | bundle MB | decode ms / B | decode CPU ms / B | prefill B/s | RSS MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | 0.74M | 100 | 74 | 596 | 0.12 | 0.14 | 56.7 | 1402 / 8366 | 1.9640 | 5.88 | 0.32M | 0.87 | 0.0092 | 0.0098 | 161,395 | 4.3 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | 0.74M | 20 | 15 | 78 | 0.19 | 0.03 | 7.7 | 1382 / 1804 | 2.1739 | 5.88 | 0.32M | 0.87 | 0.0094 | 0.0098 | 156,492 | 4.3 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | 0.74M | 400 | 295 | 1113 | 0.27 | 0.56 | 122.7 | 1416 / 1806 | 1.8603 | 5.88 | 0.32M | 0.87 | 0.0098 | 0.0098 | 156,707 | 4.3 |
| plain GDN d96 x4, 4 heads, conv 4 | 0.51M | 100 | 51 | 82 | 0.62 | 0.16 | 14.7 | 1119 / 1156 | 1.8910 | 1.00 | 0.51M | 0.60 | 0.0109 | 0.0146 | 130,526 | 3.9 |
| plain GDN d96 x4, 4 heads, conv 4 | 0.51M | 20 | 10 | 19 | 0.55 | 0.03 | 2.8 | 1119 / 1734 | 2.1017 | 1.00 | 0.51M | 0.60 | 0.0110 | 0.0146 | 130,711 | 3.9 |
| plain GDN d96 x4, 4 heads, conv 4 | 0.51M | 400 | 205 | 287 | 0.71 | 0.62 | 54.7 | 1119 / 1734 | 1.8020 | 1.00 | 0.51M | 0.60 | 0.0107 | 0.0146 | 106,207 | 3.9 |

### Reasoning Gym post-training (GPU) and eval (W8A8 engine, one thread, 200 held-out problems per task)

(each accuracy: test split / hard split, the hard split one size past training)

| model | init | post-training | reads | steps | wall s | GPU kJ | peak GPU MiB | spell_backward | chain_sum | word_sequence_reversal | letter_counting | mean exact | WikiText bpb after | ms / question | CPU ms / question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| always the most common answer | | | | | | | | 0.0% | 2.5% | 0.0% | 80.5% | 20.8% | | | |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | GRPO | 1 | 1000 | 683 | 141.6 | 5169 | 0.0% / 0.0% | 4.5% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | **1.1%** / 0.0% | 10.247 | 0.73 | 0.83 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | SFT (25% WikiText rows) | 1 | 4000 | 391 | 42.9 | 2261 | 6.0% / 0.0% | 42.0% / 0.0% | 26.5% / 0.0% | 79.5% / 51.0% | **38.5%** / 12.8% | 2.058 | 0.72 | 0.83 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | SFT | 1 | 4000 | 256 | 29.6 | 1325 | 72.5% / 1.5% | 48.5% / 0.0% | 31.5% / 0.0% | 79.0% / 55.5% | **57.9%** / 14.3% | 8.290 | 0.73 | 0.84 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | SFT → GRPO | 1 | 4000 + 300 | 471 | 84.2 | 5069 | 63.5% / 2.0% | 38.5% / 0.0% | 33.0% / 0.0% | 80.5% / 56.5% | **53.9%** / 14.6% | 8.413 | 0.74 | 0.86 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 400 B/param | SFT | 1 | 4000 | 215 | 25.9 | 1261 | 21.5% / 0.0% | 41.0% / 0.0% | 36.0% / 0.5% | 79.0% / 56.5% | **44.4%** / 14.2% | 7.587 | 0.73 | 0.83 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | scratch | SFT | 1 | 4000 | 339 | 35.5 | 1262 | 100.0% / 0.0% | 52.5% / 0.5% | 97.5% / 0.0% | 79.5% / 56.0% | **82.4%** / 14.1% | 12.094 | 0.74 | 0.84 |
| plain GDN d96 x4, 4 heads, conv 4 | pretrained, 100 B/param | GRPO | 1 | 1000 | 373 | 119.2 | 5636 | 0.0% / 0.0% | 4.0% / 0.0% | 0.0% / 0.0% | 80.5% / 56.5% | **21.1%** / 14.1% | 9.168 | 0.82 | 0.93 |
| plain GDN d96 x4, 4 heads, conv 4 | pretrained, 100 B/param | SFT (25% WikiText rows) | 1 | 4000 | 49 | 12.6 | 1764 | 55.0% / 0.5% | 38.5% / 0.0% | 39.0% / 0.0% | 79.5% / 56.0% | **53.0%** / 14.1% | 1.995 | 0.84 | 0.97 |
| plain GDN d96 x4, 4 heads, conv 4 | pretrained, 100 B/param | SFT | 1 | 4000 | 50 | 12.8 | 1268 | 94.0% / 2.5% | 48.0% / 0.0% | 70.0% / 0.0% | 80.0% / 57.5% | **73.0%** / 15.0% | 8.889 | 0.83 | 0.95 |
| plain GDN d96 x4, 4 heads, conv 4 | pretrained, 100 B/param | SFT → GRPO | 1 | 4000 + 300 | 206 | 63.6 | 5647 | 91.5% / 1.5% | 46.0% / 0.0% | 70.0% / 0.0% | 80.5% / 56.5% | **72.0%** / 14.5% | 8.850 | 0.84 | 0.96 |
| plain GDN d96 x4, 4 heads, conv 4 | pretrained, 400 B/param | SFT | 1 | 4000 | 47 | 12.6 | 1268 | 73.5% / 2.5% | 47.5% / 0.0% | 57.5% / 0.0% | 80.5% / 57.0% | **64.8%** / 14.9% | 8.359 | 0.85 | 0.96 |
| plain GDN d96 x4, 4 heads, conv 4 | scratch | SFT | 1 | 4000 | 48 | 12.8 | 1268 | 100.0% / 17.0% | 95.5% / 0.0% | 98.0% / 0.0% | 83.0% / 54.0% | **94.1%** / 17.8% | 11.442 | 0.85 | 0.96 |
