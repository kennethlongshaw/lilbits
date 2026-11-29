### Pretraining (WikiText-103, GPU) and CPU inference (W8A8 engine, one thread)

| model | params | bytes / param | train MB | train wall s | train MB/s | linear PFLOP | GPU kJ | peak GPU MiB (alloc / reserved) | test bpb (engine) | bytes / patch | MACs / byte | bundle MB | decode ms / B | decode CPU ms / B | prefill B/s | RSS MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | 0.74M | 100 | 74 | 992 | 0.07 | 0.14 | 94.6 | 1363 / 1742 | 1.9734 | 5.88 | 0.32M | 0.87 | 0.0101 | 0.0098 | 149,288 | 4.3 |

### Reasoning Gym post-training (GPU) and eval (W8A8 engine, one thread, 200 held-out problems per task)

(each accuracy: test split / hard split, the hard split one size past training)

| model | init | post-training | reads | steps | wall s | GPU kJ | peak GPU MiB | path_star | shortest_path | maze | course_schedule | mean exact | WikiText bpb after | ms / question | CPU ms / question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| always the most common answer | | | | | | | | 0.0% | 14.0% | 47.5% | 51.5% | 28.2% | | | |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | SFT | 1 | 3000 | 605 | 63.2 | 2263 | 2.0% / 0.0% | 76.0% / 34.0% | 47.5% / 0.0% | 87.0% / 62.0% | **53.1%** / 24.0% | 7.807 | 3.25 | 3.55 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | SFT → GRPO | 1 | 3000 + 300 | 1190 | 253.8 | 17850 | 3.5% / 0.0% | 77.0% / 33.5% | 47.5% / 0.0% | 87.0% / 62.0% | **53.8%** / 23.9% | 7.922 | 3.22 | 3.55 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | SFT | 2 | 3000 | 913 | 100.7 | 4255 | 4.5% / 0.0% | 74.0% / 29.5% | 47.5% / 0.0% | 87.0% / 62.0% | **53.2%** / 22.9% | 7.575 | 6.19 | 6.83 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | SFT → GRPO | 2 | 3000 + 300 | 2155 | 495.3 | 8500 | 4.5% / 0.0% | 76.5% / 30.5% | 47.5% / 0.0% | 89.0% / 62.0% | **54.4%** / 23.1% | 7.644 | 6.26 | 6.92 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | SFT | 3 | 3000 | 1186 | 139.6 | 6253 | 3.0% / 0.0% | 77.5% / 33.5% | 47.5% / 0.0% | 90.0% / 62.0% | **54.5%** / 23.9% | 8.015 | 9.19 | 10.11 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | scratch | SFT | 1 | 3000 | 151 | 23.8 | 2265 | 7.0% / 0.0% | 87.0% / 38.5% | 47.5% / 0.0% | 93.0% / 67.0% | **58.6%** / 26.4% | 11.168 | 3.21 | 3.52 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | scratch | SFT → GRPO | 1 | 3000 + 300 | 751 | 219.5 | 17858 | 9.0% / 0.0% | 86.0% / 37.5% | 47.5% / 0.0% | 92.0% / 68.5% | **58.6%** / 26.5% | 11.061 | 3.20 | 3.52 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | scratch | SFT | 2 | 3000 | 221 | 42.7 | 4283 | 7.0% / 0.0% | 83.5% / 39.5% | 47.5% / 0.0% | 97.5% / 57.5% | **58.9%** / 24.2% | 10.763 | 5.94 | 6.75 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | scratch | SFT → GRPO | 2 | 3000 + 300 | 1455 | 434.0 | 8500 | 7.5% / 0.0% | 84.0% / 41.5% | 47.5% / 0.0% | 91.0% / 56.5% | **57.5%** / 24.5% | 10.737 | 6.13 | 6.77 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | scratch | SFT | 3 | 3000 | 287 | 62.1 | 6252 | 5.5% / 0.0% | 84.0% / 33.5% | 47.5% / 0.0% | 94.5% / 61.5% | **57.9%** / 23.8% | 11.073 | 9.23 | 10.11 |
