### Pretraining (WikiText-103, GPU) and CPU inference (W8A8 engine, one thread)

| model | params | bytes / param | train MB | train wall s | train MB/s | linear PFLOP | GPU kJ | peak GPU MiB (alloc / reserved) | test bpb (engine) | bytes / patch | MACs / byte | bundle MB | decode ms / B | decode CPU ms / B | prefill B/s | RSS MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

### Reasoning Gym post-training (GPU) and eval (W8A8 engine, one thread, 200 held-out problems per task)

(each accuracy: test split / hard split, the hard split one size past training)

| model | init | post-training | reads | steps | wall s | GPU kJ | peak GPU MiB | spell_backward | chain_sum | word_sequence_reversal | letter_counting | word_sorting | family_relationships | path_star | shortest_path | maze | course_schedule | mean exact | WikiText bpb after | ms / question | CPU ms / question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| always the most common answer | | | | | | | | 0.0% | 2.5% | 0.0% | 68.0% | 0.0% | 25.5% | 0.0% | 14.0% | 49.0% | 52.0% | 21.1% | | | |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | pretrained, 100 B/param | SFT | 1 | 6000 | 277 | 46.8 | 2426 | 0.0% / 0.0% | 20.0% / 0.0% | 14.0% / 0.0% | 68.5% / 57.0% | 0.0% / 0.0% | 57.0% / 33.5% | 3.5% / 0.0% | 68.0% / 28.5% | 49.0% / 0.0% | 88.5% / 63.5% | **36.9%** / 18.2% | 6.369 | 1.94 | 2.16 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | scratch | SFT | 1 | 6000 | 352 | 54.5 | 2424 | 94.0% / 0.0% | 29.0% / 0.0% | 76.5% / 0.5% | 67.0% / 53.5% | 37.5% / 0.0% | 39.5% / 24.0% | 5.5% / 0.0% | 73.5% / 23.0% | 49.0% / 0.0% | 89.0% / 76.5% | **56.0%** / 17.8% | 10.053 | 1.90 | 2.16 |
| space H-Net (start) enc 1x64, main 4x96, dec 3x64, conv 4 | scratch | SFT → GRPO | 1 | 6000 + 500 | 1665 | 441.9 | 4493 | 94.0% / 1.5% | 12.0% / 0.5% | 76.0% / 0.0% | 68.0% / 55.5% | 38.0% / 0.0% | 40.5% / 21.0% | 6.0% / 0.0% | 71.5% / 23.0% | 49.0% / 0.0% | 88.5% / 78.5% | **54.4%** / 18.0% | 10.034 | 1.89 | 2.14 |
