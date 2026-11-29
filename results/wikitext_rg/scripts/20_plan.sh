set -e
until grep -q "^DONE" runs/20_sweep.log; do sleep 30; done
E="uv run --extra rg python -W ignore examples/20_wikitext_reasoning_gym.py"
D=runs/20plan; mkdir -p $D
PT=$D/hnet_bpp100_mix.pt
[ -f $PT ] || $E pretrain $PT --arch hnet --bytes-per-param 100 --seq-mix 128,256,512,1024
[ -f ${PT%.pt}.w8a8.bench.json ] || { $E export $PT; $E bench $PT; }
for r in 1 2 3; do
  for init in pre scratch; do
    out=$D/hnet_${init}_plan_r${r}_rg.pt
    if [ ! -f $out ]; then
      if [ $init = pre ]; then $E finetune $PT $out --tasks plan --reads $r --batch 32 --steps 3000 --log-every 500
      else $E finetune $out --scratch --arch hnet --tasks plan --reads $r --batch 32 --steps 3000 --log-every 500; fi
      $E export $out; $E rg-eval $out
    fi
  done
done
# inference-only re-reading of the 1-read models
for init in pre scratch; do $E rg-eval $D/hnet_${init}_plan_r1_rg.pt --reads 2; done
# GRPO after SFT, 1 and 2 reads, both inits
for r in 1 2; do for init in pre scratch; do
  src=$D/hnet_${init}_plan_r${r}_rg.pt; dst=$D/hnet_${init}_plan_r${r}_sft_grpo_rg.pt
  [ -f $dst ] || { $E grpo $src $dst --log-every 50; $E export $dst; $E rg-eval $dst; }
done; done
$E table $D > $D/table.md
echo DONE
