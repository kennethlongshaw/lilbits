set -e
until grep -q "^DONE" runs/20_plan2.log; do sleep 30; done
E="uv run --extra rg python -W ignore examples/20_wikitext_reasoning_gym.py"
D=runs/20target; mkdir -p $D
PT=runs/20plan/hnet_bpp100_mix.pt
for init in scratch pre; do
  out=$D/hnet_${init}_target_r1_rg.pt
  if [ ! -f $out ]; then
    if [ $init = pre ]; then $E finetune $PT $out --tasks target --batch 32 --steps 6000 --log-every 1000
    else $E finetune $out --scratch --arch hnet --tasks target --batch 32 --steps 6000 --log-every 1000; fi
    $E export $out; $E rg-eval $out
  fi
done
src=$D/hnet_scratch_target_r1_rg.pt; dst=$D/hnet_scratch_target_r1_sft_grpo_rg.pt
[ -f $dst ] || { $E grpo $src $dst --steps 500 --log-every 50; $E export $dst; $E rg-eval $dst; }
$E table $D > $D/table.md
echo DONE
