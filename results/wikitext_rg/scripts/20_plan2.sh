set -e
E="uv run --extra rg python -W ignore examples/20_wikitext_reasoning_gym.py"
D=runs/20plan
for init in pre scratch; do
  src=$D/hnet_${init}_plan_r2_rg.pt; dst=$D/hnet_${init}_plan_r2_sft_grpo_rg.pt
  [ -f $dst ] || { $E grpo $src $dst --log-every 50; $E export $dst; $E rg-eval $dst; }
done
$E table $D > $D/table.md
# re-score the easy-set models on the hard split too (CPU only, one thread)
for f in runs/20/*_rg.pt; do $E rg-eval $f; done
$E table runs/20 > runs/20/table.md
echo DONE
