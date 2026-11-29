set -e
E="uv run --extra rg python -W ignore examples/20_wikitext_reasoning_gym.py"
$E run runs/20 --bytes-per-param 100 --scratch
for a in plain hnet; do
  $E finetune runs/20/${a}_bpp100.pt runs/20/${a}_bpp100_mix_rg.pt --text-frac 0.25
  $E export runs/20/${a}_bpp100_mix_rg.pt
  $E rg-eval runs/20/${a}_bpp100_mix_rg.pt
done
$E run runs/20 --bytes-per-param 20 --no-rg
$E run runs/20 --bytes-per-param 400 --no-grpo
$E table runs/20 > runs/20/table.md
echo DONE
