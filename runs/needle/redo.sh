cd /home/kenneth/RustroverProjects/lilbits
# earlier x2/x3 runs repeated --set, so only the last override applied (x3 had no attention layer, x2 had 5 heads)
for X in x3:"heads_main=8 patch_attn=8 patch_attn_pos=4" x2:"heads_main=8 recall_heads=2" x5:"heads_main=8 loglin_attn=8 loglin_pos=4"; do
  N=${X%%:*}; S=${X#*:}; D=runs/needle/$N/v2; mkdir -p $D
  uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 238.4 --lr 4e-3 --log-every 250 --optim muon_ds --set $S > $D/pt.log 2>&1
  uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py think $D/s12.pt $D/long.pt --no-think --tasks needle --steps 10000 --n-per-task 20000 > $D/long.log 2>&1
  echo DONE >> $D/long.log
done
