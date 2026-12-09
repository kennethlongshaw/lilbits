cd /home/kenneth/RustroverProjects/lilbits
# intra-word attention pooling (previous patch's bytes, 4 heads) vs mean pooling, screened like run.sh, after run2
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
until grep -q ALL2 runs/split/status 2>/dev/null; do sleep 60; done
for X in start_pool:"heads_main=8 align=start patch_pool=True" start_poolattn:"heads_main=8 align=start patch_pool=True pool_attn=4" start_wordattn:"heads_main=8 align=start patch_pool=True pool_attn=4 pool_replace=True"; do
  N=${X%%:*}; S=${X#*:}; D=runs/split/$N; mkdir -p $D
  $E pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 50 --lr 4e-3 --log-every 250 --optim muon_ds --set $S > $D/pt.log 2>&1
  $E testbpb $D/s12.pt > $D/testbpb.log 2>&1
  echo DONE >> $D/testbpb.log
done
echo ALL3 >> runs/split/status
