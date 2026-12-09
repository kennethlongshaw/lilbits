cd /home/kenneth/RustroverProjects/lilbits
# space-rule tweaks on the 8-head 10M recipe (control: runs/par/h8, test bpb 1.389), one at a time after the needle redo
until grep -q DONE runs/needle/x5/v2/long.log 2>/dev/null; do sleep 60; done
for X in digits:"heads_main=8 split_digits=True" mp12:"heads_main=8 max_patch=12" mp8:"heads_main=8 max_patch=8"; do
  N=${X%%:*}; S=${X#*:}; D=runs/split/$N; mkdir -p $D
  uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 238.4 --lr 4e-3 --log-every 250 --optim muon_ds --set $S > $D/pt.log 2>&1
  uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py testbpb $D/s12.pt > $D/testbpb.log 2>&1
  echo DONE >> $D/testbpb.log
done
