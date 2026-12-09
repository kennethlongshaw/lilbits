cd /home/kenneth/RustroverProjects/lilbits
# short next-byte screens of space-rule variants on the 8-head 10M recipe (bytes-per-param 50: ~2,000 steps),
# one at a time after the needle redo; WikiText test bpb + bytes per patch from testbpb
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
until grep -q DONE runs/needle/x5/v2/long.log 2>/dev/null; do sleep 60; done
for X in start:"heads_main=8 align=start" end:"heads_main=8 align=end" start_dig:"heads_main=8 align=start split_digits=True" end_dig:"heads_main=8 align=end split_digits=True" end_punct:"heads_main=8 align=end split_punct=True" end_case:"heads_main=8 align=end split_case=True"; do
  N=${X%%:*}; S=${X#*:}; D=runs/split/$N; mkdir -p $D
  $E pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 50 --lr 4e-3 --log-every 250 --optim muon_ds --set $S > $D/pt.log 2>&1
  $E testbpb $D/s12.pt > $D/testbpb.log 2>&1
  echo DONE >> $D/testbpb.log
done
echo ALL > runs/split/status
