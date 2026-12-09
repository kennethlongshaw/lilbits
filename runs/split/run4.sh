cd /home/kenneth/RustroverProjects/lilbits
# convolution on the byte input: a stem conv on the embeddings (width 8 / 16), and wider q/k/v convs in the byte
# encoder / decoder (8 instead of 4), screened like run.sh, after run3
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
until grep -q ALL3 runs/split/status 2>/dev/null; do sleep 60; done
for X in start_stem8:"heads_main=8 align=start stem_conv=8" start_stem16:"heads_main=8 align=start stem_conv=16" start_oconv8:"heads_main=8 align=start outer_conv=8"; do
  N=${X%%:*}; S=${X#*:}; D=runs/split/$N; mkdir -p $D
  $E pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 50 --lr 4e-3 --log-every 250 --optim muon_ds --set $S > $D/pt.log 2>&1
  $E testbpb $D/s12.pt > $D/testbpb.log 2>&1
  echo DONE >> $D/testbpb.log
done
echo ALL4 >> runs/split/status
