cd /home/kenneth/RustroverProjects/lilbits
# short screen (1,972 steps = the 10M's 50 bytes / param), equal steps for both: control vs + n-gram memory
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
for X in ctrl:"heads_main=8 align=start" ngram:"heads_main=8 align=start ngram_table=runs/ngram/table.pt"; do
  N=${X%%:*}; S=${X#*:}; D=runs/ngram/$N; mkdir -p $D
  $E pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --steps 1972 --lr 4e-3 --log-every 250 --optim muon_ds --set $S > $D/pt.log 2>&1
  $E testbpb $D/s12.pt > $D/testbpb.log 2>&1
  echo DONE >> $D/testbpb.log
done
