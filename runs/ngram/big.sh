cd /home/kenneth/RustroverProjects/lilbits
# full-length 10M + big n-gram tables (all WikiText + Hermes: 262K unigrams, 1M bigrams), equal steps
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
D=runs/ngram/bigfull; mkdir -p $D
$E pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --steps 9401 --lr 4e-3 --log-every 250 --optim muon_ds --set heads_main=8 align=start ngram_table=runs/ngram/big.pt > $D/pt.log 2>&1
$E testbpb $D/s12.pt > $D/testbpb.log 2>&1
echo DONE >> $D/testbpb.log
