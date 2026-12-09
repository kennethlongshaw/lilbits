cd /home/kenneth/RustroverProjects/lilbits
# winning combination of the cloud screens at full 10M length (control: runs/par/h8, test bpb 1.389):
# attention-only word encoding (pool_replace) + 20-byte byte attention with learned distance embeddings
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
until grep -q DONE runs/needle/x5/v2/long.log 2>/dev/null; do sleep 60; done
D=runs/combo/a
mkdir -p $D
$E pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 238.4 --lr 4e-3 --log-every 250 --optim muon_ds --set heads_main=8 align=start patch_pool=True pool_attn=4 pool_replace=True byte_attn=20 byte_attn_pos=embed > $D/pt.log 2>&1
$E testbpb $D/s12.pt > $D/testbpb.log 2>&1
echo DONE >> $D/testbpb.log
