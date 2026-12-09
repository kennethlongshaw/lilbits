cd /home/kenneth/RustroverProjects/lilbits
# combination b: the screen winners + the bigger GDN state (one main layer 2 heads x 160), full 10M length
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
D=runs/combo/b
mkdir -p $D
$E pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 238.4 --lr 4e-3 --log-every 250 --optim muon_ds --set heads_main=8 align=start patch_pool=True pool_attn=4 pool_replace=True byte_attn=20 byte_attn_pos=embed recall_heads=2 > $D/pt.log 2>&1
$E testbpb $D/s12.pt > $D/testbpb.log 2>&1
echo DONE >> $D/testbpb.log
