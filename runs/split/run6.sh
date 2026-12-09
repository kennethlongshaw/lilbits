cd /home/kenneth/RustroverProjects/lilbits
# 20-byte self-attention with RoPE and with learned per-distance key embeddings (vs the bias in run5), after run5
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
until grep -q ALL5 runs/split/status 2>/dev/null; do sleep 60; done
for X in start_battn20_rope:"heads_main=8 align=start byte_attn=20 byte_attn_pos=rope" start_battn20_embed:"heads_main=8 align=start byte_attn=20 byte_attn_pos=embed"; do
  N=${X%%:*}; S=${X#*:}; D=runs/split/$N; mkdir -p $D
  $E pretrain $D/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 50 --lr 4e-3 --log-every 250 --optim muon_ds --set $S > $D/pt.log 2>&1
  $E testbpb $D/s12.pt > $D/testbpb.log 2>&1
  echo DONE >> $D/testbpb.log
done
echo ALL6 >> runs/split/status
