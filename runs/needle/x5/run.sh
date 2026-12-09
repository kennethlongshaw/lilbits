cd /home/kenneth/RustroverProjects/lilbits
until grep -q DONE runs/needle/x4/x.log 2>/dev/null; do sleep 30; done
uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py pretrain runs/needle/x5/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 238.4 --lr 4e-3 --log-every 250 --optim muon_ds --set heads_main=8 --set loglin_attn=8 --set loglin_pos=4 > runs/needle/x5/pt.log 2>&1
uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py think runs/needle/x5/s12.pt runs/needle/x5/long.pt --no-think --tasks needle --steps 10000 --n-per-task 20000 > runs/needle/x5/long.log 2>&1
echo DONE >> runs/needle/x5/long.log
