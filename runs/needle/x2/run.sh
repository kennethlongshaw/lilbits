cd /home/kenneth/RustroverProjects/lilbits
uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py pretrain runs/needle/x2/s12.pt --size 10m --fast --length-curriculum --tools-frac 0.05 --bytes-per-param 238.4 --lr 4e-3 --log-every 250 --optim muon_ds --set heads_main=8 --set recall_heads=2 > runs/needle/x2/pt.log 2>&1
uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py think runs/needle/x2/s12.pt runs/needle/x2/x.pt --no-think --tasks needle --steps 1000 > runs/needle/x2/x.log 2>&1
echo DONE >> runs/needle/x2/x.log
