cd /home/kenneth/RustroverProjects/lilbits
uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py think runs/needle/x3/s12.pt runs/needle/x3/long.pt --no-think --tasks needle --steps 10000 --n-per-task 20000 > runs/needle/x3/long.log 2>&1
uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py think runs/par/h8/s12.pt runs/needle/x1long.pt --no-think --tasks needle --steps 10000 --n-per-task 20000 > runs/needle/x1long.log 2>&1
echo DONE >> runs/needle/x1long.log
