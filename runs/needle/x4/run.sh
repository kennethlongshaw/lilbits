cd /home/kenneth/RustroverProjects/lilbits
until grep -q '"effort"\|Traceback' runs/needle/x1long.log 2>/dev/null; do sleep 15; done
uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py think runs/par/h8/s12.pt runs/needle/x4/x.pt --no-think --copy --tasks needle --steps 3000 --n-per-task 20000 > runs/needle/x4/x.log 2>&1
echo DONE >> runs/needle/x4/x.log
