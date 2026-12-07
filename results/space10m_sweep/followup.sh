cd /home/kenneth/RustroverProjects/lilbits
while ps -eo args | grep -q "^bash runs/sweep10m/run.s[h]"; do sleep 30; done
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
COMMON="--size 10m --fast --length-curriculum --tools-frac 0.05 --steps 9389 --log-every 250 --optim muon_ds --lr 4e-3"
run() {
  n=$1; shift
  echo "$(date -u +%H:%M) start $n: $*" >> runs/sweep10m/status.log
  $E pretrain runs/sweep10m/$n.pt $COMMON "$@" > runs/sweep10m/$n.log 2>&1 || { echo "$(date -u +%H:%M) FAILED $n" >> runs/sweep10m/status.log; return; }
  $E testbpb runs/sweep10m/$n.pt >> runs/sweep10m/testbpb.log 2>&1
  $E testbpb runs/sweep10m/$n.pt --tools >> runs/sweep10m/testbpb.log 2>&1
  echo "$(date -u +%H:%M) done $n" >> runs/sweep10m/status.log
}
# the three overnight winners stacked (same params and per-byte cost)
run stack3    --set n_enc=2 n_dec=2 align=end patch_pool=true
# push the encoder further at the same cost: 3 / 1
run stack3_e3d1 --set n_enc=3 n_dec=1 align=end patch_pool=true
echo "$(date -u +%H:%M) FOLLOWUP DONE" >> runs/sweep10m/status.log
