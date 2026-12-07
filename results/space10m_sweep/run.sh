cd /home/kenneth/RustroverProjects/lilbits
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
# every run: space 10M recipe of runs/10m_muon_fast (Muon, lr 4e-3, 9,389 x 256 KB, 1-16 KB curriculum, 5% Hermes); one change each
COMMON="--size 10m --fast --length-curriculum --tools-frac 0.05 --steps 9389 --log-every 250 --optim muon_ds"
run() {  # name, extra args
  n=$1; shift
  echo "$(date -u +%H:%M) start $n: $*" >> runs/sweep10m/status.log
  $E pretrain runs/sweep10m/$n.pt $COMMON "$@" > runs/sweep10m/$n.log 2>&1 || { echo "$(date -u +%H:%M) FAILED $n" >> runs/sweep10m/status.log; return; }
  $E testbpb runs/sweep10m/$n.pt >> runs/sweep10m/testbpb.log 2>&1
  $E testbpb runs/sweep10m/$n.pt --tools >> runs/sweep10m/testbpb.log 2>&1
  echo "$(date -u +%H:%M) done $n" >> runs/sweep10m/status.log
}
run lr6e3     --lr 6e-3                                                   # 3: Muon lr
run enc2dec2  --lr 4e-3 --set n_enc=2 n_dec=2                             # 2: encoder / decoder balance, same per-byte cost
run align_end --lr 4e-3 --set align=end                                   # 5: main step after the word
run pool      --lr 4e-3 --set patch_pool=true                             # 7: previous patch's mean encoder state
run mtp3      --lr 4e-3 --set mtp=3                                       # 6: predict bytes t+2..t+4 in training
run wide5x384 --lr 4e-3 --set n_main=5 d_main=384 heads_main=6 main_mlp=960   # 4: width over depth (10.27M)
run h4mlp     --lr 4e-3 --set n_main=6 heads_main=4 main_mlp=1072         # 8: 6 blocks, head 80, MLP 1072 (10.28M)
run maxp12    --lr 4e-3 --set max_patch=12                                # 9: cut patches at 12 bytes
run warm10wd0 --lr 4e-3 --warmup 0.1 --muon-wd 0                          # 10: longer warmup, no wd on Muon matrices
echo "$(date -u +%H:%M) ALL DONE" >> runs/sweep10m/status.log
