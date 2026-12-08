cd /home/kenneth/RustroverProjects/lilbits
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
# same direct-answer SFT (1,000 steps, AdamW, L0-L2 curriculum) + greedy torch eval at L0-L3 for every pretrained
# architecture; pool_e2d2's run is runs/think/ctrl.pt (61.8 / 55.2 / 49.0 / 36.5)
for pair in space_base:runs/10m_muon_fast/s12.pt enc2dec2:runs/sweep10m/enc2dec2.pt align_end:runs/sweep10m/align_end.pt \
            pool:runs/sweep10m/pool.pt stack3:runs/sweep10m/stack3.pt wide5x384:runs/sweep10m/wide5x384.pt \
            h2_gdn:runs/10m_h2_w256_muon/s12.pt h2g_enc3:runs/10m_h2g_enc3/s12.pt; do
  n=${pair%%:*}; src=${pair#*:}
  $E think $src runs/arch_reason/$n.pt --no-think > runs/arch_reason/$n.log 2>&1 || echo "FAILED $n" >> runs/arch_reason/status.log
  echo "$(date -u +%H:%M) done $n" >> runs/arch_reason/status.log
done
echo ALLDONE >> runs/arch_reason/status.log
