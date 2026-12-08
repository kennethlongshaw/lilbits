cd /home/kenneth/RustroverProjects/lilbits
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
# noise check: the best bpb model through the same --no-think path, and two architectures with a second SFT seed
$E think runs/sweep10m/pool_e2d2.pt runs/arch_reason/pool_e2d2.pt --no-think > runs/arch_reason/pool_e2d2.log 2>&1
$E think runs/10m_muon_fast/s12.pt runs/arch_reason/space_base_s2.pt --no-think --seed 2 > runs/arch_reason/space_base_s2.log 2>&1
$E think runs/sweep10m/pool_e2d2.pt runs/arch_reason/pool_e2d2_s2.pt --no-think --seed 2 > runs/arch_reason/pool_e2d2_s2.log 2>&1
echo ALLDONE2 >> runs/arch_reason/status.log
