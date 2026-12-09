cd /home/kenneth/RustroverProjects/lilbits
# agent pipeline on the big n-gram table model, four logic tasks (control: runs/par/h8: 3b 58/48/30/22, GRPO 71/54/39/36)
export LILBITS_TASKS=logic
E="uv run --extra fast --extra rg python -W ignore examples/22_agent_pipeline.py"
D=runs/ngram/pipe
$E sft runs/ngram/bigfull/s12.pt $D/s3a.pt --kind general --fast > $D/s3a.log 2>&1
$E sft $D/s3a.pt $D/s3b.pt --kind check --repair --fast > $D/s3b.log 2>&1
$E grpo $D/s3b.pt $D/s4.pt --steps 400 --log-every 20 --fast --repeat-cost 1.0 --optim muon_ds > $D/s4.log 2>&1
$E compare runs/par/h8/s4.pt $D/s4.pt > $D/compare.log 2>&1
echo DONE >> $D/compare.log
