cd /home/kenneth/RustroverProjects/lilbits
# fact memory vs the same SFT without it, on the 8-head base, after the n-gram GRPO pipeline
until grep -q DONE runs/ngram/pipe/compare.log 2>/dev/null; do sleep 60; done
uv run --extra fast python -W ignore examples/24_fact_memory.py runs/par/h8/s12.pt runs/facts/table > runs/facts/table.log 2>&1
uv run --extra fast python -W ignore examples/24_fact_memory.py runs/par/h8/s12.pt runs/facts/notable --no-table > runs/facts/notable.log 2>&1
echo DONE >> runs/facts/notable.log
