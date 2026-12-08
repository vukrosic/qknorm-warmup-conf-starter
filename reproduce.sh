#!/bin/sh
# Main protocol: grid.jsonl, 12 runs of 3-5 s each on a laptop CPU (width 64, 200 steps, learning rates 0.1 and 0.2, warmup 0, 10 and 40 steps, QK-norm on and off). They show the same best warmup in both arms and a smaller loss at warmup 0 with QK-norm on.
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
