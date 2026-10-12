# E6 stage 1 (see EXPERIMENTS.md): the LLM-only runs on a fixed random sample of VALID that the late-fusion analysis needs:
# RLN only with 10 beams (the reference) and with 50 beams (the wide candidate pool). Games by default.
# Usage: CATEGORY=Video_Games MAX_ROWS=5000 [SPLIT=valid|test] bash e6_stage1.sh
set -euo pipefail
cd "$(dirname "$0")"
export SPLIT=${SPLIT:-valid} MAX_ROWS=${MAX_ROWS:-5000}
GPUS=${GPUS:-"0 0 0 0 0 0 1 1 1 1 1 1 2 2 2 2 2 2 3 3 3 3 3 3"}   # 24 shards: evaluate.py is CPU-bound
source ./eval_common.sh
C=${CATEGORY:-Video_Games}

run_eval ${C} rln --length_penalty 0.0
run_eval ${C} rln_b50 --length_penalty 0.0 --num_beams 50
