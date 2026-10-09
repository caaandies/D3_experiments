# Diagnose a mismatch between the baseline and the README table (see repro_baseline.sh):
#  1. RLN only (--length_penalty 0.0, no assistant) on the same test rows: the README may report a different decoding;
#  2. the baseline on random TRAIN rows: a checkpoint trained on our rows memorises them (Sports: HR@10 0.27 on train vs
#     0.117 on test); a small train/test gap would mean the checkpoint was trained on different data.
# Usage: GPUS="0 0 0 1 1 1 2 2 2 3 3 3" CATEGORIES="CDs_and_Vinyl" bash repro_diag.sh
set -euo pipefail
cd "$(dirname "$0")"
GPUS=${GPUS:-"0 0 0 1 1 1 2 2 2 3 3 3"}
source ./eval_common.sh

for category in ${CATEGORIES:-Toys_and_Games CDs_and_Vinyl Video_Games Books}
do
    SPLIT=test MAX_ROWS=5000 run_eval ${category} rln --length_penalty 0.0
    SPLIT=train MAX_ROWS=3000 run_eval ${category} base
done
python code/summarize.py output_dir/*/final_result_*_n*_*.json
