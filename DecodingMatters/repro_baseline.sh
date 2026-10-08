# Reproduce the baseline (no assistant) of the released checkpoints on a random subset of the test split and compare it
# with the README table. Waits for each checkpoint (download_checkpoint.sh writes .complete), so it can be started
# before the downloads finish and run unattended, e.g. in tmux.
# Usage: MAX_ROWS=5000 GPUS="0 0 0 1 1 1 2 2 2 3 3 3" CATEGORIES="Toys_and_Games CDs_and_Vinyl" bash repro_baseline.sh
set -euo pipefail
cd "$(dirname "$0")"
MAX_ROWS=${MAX_ROWS:-5000}
GPUS=${GPUS:-"0 0 0 1 1 1 2 2 2 3 3 3"}
source ./eval_common.sh

for category in ${CATEGORIES:-Toys_and_Games CDs_and_Vinyl Video_Games Books}
do
    until [ -f output_dir/${category}/.complete ]; do sleep 30; done
    run_eval ${category} base
done
python code/compare_readme.py --max_rows ${MAX_ROWS}
