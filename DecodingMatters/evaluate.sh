# Baseline: constrained beam search of the fine-tuned LLM, no text-free assistant.
# Usage: CATEGORIES="Sports_and_Outdoors" GPUS="0 1 2 3" bash evaluate.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./eval_common.sh

for category in ${CATEGORIES:-Toys_and_Games Sports_and_Outdoors CDs_and_Vinyl Video_Games Books}
do
    run_eval ${category} base
done
