# E8 (see EXPERIMENTS.md): the assistant WITH length normalisation (--length_penalty 1.0, the default decoding) on the same valid sample as E6:
# the missing cell of the 2x2 {length normalisation, RLN} x {no assistant, assistant}. Tags: ln (no assistant), d3ln_<variant>_a<alpha>_t1.0.
# Finished runs are skipped (resume failed shards with RESUME=1, see queue_e7_e8.sh).
# Usage: ALPHAS="0.9 0.7 0.5 0.3" bash e8_ln.sh
set -euo pipefail
cd "$(dirname "$0")"
export SPLIT=${SPLIT:-valid} MAX_ROWS=${MAX_ROWS:-5000}
GPUS=${GPUS:-"0 0 0 1 1 1 1 1 1 1 2 2 2 2 2 2 2 3 3 3 3 3 3 3"}
source ./eval_common.sh
C=${CATEGORY:-Video_Games}
VARIANT=${VARIANT:-ce}

run_eval ${C} ln --length_penalty 1.0
for a in ${ALPHAS:-0.9 0.7 0.5 0.3}; do
    run_eval ${C} d3ln_${VARIANT}_a${a}_t1.0 --length_penalty 1.0 --temperature 1.0 \
        --logits_file sasrec_logits/${VARIANT}/${C}_${SPLIT}.npy --guidance_scale ${a}
done
