# Choose the D3 hyper-parameters (alpha = GUIDANCE_SCALE, TEMPERATURE) on a random VALID subset, never on test.
# Runs the plain baseline and, for every temperature/alpha, the D3 decoding on the SAME valid rows and prints one
# table (code/summarize.py). alpha=1.0 is D3 without the assistant (length_penalty 0 only).
# Then run evaluate2.sh once with SPLIT=test and the winning values.
# Usage: LOGITS_DIR=./sasrec_logits/bce ALPHAS="1.0 0.9 0.7 0.5 0.3" TEMPS="1.0" MAX_ROWS=3000 \
#        CATEGORIES=Sports_and_Outdoors GPUS="0 0 0 1 1 1 2 2 2 3 3 3" bash sweep_alpha.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./eval_common.sh
export SPLIT=valid
export MAX_ROWS=${MAX_ROWS:-3000}
LOGITS_DIR=${LOGITS_DIR:?set LOGITS_DIR}
ALPHAS=${ALPHAS:-"1.0 0.9 0.7 0.5 0.3"}
TEMPS=${TEMPS:-1.0}
variant=$(basename ${LOGITS_DIR})

for category in ${CATEGORIES:-Sports_and_Outdoors}
do
    run_eval ${category} base
    for t in ${TEMPS}
    do
        for a in ${ALPHAS}
        do
            run_eval ${category} d3_${variant}_a${a}_t${t} --length_penalty 0.0 --temperature ${t} \
                --logits_file ${LOGITS_DIR}/${category}_valid.npy --guidance_scale ${a}
        done
    done
    python ./code/summarize.py ${MODEL_ROOT}/${category}/final_result_valid_n${MAX_ROWS}_*.json
done
