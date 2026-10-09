# Decoding Matters inference: length_penalty 0 + the text-free assistant (e.g. SASRec) logits.
# <LOGITS_DIR>/<category>_<split>.npy must be [n_rows, n_items]; row i = row i of that split's csv
# (written by sasrec/train_sasrec.py --mode select).
# GUIDANCE_SCALE is alpha of Eq. 6 (EMNLP PDF) (weight of the LLM). With 1.0 evaluate.py ignores the assistant entirely
# (= length_penalty 0 only), so it is required. TEMPERATURE is applied to the LLM logits.
# Tune alpha/temperature on SPLIT=valid (see sweep_alpha.sh); run SPLIT=test once with the chosen values.
# Usage: LOGITS_DIR=./sasrec_logits/bce GUIDANCE_SCALE=0.5 CATEGORIES="Sports_and_Outdoors" SPLIT=test bash evaluate2.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./eval_common.sh
LOGITS_DIR=${LOGITS_DIR:?set LOGITS_DIR}
GUIDANCE_SCALE=${GUIDANCE_SCALE:?set GUIDANCE_SCALE (alpha)}
TEMPERATURE=${TEMPERATURE:-1.0}
variant=$(basename ${LOGITS_DIR})

for category in ${CATEGORIES:-Toys_and_Games Sports_and_Outdoors CDs_and_Vinyl Video_Games Books}
do
    run_eval ${category} d3_${variant}_a${GUIDANCE_SCALE}_t${TEMPERATURE} --length_penalty 0.0 \
        --temperature ${TEMPERATURE} --logits_file ${LOGITS_DIR}/${category}_${SPLIT}.npy \
        --guidance_scale ${GUIDANCE_SCALE}
done
