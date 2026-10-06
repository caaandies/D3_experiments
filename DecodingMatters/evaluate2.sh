# Decoding Matters inference: length_penalty 0 + the text-free assistant (e.g. SASRec) logits.
# <LOGITS_DIR>/<category>.npy must be [n_test_rows, n_items]; row i = row i of the test csv.
# GUIDANCE_SCALE is alpha of Eq. 7. With 1.0 evaluate.py ignores the assistant entirely, so it is required.
# Usage: LOGITS_DIR=./sasrec_logits GUIDANCE_SCALE=0.5 CATEGORIES="Sports_and_Outdoors" bash evaluate2.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./eval_common.sh
LOGITS_DIR=${LOGITS_DIR:?set LOGITS_DIR}
GUIDANCE_SCALE=${GUIDANCE_SCALE:?set GUIDANCE_SCALE (alpha)}

for category in ${CATEGORIES:-Toys_and_Games Sports_and_Outdoors CDs_and_Vinyl Video_Games Books}
do
    run_eval ${category} d3_a${GUIDANCE_SCALE} --length_penalty 0.0 \
        --logits_file ${LOGITS_DIR}/${category}.npy --guidance_scale ${GUIDANCE_SCALE}
done
