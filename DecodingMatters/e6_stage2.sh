# E6 stage 2 (see EXPERIMENTS.md): D3 with the CE-SASRec assistant at the chosen alphas and diverse beam search without any assistant,
# on the SAME valid sample as e6_stage1.sh. The alphas are chosen after the free late-fusion curve (code/late_fusion.py).
# Usage: ALPHAS="0.9 0.7 0.5 0.3" LAMBDAS="1.0 2.0" bash e6_stage2.sh
set -euo pipefail
cd "$(dirname "$0")"
export SPLIT=valid MAX_ROWS=${MAX_ROWS:-5000}
GPUS=${GPUS:-"0 0 0 0 0 0 1 1 1 1 1 1 2 2 2 2 2 2 3 3 3 3 3 3"}
source ./eval_common.sh
C=${CATEGORY:-Video_Games}
VARIANT=${VARIANT:-ce}

for a in ${ALPHAS:-0.9 0.7 0.5 0.3}; do
    run_eval ${C} d3_${VARIANT}_a${a}_t1.0 --length_penalty 0.0 --temperature 1.0 \
        --logits_file sasrec_logits/${VARIANT}/${C}_valid.npy --guidance_scale ${a}
done
for l in ${LAMBDAS:-1.0 2.0}; do
    run_eval ${C} dbs_l${l} --length_penalty 0.0 --num_beam_groups 10 --diversity_penalty ${l}
done
