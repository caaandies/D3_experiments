# E6: D3 (CE-SASRec in the beam search) with 50 beams, to compare with the rerank of the 50-beam LLM pool at EQUAL search width (see EXPERIMENTS.md).
# Tag d3_<variant>_a<alpha>_b50_t1.0. 50 beams need ~15-20 GB per process: <= 3 shards per GPU, and check nvidia-smi first (shared GPUs).
# Failed shards are re-run with RESUME=1 after all running shards ended (same driver pattern as e6_test.sh). Never kill the driver: the shards die with it.
# Usage: SPLIT=valid MAX_ROWS=5000 ALPHAS="0.7" GPUS="0 0 0 1 1 1 2 2 2 3 3 3" bash e6_d3_b50.sh
set -uo pipefail
cd "$(dirname "$0")"
export SPLIT=${SPLIT:-valid} MAX_ROWS=${MAX_ROWS:-5000} RESUME=1
GPUS=${GPUS:-"0 0 0 1 1 1 2 2 2 3 3 3"}
C=${CATEGORY:-Video_Games}; VARIANT=${VARIANT:-ce}
source ./eval_common.sh
busy() { pgrep -u "$USER" -f "[c]ode/evaluate.py" > /dev/null; }
for a in ${ALPHAS:-0.7}; do
    for i in 1 2 3 4 5 6; do
        while busy; do sleep 20; done
        if run_eval ${C} d3_${VARIANT}_a${a}_b50_t1.0 --length_penalty 0.0 --temperature 1.0 --num_beams 50 \
               --logits_file sasrec_logits/${VARIANT}/${C}_${SPLIT}.npy --guidance_scale ${a}; then break; fi
        echo "alpha ${a}: attempt ${i} failed; resuming in 60 s"; sleep 60
        export RESUME_SPREAD=1
    done
    unset RESUME_SPREAD
done
echo "e6_d3_b50.sh finished"
