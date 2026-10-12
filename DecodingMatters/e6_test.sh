# E6 test confirmation (see EXPERIMENTS.md): the pre-declared valid grid replicated on the 5000 test rows of E5 (no alpha is selected).
# RLN-10 on these rows already exists (E5, tag rln); needed: D3 with CE-SASRec at the four alphas and RLN-only with 50 beams (the wide pool).
# The GPUs are shared with other users and a shard can die with CUDA OOM: every stage is retried with RESUME=1 (only the shards without a json
# are re-run, spread over the GPUs) after all running shards have ended. 50 beams need ~15-20 GB per process: 3 shards per GPU, not on GPU 0.
# Usage: bash e6_test.sh   (check nvidia-smi first; never kill the driver: the shards die with it)
set -uo pipefail
cd "$(dirname "$0")"
export SPLIT=test MAX_ROWS=5000 RESUME=1
busy() { pgrep -u "$USER" -f "[c]ode/evaluate.py" > /dev/null; }
attempt() {   # attempt <script>: run, and on failure wait for the shards to end and resume
    for i in 1 2 3 4 5 6; do
        while busy; do sleep 20; done
        if bash "$1"; then return 0; fi
        echo "attempt ${i} of $1 failed; resuming in 60 s"; sleep 60
        export RESUME_SPREAD=1
    done
    return 1
}
GPUS=${GPUS_D3:-"0 0 0 1 1 1 1 1 1 1 2 2 2 2 2 2 2 3 3 3 3 3 3 3"} attempt e6_stage2.sh
unset RESUME_SPREAD
GPUS=${GPUS_B50:-"1 1 1 2 2 2 3 3 3"} attempt e6_stage1.sh
echo "e6_test.sh finished"
