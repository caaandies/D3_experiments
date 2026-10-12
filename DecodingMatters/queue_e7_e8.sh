# Queue (run in tmux): waits until the E6 D3-50 test run (tmux session d3b50test) is over, then runs the diverse beam search grid (E7) and the
# assistant with length normalisation, stage 1 (E8). Every stage is retried with RESUME=1 (only shards without a json are re-run, spread over the GPUs)
# after all running shards have ended: the GPUs are shared and a shard can die with CUDA OOM. Never kill the driver: the shards die with it.
# Usage: tmux new-session -d -s queue78 "cd <dir> && source ../.venv/bin/activate && bash queue_e7_e8.sh > logs/queue_e7_e8.log 2>&1"
set -uo pipefail
cd "$(dirname "$0")"
while tmux has-session -t d3b50test 2>/dev/null; do sleep 60; done
export RESUME=1
busy() { pgrep -u "$USER" -f "[c]ode/evaluate.py" > /dev/null; }
attempt() {
    for i in 1 2 3 4 5 6; do
        while busy; do sleep 20; done
        if "$@"; then return 0; fi
        echo "attempt ${i} of $* failed; resuming in 60 s"; sleep 60
        export RESUME_SPREAD=1
    done
    return 1
}
G24="0 0 0 1 1 1 1 1 1 1 2 2 2 2 2 2 2 3 3 3 3 3 3 3"
echo "queue: E7 diverse beam search"
GPUS="$G24" CONFIGS="2:0.5 2:1.0 5:0.5 5:1.0 10:0.5 10:1.0 10:2.0" attempt bash e7_dbs.sh
unset RESUME_SPREAD
echo "queue: E8 assistant with length normalisation, stage 1"
GPUS="$G24" ALPHAS="0.9 0.7 0.5 0.3" attempt bash e8_ln.sh
echo "queue_e7_e8.sh finished"
