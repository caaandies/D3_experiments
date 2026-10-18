# H3 completion (EXPERIMENTS.md, 2026-10-19): the lambda = 0 control of diverse beam search and the test replication. Games.
# transformers refuses group beam search with diversity_penalty 0 (identical groups). With lambda = 0 every group is an independent
# beam search with 10/G beams, so the control is the plain RLN run with 10/G beams (tags rln_b5, rln_b2, rln_b1 = greedy), each of its
# titles repeated G times (code/analyze_e7_e8.py builds these lists).
#   stage 1: check of that equivalence on 500 valid rows: DBS G=2 with lambda = 1e-4 against RLN-5 (code/check_dbs_lambda0.py).
#   stage 2: the controls RLN-5, RLN-2, RLN-1 on the valid sample (5000 rows).
#   stage 3: the controls on the test sample.
#   stage 4: the seven DBS configurations of valid on the test sample.
#   stage 5: DBS with lambda = 1e-4 for G = 2, 5, 10 on both samples: the near-zero-lambda control in the same code path. Stage 1 showed
#            that the plain run is equal only up to bf16 numerics (the model sees 10 rows instead of 10/G): 36% of the 500 lists differ.
# Every run is retried with RESUME=1 (only the shards without a json are re-run) after all running shards ended. Finished runs are skipped.
# Usage: [STAGES="1 2 3 4 5"] bash h3_queue.sh   (check nvidia-smi first; never kill the driver: the shards die with it)
set -uo pipefail
cd "$(dirname "$0")"
export RESUME=1
C=Video_Games
source ./eval_common.sh
G10="0 0 0 0 0 0 1 1 1 1 1 1 2 2 2 2 2 2 3 3 3 3 3 3"   # 24 shards: at most 10 beams, evaluate.py is CPU-bound
DBS="2:0.5 2:1.0 5:0.5 5:1.0 10:0.5 10:1.0 10:2.0"
busy() { pgrep -u "$USER" -f "[c]ode/evaluate.py" > /dev/null; }

run() {   # run <split> <rows> <tag> [evaluate.py args...]: run_eval with retries
    local split=$1 rows=$2 tag=$3; shift 3
    for i in 1 2 3 4 5 6; do
        while busy; do sleep 20; done
        echo "$(date '+%F %T') start ${split} n${rows} ${tag} (attempt ${i})"
        if SPLIT=${split} MAX_ROWS=${rows} GPUS=${G10} run_eval ${C} ${tag} "$@"; then
            unset RESUME_SPREAD; echo "$(date '+%F %T') done ${split} n${rows} ${tag}"; return 0
        fi
        echo "${split} ${tag}: attempt ${i} failed; resuming in 60 s"; sleep 60
        export RESUME_SPREAD=1
    done
    unset RESUME_SPREAD; echo "$(date '+%F %T') GAVE UP ${split} n${rows} ${tag}"; return 1
}
controls() {   # controls <split>: plain RLN with 5, 2 and 1 beams
    for b in 5 2 1; do run $1 5000 rln_b${b} --length_penalty 0.0 --num_beams ${b}; done
}

for stage in ${STAGES:-1 2 3 4 5}; do
    echo "$(date '+%F %T') stage ${stage}"
    case ${stage} in
        1) run valid 500 rln_b5 --length_penalty 0.0 --num_beams 5
           run valid 500 dbs_g2_l0.0001 --length_penalty 0.0 --num_beams 10 --num_beam_groups 2 --diversity_penalty 0.0001 ;;
        2) controls valid ;;
        3) controls test ;;
        4) for cfg in ${DBS}; do
               g=${cfg%%:*}; l=${cfg##*:}
               run test 5000 dbs_g${g}_l${l} --length_penalty 0.0 --num_beams 10 --num_beam_groups ${g} --diversity_penalty ${l}
           done ;;
        5) for split in valid test; do
               for g in 2 5 10; do
                   run ${split} 5000 dbs_g${g}_l0.0001 --length_penalty 0.0 --num_beams 10 --num_beam_groups ${g} --diversity_penalty 0.0001
               done
           done ;;
    esac
done
echo "$(date '+%F %T') h3_queue.sh finished"
