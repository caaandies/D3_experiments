# Queue of 2026-10-17 (EXPERIMENTS.md, "Open questions"): runs that complete existing entries. Games, the 5000-row samples.
#   stage 1: DF-LN-10 with CE-SASRec on test, 4 alphas: the missing test cells of S4 and S5.
#   stage 2: S4 with BCE-SASRec (the paper's assistant) on valid: DF-10 and DF-LN-10, 4 alphas (LN-10, RLN-10 exist).
#   stage 3: M2 beam width on valid: RLN-B (the LLM pool for LF-B) and DF-B with CE-SASRec at alpha 0.7, B in {20, 30}
#            (B = 10 and 50 exist).
#   stage 4: S4 with BCE-SASRec on test, as stage 2 (LN-10 = tag base, RLN-10 = tag rln exist).
#   stage 5 (2026-10-18): M2 beam width, the same pair of runs as stage 3: B in {20, 30, 40} on test, B = 40 on valid.
# Every run is retried with RESUME=1 (only the shards without a json are re-run) after all running shards ended (CUDA OOM on
# shared GPUs). Finished runs are skipped.
# Usage: [STAGES="1 2 3 4"] bash s4_m2_queue.sh; stage 5 runs only when named (STAGES=5). Check nvidia-smi first; never kill the
# driver: the shards die with it.
set -uo pipefail
cd "$(dirname "$0")"
export MAX_ROWS=5000 RESUME=1
C=Video_Games
ALPHAS="0.9 0.7 0.5 0.3"
source ./eval_common.sh
G10="0 0 0 0 0 0 1 1 1 1 1 1 2 2 2 2 2 2 3 3 3 3 3 3"   # 10 beams: 6 shards per GPU (evaluate.py is CPU-bound)
G20="0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3"                   # 20 beams: 4 per GPU
G30="0 0 0 1 1 1 2 2 2 3 3 3"                           # 30 beams: 3 per GPU (50 beams need ~15-20 GB per process)
G40=${G30}                                              # 40 beams: 3 per GPU
busy() { pgrep -u "$USER" -f "[c]ode/evaluate.py" > /dev/null; }

run() {   # run <split> <gpus> <tag> [evaluate.py args...]: run_eval with retries
    local split=$1 gpus=$2 tag=$3; shift 3
    for i in 1 2 3 4 5 6; do
        while busy; do sleep 20; done
        echo "$(date '+%F %T') start ${split} ${tag} (attempt ${i})"
        if SPLIT=${split} GPUS=${gpus} run_eval ${C} ${tag} "$@"; then
            unset RESUME_SPREAD; echo "$(date '+%F %T') done ${split} ${tag}"; return 0
        fi
        echo "${split} ${tag}: attempt ${i} failed; resuming in 60 s"; sleep 60
        export RESUME_SPREAD=1
    done
    unset RESUME_SPREAD; echo "$(date '+%F %T') GAVE UP ${split} ${tag}"; return 1
}

df() {   # df <split> <variant> <ln|rln>: the assistant in the beam search, 10 beams, 4 alphas
    local split=$1 v=$2 lp=0.0 prefix=d3
    [ "$3" = ln ] && lp=1.0 prefix=d3ln
    for a in ${ALPHAS}; do
        run ${split} "${G10}" ${prefix}_${v}_a${a}_t1.0 --length_penalty ${lp} --temperature 1.0 \
            --logits_file sasrec_logits/${v}/${C}_${split}.npy --guidance_scale ${a}
    done
}

width() {   # width <split> <B>: the LLM-only B-beam run (pool of LF-B) and DF-B with CE-SASRec at alpha 0.7
    local split=$1 b=$2 g=G$2
    run ${split} "${!g}" rln_b${b} --length_penalty 0.0 --num_beams ${b}
    run ${split} "${!g}" d3_ce_a0.7_b${b}_t1.0 --length_penalty 0.0 --temperature 1.0 --num_beams ${b} \
        --logits_file sasrec_logits/ce/${C}_${split}.npy --guidance_scale 0.7
}

for stage in ${STAGES:-1 2 3 4}; do
    echo "$(date '+%F %T') stage ${stage}"
    case ${stage} in
        1) df test ce ln ;;
        2) df valid bce rln; df valid bce ln ;;
        3) width valid 20; width valid 30 ;;
        4) df test bce rln; df test bce ln ;;
        5) width test 20; width test 30; width valid 40; width test 40 ;;
    esac
done
echo "$(date '+%F %T') s4_m2_queue.sh finished"
