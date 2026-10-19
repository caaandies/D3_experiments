# All LLM runs of the Games experiments (EXPERIMENTS.md) on the fixed random samples of valid and test (5000 rows each, seed 0).
# Every run writes output_dir/Video_Games/final_result_<split>_n<rows>_<tag>.json and is skipped if that file exists, so the script
# runs only what is missing; DRY_RUN=1 lists every run and whether its output exists, without running anything.
# The GPUs are shared and a shard can die with CUDA OOM: a failed run is retried with RESUME=1 (only the shards without a json are
# re-run, spread over the GPUs) after all running shards have ended. Check nvidia-smi first; never kill the driver (the shards die
# with it).
# Stages (STAGES selects, default all; SPLITS default "valid test"):
#   llm    the LLM alone, 10 beams: LN-10 (tag base, the default decoding) and RLN-10 (tag rln)
#   df     decoding fusion with CE- and BCE-SASRec at alpha 0.9 0.7 0.5 0.3, 10 beams: DF-10 (tag d3_<ce|bce>_a<alpha>_t1.0) and
#          with length normalisation DF-LN-10 (tag d3ln_<ce|bce>_a<alpha>_t1.0)
#   width  B in 20 30 40 50: the LLM alone RLN-B (tag rln_b<B>, the pool of LF-B) and DF-B with CE-SASRec at alpha 0.7
#          (tag d3_ce_a0.7_b<B>_t1.0)
#   dbs    diverse beam search, 10 beams in G groups with penalty lambda (tag dbs_g<G>_l<lambda>): the seven configurations and the
#          near-zero control lambda = 1e-4 for G = 2, 5, 10; the plain RLN runs with 5, 2 and 1 beams (tags rln_b5, rln_b2, rln_b1)
#          that the control is checked against (code/check_dbs_lambda0.py)
#   check  DF-10 with CE-SASRec at alpha 0 on 500 valid rows (tag d3_ce_a0.0_t1.0; valid only), for code/check_identity.py
# Usage: [STAGES="llm df"] [SPLITS=valid] [DRY_RUN=1] bash games_runs.sh
set -uo pipefail
cd "$(dirname "$0")"
export RESUME=1
C=Video_Games
ALPHAS="0.9 0.7 0.5 0.3"
DBS="2:0.5 2:1.0 5:0.5 5:1.0 10:0.5 10:1.0 10:2.0 2:0.0001 5:0.0001 10:0.0001"
source ./eval_common.sh
busy() { pgrep -u "$USER" -f "[c]ode/evaluate.py" > /dev/null; }

shards() {   # shards <beams>: one GPU id per shard; evaluate.py is CPU-bound, but 30-50 beams need ~15-20 GB per process
    case $1 in
        20) echo "0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3" ;;
        30|40|50) echo "0 0 0 1 1 1 2 2 2 3 3 3" ;;
        *) echo "0 0 0 0 0 0 1 1 1 1 1 1 2 2 2 2 2 2 3 3 3 3 3 3" ;;
    esac
}

run() {   # run <split> <rows> <beams> <tag> [evaluate.py args...]: run_eval with retries
    local split=$1 rows=$2 beams=$3 tag=$4; shift 4
    local out=${MODEL_ROOT}/${C}/final_result_${split}_n${rows}_${tag}.json
    if [ -n "${DRY_RUN:-}" ]; then
        if [ -f ${out} ]; then echo "exists   ${out}"; else echo "MISSING  ${out}"; fi
        return 0
    fi
    for i in 1 2 3 4 5 6; do
        while busy; do sleep 20; done
        echo "$(date '+%F %T') start ${split} n${rows} ${tag} (attempt ${i})"
        if SPLIT=${split} MAX_ROWS=${rows} GPUS="$(shards ${beams})" run_eval ${C} ${tag} --num_beams ${beams} "$@"; then
            unset RESUME_SPREAD; echo "$(date '+%F %T') done ${split} n${rows} ${tag}"; return 0
        fi
        echo "${split} ${tag}: attempt ${i} failed; resuming in 60 s"; sleep 60
        export RESUME_SPREAD=1
    done
    unset RESUME_SPREAD; echo "$(date '+%F %T') GAVE UP ${split} n${rows} ${tag}"; return 1
}

for split in ${SPLITS:-valid test}; do
    ce=sasrec_logits/ce/${C}_${split}.npy
    for stage in ${STAGES:-llm df width dbs check}; do
        echo "$(date '+%F %T') ${split}: ${stage}"
        case ${stage} in
            llm) run ${split} 5000 10 base
                 run ${split} 5000 10 rln --length_penalty 0.0 ;;
            df) for v in ce bce; do
                    for a in ${ALPHAS}; do
                        for lp in 0.0 1.0; do
                            prefix=d3; [ ${lp} = 1.0 ] && prefix=d3ln
                            run ${split} 5000 10 ${prefix}_${v}_a${a}_t1.0 --length_penalty ${lp} --temperature 1.0 \
                                --logits_file sasrec_logits/${v}/${C}_${split}.npy --guidance_scale ${a}
                        done
                    done
                done ;;
            width) for b in 20 30 40 50; do
                       run ${split} 5000 ${b} rln_b${b} --length_penalty 0.0
                       run ${split} 5000 ${b} d3_ce_a0.7_b${b}_t1.0 --length_penalty 0.0 --temperature 1.0 --logits_file ${ce} --guidance_scale 0.7
                   done ;;
            dbs) for cfg in ${DBS}; do
                     g=${cfg%%:*}; l=${cfg##*:}
                     run ${split} 5000 10 dbs_g${g}_l${l} --length_penalty 0.0 --num_beam_groups ${g} --diversity_penalty ${l}
                 done
                 for b in 5 2 1; do run ${split} 5000 ${b} rln_b${b} --length_penalty 0.0; done ;;
            check) if [ ${split} = valid ]; then
                       run valid 500 10 d3_ce_a0.0_t1.0 --length_penalty 0.0 --temperature 1.0 --logits_file ${ce} --guidance_scale 0.0
                   fi ;;
            *) echo "unknown stage ${stage}"; exit 1 ;;
        esac
    done
done
echo "$(date '+%F %T') games_runs.sh finished"
