# Sourced by evaluate.sh, evaluate2.sh and sweep_alpha.sh. Run from the DecodingMatters/ directory.
MODEL_ROOT=${MODEL_ROOT:-./output_dir}   # <MODEL_ROOT>/<category>/ holds the fine-tuned LLM + tokenizer
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}          # one shard per entry; repeat an id to run several shards on one GPU
SPLIT=${SPLIT:-test}                     # valid (tune hyper-parameters here) or test (report once at the end)
MAX_ROWS=${MAX_ROWS:-}                   # optional random subset of the rows, e.g. for tuning on valid

# run_eval <category> <tag> [extra evaluate.py args...]
# Shards the csv of $SPLIT over GPUS, runs evaluate.py on every shard in parallel, merges the shards into
# <MODEL_ROOT>/<category>/final_result_<split>[_n<MAX_ROWS>]_<tag>.json and prints NDCG/HR.
# Skips the run if that file exists (FORCE=1 to redo).
run_eval() {
    local category=$1 tag=$2; shift 2
    local train_file=$(ls ./data/Amazon/train/${category}*11.csv)
    local eval_file=$(ls ./data/Amazon/${SPLIT}/${category}*11.csv)
    local info_file=$(ls ./data/Amazon/info/${category}*.txt)
    local name=${SPLIT}${MAX_ROWS:+_n${MAX_ROWS}}_${tag}
    local tmp=./temp/${category}_${name}
    local out=${MODEL_ROOT}/${category}/final_result_${name}.json
    local n_shards=$(echo ${GPUS} | wc -w)

    if [ -f ${out} ] && [ -z "${FORCE:-}" ]; then echo "skip ${out} (exists)"; return; fi
    [ -z "${RESUME:-}" ] && rm -f ${tmp}/*.json
    python ./code/split.py --input_path ${eval_file} --output_path ${tmp} --n_shards ${n_shards} \
        ${MAX_ROWS:+--max_rows ${MAX_ROWS}}
    # RESUME=1: keep the shards whose json already exists (written only when a shard finished) and run the others;
    # RESUME_SPREAD=1 additionally spreads the pending shards evenly over the distinct GPUs of $GPUS (e.g. after a CUDA OOM).
    local gpus=(${GPUS}) uniq=($(echo ${GPUS} | tr ' ' '\n' | sort -un)) pids=() i=0 k=0 gpu
    for i in $(seq 0 $((n_shards - 1))); do
        if [ -n "${RESUME:-}" ] && [ -f ${tmp}/${i}.json ]; then echo "shard ${i}: finished earlier, skipped"; continue; fi
        gpu=${gpus[$i]}
        if [ -n "${RESUME_SPREAD:-}" ]; then gpu=${uniq[$((k % ${#uniq[@]}))]}; k=$((k + 1)); fi
        CUDA_VISIBLE_DEVICES=${gpu} python ./code/evaluate.py \
            --base_model ${MODEL_ROOT}/${category}/ --train_file ${train_file} \
            --info_file ${info_file} --category ${category} \
            --test_data_path ${tmp}/${i}.csv --result_json_data ${tmp}/${i}.json "$@" &
        pids+=($!)
    done
    local failed=0
    for pid in "${pids[@]}"; do wait ${pid} || failed=1; done   # wait for ALL shards (no orphans), then report a failure
    if [ ${failed} -ne 0 ]; then echo "run_eval ${category} ${tag}: some shards failed (rerun with RESUME=1 RESUME_SPREAD=1)"; return 1; fi
    python ./code/merge.py --input_path ${tmp} --output_path ${out} --n_shards ${n_shards}
    python ./code/calc.py --path ${out} --item_path ${info_file}
}
