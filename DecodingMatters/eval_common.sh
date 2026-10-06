# Sourced by evaluate.sh and evaluate2.sh. Run from the DecodingMatters/ directory.
MODEL_ROOT=${MODEL_ROOT:-./output_dir}   # <MODEL_ROOT>/<category>/ holds the fine-tuned LLM + tokenizer
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}          # one test shard per listed GPU

# run_eval <category> <tag> [extra evaluate.py args...]
# Shards the test csv over GPUS, runs evaluate.py on every shard in parallel,
# merges the shards into <MODEL_ROOT>/<category>/final_result_<tag>.json and prints NDCG/HR.
run_eval() {
    local category=$1 tag=$2; shift 2
    local train_file=$(ls ./data/Amazon/train/${category}*11.csv)
    local test_file=$(ls ./data/Amazon/test/${category}*11.csv)
    local info_file=$(ls ./data/Amazon/info/${category}*.txt)
    local tmp=./temp/${category}_${tag}
    local out=${MODEL_ROOT}/${category}/final_result_${tag}.json
    local n_shards=$(echo ${GPUS} | wc -w)

    python ./code/split.py --input_path ${test_file} --output_path ${tmp} --n_shards ${n_shards}
    local pids=() i=0
    for gpu in ${GPUS}; do
        CUDA_VISIBLE_DEVICES=${gpu} python ./code/evaluate.py \
            --base_model ${MODEL_ROOT}/${category}/ --train_file ${train_file} \
            --info_file ${info_file} --category ${category} \
            --test_data_path ${tmp}/${i}.csv --result_json_data ${tmp}/${i}.json "$@" &
        pids+=($!)
        i=$((i + 1))
    done
    for pid in "${pids[@]}"; do wait ${pid}; done   # propagates a failing shard under set -e
    python ./code/merge.py --input_path ${tmp} --output_path ${out} --n_shards ${n_shards}
    python ./code/calc.py --path ${out} --item_path ${info_file}
}
