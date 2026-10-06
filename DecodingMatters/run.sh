# Fine-tune the base LLM on one or more categories (not needed if you use the released checkpoints).
# Usage: BASE_MODEL=/path/to/Qwen2-0.5B CATEGORIES="Sports_and_Outdoors" bash run.sh
set -euo pipefail
cd "$(dirname "$0")"
BASE_MODEL=${BASE_MODEL:?set BASE_MODEL to the base LLM directory}
NPROC=${NPROC:-8}

for category in ${CATEGORIES:-Toys_and_Games Sports_and_Outdoors CDs_and_Vinyl Video_Games Books}
do
    train_file=$(ls ./data/Amazon/train/${category}*11.csv)
    eval_file=$(ls ./data/Amazon/valid/${category}*11.csv)
    echo ${train_file} ${eval_file}
    torchrun --nproc_per_node=${NPROC} --nnodes=1 ./code/train.py \
        --base_model ${BASE_MODEL} \
        --train_file ${train_file} \
        --eval_file ${eval_file} \
        --output_dir ./output_dir/${category} \
        --category ${category}
    cp ${BASE_MODEL%/}/*token* ./output_dir/${category}/
done
