# Train the SASRec grids (CE and BCE, lr x weight decay) for several categories and export the logits of the best config
# per loss (chosen on valid NDCG@10). One process per (category, loss, lr); finished configs are skipped on re-runs.
# Usage (venv active, from DecodingMatters/): CATEGORIES="Video_Games CDs_and_Vinyl" GPUS="0 1 2 3" bash sasrec/train_all.sh
# JOBS = concurrent processes (default 2 per GPU). Extra arguments are passed to train_sasrec.py (e.g. --epochs 100).
set -euo pipefail
cd "$(dirname "$0")/.."
CATEGORIES=${CATEGORIES:?set CATEGORIES}
GPUS=(${GPUS:-0 1 2 3})
JOBS=${JOBS:-$(( ${#GPUS[@]} * 2 ))}
LOSSES=${LOSSES:-"ce bce"}
LRS=${LRS:-"1e-2 1e-3 1e-4"}
mkdir -p ../logs

for category in ${CATEGORIES}; do
    i=0
    for loss in ${LOSSES}; do
        for lr in ${LRS}; do
            echo "${category} ${loss} ${lr} ${GPUS[$((i % ${#GPUS[@]}))]}"
            i=$((i + 1))
        done
    done
done | xargs -P ${JOBS} -L 1 bash -c '
    python sasrec/train_sasrec.py --mode train --category $0 --loss $1 --lrs $2 --device cuda:$3 '"$*"' \
        > ../logs/sasrec_$0_$1_lr$2.log 2>&1'

for category in ${CATEGORIES}; do
    for loss in ${LOSSES}; do
        python sasrec/train_sasrec.py --mode select --category ${category} --loss ${loss} --tag ${loss} \
            --device cuda:${GPUS[0]} "$@" > ../logs/sasrec_${category}_${loss}_select.log 2>&1
    done
done
