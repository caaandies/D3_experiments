# E7 (see EXPERIMENTS.md): diverse beam search on the LLM alone (RLN, no assistant): does forcing diversity cost or buy accuracy?
# HF group beam search: NUM_BEAMS beams in G groups, Hamming penalty lambda between groups. Same valid sample as E6.
# CONFIGS is a list of "groups:lambda" pairs; finished runs are skipped. Tag: dbs_g<groups>_l<lambda>.
# Usage: CONFIGS="2:0.5 2:1.0 5:0.5 5:1.0 10:0.5 10:1.0 10:2.0" bash e7_dbs.sh
set -euo pipefail
cd "$(dirname "$0")"
export SPLIT=valid MAX_ROWS=${MAX_ROWS:-5000}
GPUS=${GPUS:-"0 0 0 0 0 0 1 1 1 1 1 1 2 2 2 2 2 2 3 3 3 3 3 3"}
source ./eval_common.sh
C=${CATEGORY:-Video_Games}

for cfg in ${CONFIGS:-2:0.5 2:1.0 5:0.5 5:1.0 10:0.5 10:1.0 10:2.0}; do
    g=${cfg%%:*}; l=${cfg##*:}
    run_eval ${C} dbs_g${g}_l${l} --length_penalty 0.0 --num_beams 10 --num_beam_groups ${g} --diversity_penalty ${l}
done
