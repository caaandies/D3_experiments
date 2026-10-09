# Download a released BIGRec checkpoint (Qwen2-0.5B fine-tuned by the authors) into output_dir/<category>/.
# The huggingface_hub downloader stalled on the xet CDN here, and one curl connection runs at ~0.5 MB/s through the
# proxy, so the weights are fetched in PARTS parallel byte ranges (resumable). Writes output_dir/<category>/.complete.
# A proxy outage of ~1 h is survived (360 retries x 10 s per part). Usage (from DecodingMatters/): PARTS=4 bash download_checkpoint.sh Video_Games
set -euo pipefail
cd "$(dirname "$0")"
CATEGORY=${1:?usage: bash download_checkpoint.sh <category>}
PARTS=${PARTS:-4}
BASE=https://huggingface.co/USTCbaokq/BIGRec_${CATEGORY}_0.5B/resolve/main
DEST=output_dir/${CATEGORY}
mkdir -p ${DEST}

for f in added_tokens.json config.json merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
    until curl -fsSL --max-time 300 -o ${DEST}/${f} ${BASE}/${f}; do sleep 5; done
done

W=${DEST}/model.safetensors
size=$(curl -sIL "${BASE}/model.safetensors" | tr -d '\r' | awk 'tolower($1)=="content-length:"{s=$2} END{print s}')
if [ ! -f ${W} ] || [ "$(stat -c%s ${W})" != "${size}" ]; then
    chunk=$(( (size + PARTS - 1) / PARTS ))
    pids=()
    for i in $(seq 0 $((PARTS - 1))); do
        (
            start=$((i * chunk)); end=$((start + chunk - 1)); [ ${end} -ge ${size} ] && end=$((size - 1))
            want=$((end - start + 1)); n=0; part=${W}.part${i}
            while [ "$(stat -c%s ${part} 2>/dev/null || echo 0)" -lt ${want} ]; do
                have=$(stat -c%s ${part} 2>/dev/null || echo 0)
                curl -fsSL -r $((start + have))-${end} --connect-timeout 30 --speed-limit 1000 --speed-time 120 \
                    -o - "${BASE}/model.safetensors" >> ${part} || { n=$((n + 1)); [ ${n} -ge 360 ] && exit 1; sleep 10; }
            done
        ) &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait ${p}; done
    cat $(for i in $(seq 0 $((PARTS - 1))); do echo ${W}.part${i}; done) > ${W}
    rm -f ${W}.part*
fi
[ "$(stat -c%s ${W})" = "${size}" ] || { echo "size mismatch for ${W}"; exit 1; }
python -c "
from safetensors import safe_open
with safe_open('${W}', 'pt') as f: print('safetensors header ok,', len(list(f.keys())), 'tensors')"
touch ${DEST}/.complete
echo "checkpoint ${CATEGORY} complete"
