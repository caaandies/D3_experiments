# Download the raw Amazon-2018 files of one category and build data/Amazon/{train,valid,test,info}.
# The original datarepo.eng.ucsd.edu links return 404; mcauleylab.ucsd.edu hosts the same files.
# Usage (venv active): bash prepare_data.sh Sports_and_Outdoors
#
# Books has ~51M reviews (11.7 GB gz) and process.py keeps all reviews in RAM. With SINCE=<unix time> the reviews are
# stream-filtered to time >= SINCE into data/<category>_5.json, which process.py reads first. The result is identical as
# long as SINCE precedes the start of the window process.py settles on (see the info/<category>_5_<y>-<m>-... file name).
set -euo pipefail
cd "$(dirname "$0")"
CATEGORY=${1:?usage: bash prepare_data.sh <category>}
BASE=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2

# resumable download with retries (curl 7.61 has no --retry-all-errors)
fetch() {
    local url=$1 dest=$2 n=0
    until curl -fsSL -C - --connect-timeout 30 --speed-limit 1000 --speed-time 120 -o "${dest}" "${url}"; do
        gzip -t "${dest}" 2>/dev/null && break   # already complete: curl cannot resume past the end
        n=$((n + 1))
        [ ${n} -ge 30 ] && { echo "giving up on ${url}"; return 1; }
        sleep 10
    done
}

# PARTS=<n>: download a file in n parallel byte ranges (the proxy limits one connection to ~0.5 MB/s, not the total)
fetch_parallel() {
    local url=$1 dest=$2 parts=$3 i pids=()
    local size=$(curl -sIL "${url}" | tr -d '\r' | awk 'tolower($1)=="content-length:"{s=$2} END{print s}')
    local chunk=$(( (size + parts - 1) / parts ))
    for i in $(seq 0 $((parts - 1))); do
        (
            start=$((i * chunk)); end=$((start + chunk - 1)); [ ${end} -ge ${size} ] && end=$((size - 1))
            want=$((end - start + 1)); n=0; part=${dest}.part${i}
            while [ "$(stat -c%s ${part} 2>/dev/null || echo 0)" -lt ${want} ]; do
                have=$(stat -c%s ${part} 2>/dev/null || echo 0)
                curl -fL -r $((start + have))-${end} --connect-timeout 30 --speed-limit 1000 --speed-time 120 \
                    -o - "${url}" >> ${part} || { n=$((n + 1)); [ ${n} -ge 30 ] && exit 1; sleep 10; }
            done
        ) &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait ${p}; done
    cat $(for i in $(seq 0 $((parts - 1))); do echo ${dest}.part${i}; done) > ${dest}
    rm -f ${dest}.part*
}
download() { if [ "${PARTS:-1}" -gt 1 ]; then fetch_parallel "$1" "$2" "${PARTS}"; else fetch "$1" "$2"; fi; }

mkdir -p data/Amazon
for f in categoryFiles/${CATEGORY}.json metaFiles2/meta_${CATEGORY}.json
do
    name=$(basename ${f})
    if [ -n "${SINCE:-}" ] && [ "${name}" = "${CATEGORY}.json" ]; then
        if [ ! -f data/${CATEGORY}_5.json ]; then
            download ${BASE}/${f}.gz data/${name}.gz
            zcat data/${name}.gz | python code/filter_reviews.py ${SINCE} > data/${CATEGORY}_5.json.tmp
            mv data/${CATEGORY}_5.json.tmp data/${CATEGORY}_5.json
        fi
    elif [ ! -f data/${name} ]; then
        download ${BASE}/${f}.gz data/${name}.gz
        gunzip -kf data/${name}.gz
    fi
done

# process.py reads ../meta_<category>.json and ../<category>.json and writes ./{info,train,valid,test}.
# Absolute script path: data may be a symlink, so a relative ../../code would resolve physically.
PROCESS=$(pwd)/code/process.py
(cd data/Amazon && python ${PROCESS} --category ${CATEGORY})
