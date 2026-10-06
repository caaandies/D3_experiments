# Download the raw Amazon-2018 files of one category and build data/Amazon/{train,valid,test,info}.
# The original datarepo.eng.ucsd.edu links return 404; mcauleylab.ucsd.edu hosts the same files.
# Usage (venv active): bash prepare_data.sh Sports_and_Outdoors
set -euo pipefail
cd "$(dirname "$0")"
CATEGORY=${1:?usage: bash prepare_data.sh <category>}
BASE=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2

mkdir -p data/Amazon
for f in categoryFiles/${CATEGORY}.json metaFiles2/meta_${CATEGORY}.json
do
    name=$(basename ${f})
    if [ ! -f data/${name} ]; then
        curl -fL -C - -o data/${name}.gz ${BASE}/${f}.gz
        gunzip -kf data/${name}.gz
    fi
done

# process.py reads ../meta_<category>.json and ../<category>.json and writes ./{info,train,valid,test}.
# Absolute script path: data may be a symlink, so a relative ../../code would resolve physically.
PROCESS=$(pwd)/code/process.py
(cd data/Amazon && python ${PROCESS} --category ${CATEGORY})
