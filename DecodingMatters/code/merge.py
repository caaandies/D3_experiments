import fire
import pandas as pd
import json
from tqdm import tqdm

def merge(input_path, output_path, n_shards=8):
    data = []
    for i in tqdm(range(n_shards)):
        with open(f'{input_path}/{i}.json', 'r') as f:
            data.extend(json.load(f))
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=4)

if __name__ == '__main__':
    fire.Fire(merge)
