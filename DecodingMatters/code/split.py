import fire
import os
import pandas as pd

def split(input_path, output_path, n_shards=8, max_rows=None, seed=0):
    df = pd.read_csv(input_path)
    if max_rows:
        # random subset (for hyper-parameter search on valid). The ORIGINAL row ids are kept: they are written as
        # the 'Unnamed: 0' column and index the rows of --logits_file in evaluate.py.
        df = df.sample(n=min(int(max_rows), len(df)), random_state=seed).sort_index()
    # df = df.sample(frac=1).reset_index(drop=True)
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    df_len = len(df)
    for i in range(n_shards):
        start = i * df_len // n_shards
        end = (i+1) * df_len // n_shards
        df[start:end].to_csv(f'{output_path}/{i}.csv', index=True)

if __name__ == '__main__':
    fire.Fire(split)
