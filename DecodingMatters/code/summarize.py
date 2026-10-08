import json
import math
import os

import fire
import numpy as np


def row_scores(path, ks=(5, 10)):
    """Per-row hit (0/1) and NDCG for every K of a merged result json, with the same matching and NDCG as calc.py
    (K=5,10 as in the paper; calc.py keeps the last match)."""
    data = json.load(open(path))
    hit = {k: np.zeros(len(data)) for k in ks}
    ndcg = {k: np.zeros(len(data)) for k in ks}
    for r, sample in enumerate(data):
        target = sample['output'][0] if isinstance(sample['output'], list) else sample['output']
        target = target.strip(" \n\"")
        preds = [p.strip(" \n").strip("\"").strip(" ") for p in sample['predict']]
        rank = 1000000
        for i, p in enumerate(preds):
            if p == target:
                rank = i
        for k in ks:
            if rank < k:
                hit[k][r] = 1
                ndcg[k][r] = 1 / math.log2(rank + 2)
    return hit, ndcg


def metrics(path, ks=(5, 10)):
    """HR@K / NDCG@K of a merged result json (mean over rows)."""
    hit, ndcg = row_scores(path, ks)
    n = len(hit[ks[0]])
    return n, {f'HR@{k}': hit[k].mean() for k in ks} | {f'NDCG@{k}': ndcg[k].mean() for k in ks}


def main(*paths):
    rows = []
    for path in paths:
        n, m = metrics(path)
        rows.append((os.path.basename(path).replace('final_result_', '').replace('.json', ''), n, m))
    print(f'{"run":58s} {"rows":>6s} {"HR@5":>7s} {"HR@10":>7s} {"NDCG@5":>7s} {"NDCG@10":>8s}')
    for name, n, m in sorted(rows, key=lambda r: -r[2]['NDCG@10']):
        print(f'{name:58s} {n:6d} {m["HR@5"]:7.4f} {m["HR@10"]:7.4f} {m["NDCG@5"]:7.4f} {m["NDCG@10"]:8.4f}')


if __name__ == '__main__':
    fire.Fire(main)
