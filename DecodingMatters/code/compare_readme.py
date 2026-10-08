"""Compare the baseline (no assistant) results of the released checkpoints with the README table of the repo.

README gives NDCG@10 and HR@10 rounded to 3 decimals on the full test. A run on a random subset has a sampling error;
the z column is (ours - README) / SE of our subset estimate (README rounding, +-0.0005, is ignored).

Usage (from DecodingMatters/): python code/compare_readme.py --max_rows 5000
"""
import os

import fire
import numpy as np

from summarize import row_scores

README = {  # category: (NDCG@10, HR@10)
    'CDs_and_Vinyl': (0.077, 0.109), 'Video_Games': (0.052, 0.085), 'Toys_and_Games': (0.053, 0.096),
    'Sports_and_Outdoors': (0.099, 0.120), 'Books': (0.018, 0.027)}


def main(max_rows=None, tag='base', split='test', model_root='output_dir'):
    name = f'final_result_{split}' + (f'_n{max_rows}' if max_rows else '') + f'_{tag}.json'
    print(f'{"category":20s} {"rows":>6s} {"HR@10":>8s} {"+-SE":>7s} {"README":>7s} {"z":>6s} | '
          f'{"NDCG@10":>8s} {"+-SE":>7s} {"README":>7s} {"z":>6s}')
    for category, (r_ndcg, r_hr) in README.items():
        path = f'{model_root}/{category}/{name}'
        if not os.path.exists(path):
            print(f'{category:20s} (no {name})')
            continue
        hit, ndcg = row_scores(path, ks=(10,))
        n = len(hit[10])
        cells = []
        for x, ref in ((hit[10], r_hr), (ndcg[10], r_ndcg)):
            se = x.std(ddof=1) / np.sqrt(n)
            cells.append(f'{x.mean():8.4f} {se:7.4f} {ref:7.3f} {(x.mean() - ref) / se:6.1f}')
        print(f'{category:20s} {n:6d} {cells[0]} | {cells[1]}')


if __name__ == '__main__':
    fire.Fire(main)
