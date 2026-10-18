"""H3 check: is diverse beam search with G groups and lambda -> 0 the plain RLN beam search with 10/G beams, every title G times?
That holds mathematically (with lambda = 0 the G groups are independent, identical (10/G)-beam searches). transformers refuses
lambda = 0 with groups, so the DBS side uses lambda = 1e-4 (tag dbs_g<G>_l0.0001); the plain side is tag rln_b<10/G>. Prints, per G,
the share of rows with identical ordered lists and identical title sets, and HR@10 of both.
Usage (from DecodingMatters/): python code/check_dbs_lambda0.py --split valid [--max_rows 5000] [--groups 2,5,10]
"""
import glob
import os

import fire
import numpy as np

from analyze_e6 import lists_from_json, per_row
from d3_utils import norm_title, sampled_rows


def main(split='valid', max_rows=5000, groups=(2, 5, 10), category='Video_Games', data_dir='data'):
    groups = groups if isinstance(groups, (list, tuple)) else [groups]
    targets = [norm_title(t) for t in sampled_rows(glob.glob(f'{data_dir}/Amazon/{split}/{category}_5_*11.csv')[0], max_rows)['item_title']]
    base = f'output_dir/{category}/final_result_{split}_n{max_rows}_'
    for g in groups:
        p_dbs, p_plain = base + f'dbs_g{g}_l0.0001.json', base + f'rln_b{10 // g}.json'
        if not (os.path.exists(p_dbs) and os.path.exists(p_plain)):
            print(f'G={g}: runs missing, skipped')
            continue
        a = lists_from_json(p_dbs)
        b = [[t for t in l for _ in range(g)] for l in lists_from_json(p_plain)]
        n = len(a)
        same_list = np.mean([x == y for x, y in zip(a, b)])
        same_set = np.mean([set(x) == set(y) for x, y in zip(a, b)])
        h_a, h_b = per_row(a, targets)[0][0][10].mean(), per_row(b, targets)[0][0][10].mean()
        print(f'{split} n{n} G={g}: identical ordered lists {same_list:.3f}, identical title sets {same_set:.3f}; '
              f'HR@10 DBS lambda=1e-4 {h_a:.4f}, RLN-{10 // g} x{g} {h_b:.4f}')


if __name__ == '__main__':
    fire.Fire(main)
