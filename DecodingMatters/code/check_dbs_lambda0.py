"""Check: is diverse beam search with G groups and lambda -> 0 the plain RLN beam search with 10/G beams, every title G times?
That holds mathematically (with lambda = 0 the G groups are independent, identical (10/G)-beam searches). transformers refuses
lambda = 0 with groups, so the DBS side uses lambda = 1e-4 (tag dbs_g<G>_l0.0001); the plain side is tag rln_b<10/G>. Per G: the share
of rows with identical ordered lists and identical title sets, HR@10 of both, and the median |score difference| of the titles found
by both (the scores differ through bf16 numerics: the model sees 10 rows in DBS, 10/G in the plain run; lambda adds 1e-4 per token).
Writes reports/dbs_<name>_lambda0_check.csv.
Usage (from DecodingMatters/): python code/check_dbs_lambda0.py --split valid --name games [--groups 2,5,10]
"""
import json
import os

import fire
import numpy as np
import pandas as pd

from d3_utils import as_list, norm_title, per_row, run_path, sampled_rows, split_csv


def load(path):
    data = json.load(open(path))
    return ([[norm_title(p) for p in as_list(r['predict'])] for r in data],
            [as_list(r['predict_score']) for r in data])


def main(split='valid', max_rows=5000, name='games', groups=(2, 5, 10), category='Video_Games', data_dir='data', out_dir='reports'):
    groups = groups if isinstance(groups, (list, tuple)) else [groups]
    targets = [norm_title(t) for t in sampled_rows(split_csv(category, split, data_dir), max_rows)['item_title']]
    out = []
    for g in groups:
        p_dbs, p_plain = run_path(category, split, max_rows, f'dbs_g{g}_l0.0001'), run_path(category, split, max_rows, f'rln_b{10 // g}')
        if not (os.path.exists(p_dbs) and os.path.exists(p_plain)):
            print(f'G={g}: runs missing, skipped')
            continue
        a, sa = load(p_dbs)
        b0, sb = load(p_plain)
        b = [[t for t in l for _ in range(g)] for l in b0]
        diff = [abs(s - dict(zip(tb, ssb))[t]) for ta, ssa, tb, ssb in zip(a, sa, b0, sb) for t, s in zip(ta, ssa) if t in tb]
        out.append({'split': split, 'rows': len(a), 'G': g, 'plain run': f'rln_b{10 // g}',
                    'identical ordered lists': round(float(np.mean([x == y for x, y in zip(a, b)])), 4),
                    'identical title sets': round(float(np.mean([set(x) == set(y) for x, y in zip(a, b)])), 4),
                    'HR@10 DBS lambda=1e-4': round(float(per_row(a, targets)[0][0][10].mean()), 4),
                    'HR@10 plain x G': round(float(per_row(b, targets)[0][0][10].mean()), 4),
                    'median |score difference|, shared titles': round(float(np.median(diff)), 4)})
    df = pd.DataFrame(out)
    df.to_csv(f'{out_dir}/dbs_{name}_lambda0_check.csv', index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    fire.Fire(main)
