"""Diverse beam search on the LLM alone (RLN, no assistant) on one fixed row sample: accuracy against RLN-10 and against the
near-zero-penalty control with the same number of groups, and the diversity of every arm.

Arms (label in the csv: run tag in output_dir/<category>/final_result_<split>_n<rows>_<tag>.json):
  RLN-10                              the LLM alone, 10 beams (tag rln)
  DBS G=<g> lambda=<l>                10 beams in g groups, Hamming penalty l (tag dbs_g<g>_l<l>)
  DBS G=<g> lambda=0.0001 (control)   the same g with lambda = 1e-4 (transformers refuses 0; see code/check_dbs_lambda0.py)
Writes reports/dbs_<name>_{accuracy,diversity}.csv (';' separates the ends of a 95% paired-bootstrap interval).
Usage (from DecodingMatters/): python code/analyze_dbs.py --split valid --name games
"""
import os

import fire
import pandas as pd

from d3_utils import bootstrap_idx, fmt, lists_from_json, norm_title, per_row, run_path, sampled_rows, split_csv
from diversity import Diversity

DBS = [(2, 0.5), (2, 1.0), (5, 0.5), (5, 1.0), (10, 0.5), (10, 1.0), (10, 2.0)]


def main(category='Video_Games', split='valid', max_rows=5000, name='games', out_dir='reports', data_dir='data'):
    rows = sampled_rows(split_csv(category, split, data_dir), max_rows)
    targets = [norm_title(t) for t in rows['item_title']]
    idx = bootstrap_idx(len(targets))
    path = lambda tag: run_path(category, split, max_rows, tag)

    runs, ctrl = {'RLN-10': lists_from_json(path('rln'))}, {}
    for g in sorted({g for g, _ in DBS}):
        ctrl[g] = f'DBS G={g} lambda=0.0001 (control)'
        runs[ctrl[g]] = lists_from_json(path(f'dbs_g{g}_l0.0001'))
    for g, l in DBS:
        runs[f'DBS G={g} lambda={l}'] = lists_from_json(path(f'dbs_g{g}_l{l}'))
    sc = {k: per_row(v, targets)[0] for k, v in runs.items()}       # (hit, ndcg) dicts keyed by K
    H = lambda k, K=10: sc[k][0][K]
    N = lambda k, K=10: sc[k][1][K]
    os.makedirs(out_dir, exist_ok=True)

    acc = ['run,HR@5,HR@10,NDCG@5,NDCG@10,dHR@10 vs RLN-10 [95% CI],dNDCG@10 vs RLN-10 [95% CI],'
           'dHR@10 vs lambda=1e-4 control [95% CI],dNDCG@10 vs lambda=1e-4 control [95% CI]']
    groups = {f'DBS G={g} lambda={l}': g for g, l in DBS}
    for k in runs:
        c = ctrl.get(groups.get(k))
        acc.append(f'{k},{H(k, 5).mean():.4f},{H(k).mean():.4f},{N(k, 5).mean():.4f},{N(k).mean():.4f},'
                   f'{fmt(H(k) - H("RLN-10"), idx)},{fmt(N(k) - N("RLN-10"), idx)},'
                   + (f'{fmt(H(k) - H(c), idx)},{fmt(N(k) - N(c), idx)}' if c else ','))
    open(f'{out_dir}/dbs_{name}_accuracy.csv', 'w').write('\n'.join(acc) + '\n')

    D = Diversity(category, data_dir=data_dir)
    divdf = pd.DataFrame({k: D.run_metrics(lists, rows)[1] for k, lists in runs.items()}).T
    divdf.insert(0, 'HR@10', [H(k).mean() for k in divdf.index])
    divdf.to_csv(f'{out_dir}/dbs_{name}_diversity.csv', float_format='%.4f')
    print(open(f'{out_dir}/dbs_{name}_accuracy.csv').read())
    pd.set_option('display.width', 250)
    print(divdf.round(3).to_string())


if __name__ == '__main__':
    fire.Fire(main)
