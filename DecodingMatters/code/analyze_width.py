"""M2 (EXPERIMENTS.md): decoding fusion vs late fusion as a function of the beam width B, on one fixed row sample, one alpha.

For every width B with all three runs present:
  DF-B   = D3 with B beams (tag d3_<variant>_a<alpha>[_b<B>]_t1.0), its first 10 of B (sorted by the mixed score F);
  LF-B   = late fusion of the LLM-only B-beam pool (tag rln[_b<B>]) by F, top 10 (reports/fusion_<name>_pool<B>.npz, code/late_fusion.py);
  RLN-B  = the LLM-only B-beam run, its first 10 (context: the width effect without the assistant).
Writes reports/m2_<name>_width.csv: HR@10 / NDCG@10 of the three, DF-B - LF-B with paired-bootstrap 95% CIs (same resampled rows for
every B), and the share of DF-B's top-10 titles that are among the LLM's own B beams.
Usage (from DecodingMatters/): python code/analyze_width.py --category Video_Games --variant ce --name games_ce --alpha 0.7
"""
import glob
import os

import fire
import numpy as np

from analyze_e6 import B, fmt, lists_from_json, lists_from_npz, load_npz, per_row
from d3_utils import norm_title, sampled_rows


def main(category='Video_Games', split='valid', max_rows=5000, variant='ce', name='games_ce', alpha=0.7, widths=(10, 20, 30, 40, 50),
         out_dir='reports', data_dir='data'):
    alpha = float(alpha)
    rows = sampled_rows(glob.glob(f'{data_dir}/Amazon/{split}/{category}_5_*11.csv')[0], max_rows)
    targets = [norm_title(t) for t in rows['item_title']]
    idx = np.random.default_rng(0).integers(0, len(targets), size=(B, len(targets)), dtype=np.int32)
    base = f'output_dir/{category}/final_result_{split}_n{max_rows}_'

    lines = ['beams,HR@10 DF,HR@10 LF,HR@10 RLN top10,NDCG@10 DF,NDCG@10 LF,NDCG@10 RLN top10,'
             'dHR@10 DF-LF [95% CI],dNDCG@10 DF-LF [95% CI],share of DF top-10 titles in the LLM pool']
    for b in widths:
        sfx = '' if b == 10 else f'_b{b}'
        p_df, p_rln, p_lf = base + f'd3_{variant}_a{alpha}{sfx}_t1.0.json', base + f'rln{sfx}.json', f'{out_dir}/fusion_{name}_pool{b}.npz'
        if not all(os.path.exists(p) for p in (p_df, p_rln, p_lf)):
            print(f'B={b}: runs missing, skipped')
            continue
        df = [l[:10] for l in lists_from_json(p_df)]
        pool = lists_from_json(p_rln)
        rln = [l[:10] for l in pool]
        lf = lists_from_npz(load_npz(p_lf), alpha)
        (h_df, n_df), _ = per_row(df, targets)
        (h_lf, n_lf), _ = per_row(lf, targets)
        (h_rln, n_rln), _ = per_row(rln, targets)
        in_pool = np.mean([t in set(p) for d, p in zip(df, pool) for t in d])
        lines.append(f'{b},{h_df[10].mean():.4f},{h_lf[10].mean():.4f},{h_rln[10].mean():.4f},{n_df[10].mean():.4f},{n_lf[10].mean():.4f},'
                     f'{n_rln[10].mean():.4f},{fmt(h_df[10] - h_lf[10], idx)},{fmt(n_df[10] - n_lf[10], idx)},{in_pool:.4f}')
    os.makedirs(out_dir, exist_ok=True)
    open(f'{out_dir}/m2_{name}_width.csv', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    fire.Fire(main)
