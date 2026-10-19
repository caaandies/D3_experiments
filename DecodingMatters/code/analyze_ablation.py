"""The paper's ablation on one fixed row sample: length normalisation (LN) or not (RLN) x the assistant off or on, accuracy with the
effects of both components and the diversity of every arm.

Arms (label in the csv: run tag in output_dir/<category>/final_result_<split>_n<rows>_<tag>.json):
  LN-10              the LLM alone, default decoding with length normalisation (tag base)
  RLN-10             the LLM alone, no length normalisation (tag rln)
  DF-LN-10 a=<x>     the assistant in the length-normalised beam search (tag d3ln_<variant>_a<x>_t1.0)
  DF-10 a=<x>        the assistant in the RLN beam search, the paper's D3 (tag d3_<variant>_a<x>_t1.0)
Writes reports/ablation_<name>_{accuracy,effects,diversity}.csv (';' separates the ends of a 95% paired-bootstrap interval).
Usage (from DecodingMatters/): python code/analyze_ablation.py --split valid --variant ce --name games_ce
"""
import os

import fire
import pandas as pd

from d3_utils import bootstrap_idx, fmt, lists_from_json, norm_title, per_row, run_path, sampled_rows, split_csv
from diversity import Diversity


def main(category='Video_Games', split='valid', max_rows=5000, variant='ce', name='games_ce', alphas=(0.9, 0.7, 0.5, 0.3),
         out_dir='reports', data_dir='data'):
    alphas = [float(a) for a in (alphas if isinstance(alphas, (list, tuple)) else [alphas])]
    rows = sampled_rows(split_csv(category, split, data_dir), max_rows)
    targets = [norm_title(t) for t in rows['item_title']]
    idx = bootstrap_idx(len(targets))
    path = lambda tag: run_path(category, split, max_rows, tag)

    runs = {'RLN-10': lists_from_json(path('rln')), 'LN-10': lists_from_json(path('base'))}
    for a in alphas:
        for label, tag in ((f'DF-10 a={a}', f'd3_{variant}_a{a}_t1.0'), (f'DF-LN-10 a={a}', f'd3ln_{variant}_a{a}_t1.0')):
            if os.path.exists(path(tag)):
                runs[label] = lists_from_json(path(tag))
    sc = {k: per_row(v, targets)[0] for k, v in runs.items()}       # (hit, ndcg) dicts keyed by K
    H = lambda k, K=10: sc[k][0][K]
    N = lambda k, K=10: sc[k][1][K]
    os.makedirs(out_dir, exist_ok=True)

    acc = ['run,HR@5,HR@10,NDCG@5,NDCG@10,dHR@10 vs LN-10 [95% CI],dNDCG@10 vs LN-10 [95% CI]']
    for k in runs:
        acc.append(f'{k},{H(k, 5).mean():.4f},{H(k).mean():.4f},{N(k, 5).mean():.4f},{N(k).mean():.4f},'
                   f'{fmt(H(k) - H("LN-10"), idx)},{fmt(N(k) - N("LN-10"), idx)}')
    open(f'{out_dir}/ablation_{name}_accuracy.csv', 'w').write('\n'.join(acc) + '\n')

    eff = ['alpha,metric,RLN without the assistant (RLN-10 - LN-10),assistant under LN (DF-LN-10 - LN-10),'
           'assistant under RLN (DF-10 - RLN-10),interaction ((DF-10 - RLN-10) - (DF-LN-10 - LN-10)),'
           'RLN with the assistant (DF-10 - DF-LN-10)']
    for a in alphas:
        if f'DF-10 a={a}' not in runs or f'DF-LN-10 a={a}' not in runs:
            continue
        for m, f in (('HR@10', H), ('NDCG@10', N)):
            df, dfln, rln, ln = f(f'DF-10 a={a}'), f(f'DF-LN-10 a={a}'), f('RLN-10'), f('LN-10')
            eff.append(f'{a},{m},{fmt(rln - ln, idx)},{fmt(dfln - ln, idx)},{fmt(df - rln, idx)},'
                       f'{fmt((df - rln) - (dfln - ln), idx)},{fmt(df - dfln, idx)}')
    open(f'{out_dir}/ablation_{name}_effects.csv', 'w').write('\n'.join(eff) + '\n')

    D = Diversity(category, data_dir=data_dir)
    divdf = pd.DataFrame({k: D.run_metrics(lists, rows)[1] for k, lists in runs.items()}).T
    divdf.insert(0, 'HR@10', [H(k).mean() for k in divdf.index])
    divdf.to_csv(f'{out_dir}/ablation_{name}_diversity.csv', float_format='%.4f')
    for what in ('accuracy', 'effects'):
        print(open(f'{out_dir}/ablation_{name}_{what}.csv').read())
    pd.set_option('display.width', 250)
    print(divdf.round(3).to_string())


if __name__ == '__main__':
    fire.Fire(main)
