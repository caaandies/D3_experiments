"""Analysis of E7 (diverse beam search) and E8 (assistant with length normalisation) on one fixed row sample.

Runs are found by file name in output_dir/<category>/final_result_<split>_n<rows>_<tag>.json:
  rln (RLN-10), ln (length-normalised, no assistant; on the test sample tag base), d3_<variant>_a<alpha>_t1.0 (RLN + assistant), d3ln_<variant>_a<alpha>_t1.0 (length-normalised + assistant),
  dbs_g<groups>_l<lambda> (diverse beam search, RLN, no assistant), dbs_g<groups>_l0.0001 (the near-zero-lambda control of G groups).
Writes reports/e8_<name>_{accuracy,effects,diversity}.csv and reports/e7_<name>_{accuracy,diversity}.csv (';' separates the CI ends).
Usage (from DecodingMatters/): python code/analyze_e7_e8.py --category Video_Games --variant ce --name games_ce
"""
import glob
import os

import fire
import numpy as np
import pandas as pd

from analyze_e6 import B, fmt, lists_from_json, per_row
from d3_utils import norm_title, sampled_rows
from diversity import Diversity

DBS = [(2, 0.5), (2, 1.0), (5, 0.5), (5, 1.0), (10, 0.5), (10, 1.0), (10, 2.0)]


def main(category='Video_Games', split='valid', max_rows=5000, variant='ce', name='games_ce', alphas=(0.9, 0.7, 0.5, 0.3), out_dir='reports', data_dir='data'):
    alphas = [float(a) for a in (alphas if isinstance(alphas, (list, tuple)) else [alphas])]
    rows = sampled_rows(glob.glob(f'{data_dir}/Amazon/{split}/{category}_5_*11.csv')[0], max_rows)
    targets = [norm_title(t) for t in rows['item_title']]
    n = len(targets)
    idx = np.random.default_rng(0).integers(0, n, size=(B, n), dtype=np.int32)
    base = f'output_dir/{category}/final_result_{split}_n{max_rows}_'

    runs = {}
    def add(label, tag):
        if os.path.exists(base + tag + '.json'):
            runs[label] = lists_from_json(base + tag + '.json')
    add('RLN-10', 'rln')
    add('LN-10', 'ln')
    if 'LN-10' not in runs:
        add('LN-10', 'base')   # the test sample's LN-10 is the README check run of repro_baseline.sh (tag base, same decoding)
    for a in alphas:
        add(f'D3 a={a}', f'd3_{variant}_a{a}_t1.0')
        add(f'D3-LN a={a}', f'd3ln_{variant}_a{a}_t1.0')
    for g, l in DBS:
        add(f'DBS G={g} lambda={l}', f'dbs_g{g}_l{l}')
    ctrl = {}   # control of G groups: lambda = 1e-4 in the same code path (transformers refuses lambda = 0; see check_dbs_lambda0.py)
    for g in sorted({g for g, _ in DBS}):
        if os.path.exists(base + f'dbs_g{g}_l0.0001.json'):
            ctrl[g] = f'DBS G={g} lambda=0.0001 (control)'
            runs[ctrl[g]] = lists_from_json(base + f'dbs_g{g}_l0.0001.json')
    assert 'RLN-10' in runs and 'LN-10' in runs, 'RLN-10 / LN-10 reference runs are missing'
    sc = {k: per_row(v, targets)[0] for k, v in runs.items()}       # (hit, ndcg) dicts keyed by K
    H = lambda k, K=10: sc[k][0][K]
    N = lambda k, K=10: sc[k][1][K]
    os.makedirs(out_dir, exist_ok=True)

    def acc_rows(keys, ref):
        out = ['run,HR@5,HR@10,NDCG@5,NDCG@10,dHR@10 vs %s [95%% CI],dNDCG@10 vs %s [95%% CI]' % (ref, ref)]
        for k in keys:
            out.append(f'{k},{H(k, 5).mean():.4f},{H(k).mean():.4f},{N(k, 5).mean():.4f},{N(k).mean():.4f},{fmt(H(k) - H(ref), idx)},{fmt(N(k) - N(ref), idx)}')
        return out

    # ---- E8: the 2x2 {LN, RLN} x {no assistant, assistant} ----
    e8 = [k for k in runs if k in ('LN-10', 'RLN-10') or k.startswith('D3')]
    open(f'{out_dir}/e8_{name}_accuracy.csv', 'w').write('\n'.join(acc_rows(e8, 'LN-10')) + '\n')
    eff = ['alpha,metric,RLN effect without assistant (RLN-10 - LN-10),assistant effect under LN (D3-LN - LN-10),assistant effect under RLN (D3 - RLN-10),'
           'interaction ((D3 - RLN-10) - (D3-LN - LN-10)),RLN effect with assistant (D3 - D3-LN)']
    for a in alphas:
        if f'D3 a={a}' not in runs or f'D3-LN a={a}' not in runs:
            continue
        for m, f in (('HR@10', H), ('NDCG@10', N)):
            d3, d3ln, rln, ln = f(f'D3 a={a}'), f(f'D3-LN a={a}'), f('RLN-10'), f('LN-10')
            eff.append(f'{a},{m},{fmt(rln - ln, idx)},{fmt(d3ln - ln, idx)},{fmt(d3 - rln, idx)},{fmt((d3 - rln) - (d3ln - ln), idx)},{fmt(d3 - d3ln, idx)}')
    open(f'{out_dir}/e8_{name}_effects.csv', 'w').write('\n'.join(eff) + '\n')

    # ---- E7: diverse beam search (only where DBS runs exist), against RLN-10 and against the same G with lambda = 1e-4 ----
    dbs = {f'DBS G={g} lambda={l}': g for g, l in DBS if f'DBS G={g} lambda={l}' in runs}
    e7 = ['RLN-10'] + list(ctrl.values()) + list(dbs)
    if dbs:
        out = acc_rows(e7, 'RLN-10')
        out[0] += ',dHR@10 vs lambda=1e-4 control [95% CI],dNDCG@10 vs lambda=1e-4 control [95% CI]'
        for i, k in enumerate(e7, start=1):
            c = ctrl.get(dbs.get(k))
            out[i] += f',{fmt(H(k) - H(c), idx)},{fmt(N(k) - N(c), idx)}' if c else ',,'
        open(f'{out_dir}/e7_{name}_accuracy.csv', 'w').write('\n'.join(out) + '\n')

    # ---- diversity of every run ----
    D = Diversity(category, data_dir=data_dir)
    div = {k: D.run_metrics([l[:10] for l in lists], rows)[1] for k, lists in runs.items()}
    divdf = pd.DataFrame(div).T
    divdf.insert(0, 'HR@10', [H(k).mean() for k in divdf.index])
    divdf.loc[[k for k in divdf.index if k in e8]].to_csv(f'{out_dir}/e8_{name}_diversity.csv', float_format='%.4f')
    if dbs:
        divdf.loc[[k for k in divdf.index if k in e7]].to_csv(f'{out_dir}/e7_{name}_diversity.csv', float_format='%.4f')
    for f in [f'e8_{name}_accuracy', f'e8_{name}_effects'] + ([f'e7_{name}_accuracy'] if dbs else []):
        print(open(f'{out_dir}/{f}.csv').read())
    pd.set_option('display.width', 250)
    print(divdf.round(3).to_string())


if __name__ == '__main__':
    fire.Fire(main)
