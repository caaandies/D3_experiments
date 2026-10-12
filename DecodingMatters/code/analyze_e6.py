"""E6 analysis: accuracy curves with paired bootstrap CIs, the ranking-vs-search decomposition, diversity, hit decomposition,
oracle/complementarity and slices, for the runs of one dataset on one fixed row sample (no alpha is picked: everything is reported).

Runs are found by file name in output_dir/<category>/final_result_<split>_n<rows>_<tag>.json:
  rln, rln_b50, d3_<variant>_a<alpha>_t1.0; late-fusion orders come from reports/fusion_<name>_pool{10,50}.npz.
Usage (from DecodingMatters/): python code/analyze_e6.py --category Video_Games --variant ce --name games_ce
"""
import ast
import glob
import json
import os

import fire
import numpy as np
import pandas as pd

from d3_utils import (as_list, hr_ndcg_from_ranks, load_catalog, norm_title, sampled_rows, sasrec_title_probs, target_rank)
from diversity import Diversity

B = 2000


def lists_from_json(path):
    return [[norm_title(p) for p in as_list(r['predict'])] for r in json.load(open(path))]


def load_npz(path):
    z = np.load(path)   # NpzFile re-reads and decompresses an array on EVERY access: read each once
    return {'alphas': z['alphas'], 'order': z['order'], 'titles': [json.loads(t) for t in z['titles']]}


def lists_from_npz(z, alpha):
    a = int(np.argmin(np.abs(z['alphas'] - alpha)))
    assert abs(z['alphas'][a] - alpha) < 1e-9, f'alpha {alpha} not in the fusion grid'
    order, titles = z['order'][a], z['titles']
    return [[titles[r][j] for j in order[r]] for r in range(len(titles))]


def per_row(lists, targets):
    ranks = [target_rank(t, l) for t, l in zip(targets, lists)]
    return hr_ndcg_from_ranks(ranks, (5, 10)), np.array(ranks)


def ci(d, idx):
    m = d[idx].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(d, idx):
    m, lo, hi = ci(d, idx)
    return f'{m:+.4f} [{lo:+.4f}; {hi:+.4f}]'   # ';' inside the interval keeps the csv columns intact


def main(category='Video_Games', split='valid', max_rows=5000, variant='ce', name='games_ce', alphas=(0.9, 0.7, 0.5, 0.3),
         out_dir='reports', data_dir='data'):
    alphas = [float(a) for a in (alphas if isinstance(alphas, (list, tuple)) else [alphas])]
    csv = glob.glob(f'{data_dir}/Amazon/{split}/{category}_5_*11.csv')[0]
    rows = sampled_rows(csv, max_rows)
    targets = [norm_title(t) for t in rows['item_title']]
    n = len(targets)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(B, n), dtype=np.int32)
    base = f'output_dir/{category}/final_result_{split}_n{max_rows}_'
    os.makedirs(out_dir, exist_ok=True)

    runs = {}
    def add(name_, lists):
        runs[name_] = lists
    for tag, label in (('rln', 'RLN-10'), ('rln_b50', 'RLN-50 (all 50)')):
        if os.path.exists(base + tag + '.json'):
            add(label, lists_from_json(base + tag + '.json'))
    if 'RLN-50 (all 50)' in runs:
        runs['RLN-50 top10'] = [l[:10] for l in runs.pop('RLN-50 (all 50)')]
    for a in alphas:
        p = base + f'd3_{variant}_a{a}_t1.0.json'
        if os.path.exists(p):
            add(f'D3 a={a}', lists_from_json(p))
        p = base + f'd3_{variant}_a{a}_b50_t1.0.json'     # D3 with 50 beams: the top 10 of its 50 (sorted by the mixed score)
        if os.path.exists(p):
            add(f'D3-50 a={a}', [l[:10] for l in lists_from_json(p)])
    for K in (10, 50):
        p = f'{out_dir}/fusion_{name}_pool{K}.npz'
        if os.path.exists(p):
            z = load_npz(p)
            for a in alphas:
                add(f'fuse{K} a={a}', lists_from_npz(z, a))
    assert 'RLN-10' in runs, 'the RLN-10 reference run is missing'

    scores = {k: per_row(v, targets) for k, v in runs.items()}
    ref_hit, ref_ndcg = scores['RLN-10'][0]

    # 1) accuracy with paired deltas vs RLN-10
    lines = ['run,HR@5,HR@10,NDCG@5,NDCG@10,dHR@10 vs RLN-10 [95% CI],dNDCG@10 vs RLN-10 [95% CI],dHR@5 vs RLN-10 [95% CI]']
    for k, ((hit, ndcg), _) in scores.items():
        lines.append(f'{k},{hit[5].mean():.4f},{hit[10].mean():.4f},{ndcg[5].mean():.4f},{ndcg[10].mean():.4f},'
                     f'{fmt(hit[10] - ref_hit[10], idx)},{fmt(ndcg[10] - ref_ndcg[10], idx)},{fmt(hit[5] - ref_hit[5], idx)}')
    open(f'{out_dir}/e6_{name}_accuracy.csv', 'w').write('\n'.join(lines) + '\n')

    # 2) decomposition: total = D3 - RLN10; wider pool = RLN50top10 - RLN10; rerank = fuse50 - RLN50top10; search = D3 - fuse50
    dec = ['alpha,metric,total (D3-RLN10),rerank10 (fuse10-RLN10),wider pool (RLN50-RLN10),rerank50 (fuse50-RLN50),search (D3-fuse50),search vs fuse10 (D3-fuse10),equal width: D3-50 top10 - fuse50,equal width: D3-50 top10 - RLN-50 top10']
    for a in alphas:
        for m, key in (('HR@10', (0, 10)), ('NDCG@10', (1, 10)), ('HR@5', (0, 5))):
            def arr(run):
                return scores[run][0][key[0]][key[1]] if run in scores else None
            d3, f10, f50, r10, r50 = arr(f'D3 a={a}'), arr(f'fuse10 a={a}'), arr(f'fuse50 a={a}'), arr('RLN-10'), arr('RLN-50 top10')
            d350 = arr(f'D3-50 a={a}')
            cells = [fmt(d3 - r10, idx) if d3 is not None else 'n/a',
                     fmt(f10 - r10, idx) if f10 is not None else 'n/a',
                     fmt(r50 - r10, idx) if r50 is not None else 'n/a',
                     fmt(f50 - r50, idx) if f50 is not None and r50 is not None else 'n/a',
                     fmt(d3 - f50, idx) if d3 is not None and f50 is not None else 'n/a',
                     fmt(d3 - f10, idx) if d3 is not None and f10 is not None else 'n/a',
                     fmt(d350 - f50, idx) if d350 is not None and f50 is not None else 'n/a',
                     fmt(d350 - r50, idx) if d350 is not None and r50 is not None else 'n/a']
            dec.append(f'{a},{m},' + ','.join(cells))
    open(f'{out_dir}/e6_{name}_decomposition.csv', 'w').write('\n'.join(dec) + '\n')

    # 3) diversity of every run
    D = Diversity(category, data_dir=data_dir)
    div = {}
    for k, lists in runs.items():
        _, s = D.run_metrics([l[:10] for l in lists], rows)
        div[k] = s
    divdf = pd.DataFrame(div).T
    divdf.insert(0, 'HR@10', [scores[k][0][0][10].mean() for k in divdf.index])
    divdf.to_csv(f'{out_dir}/e6_{name}_diversity.csv', float_format='%.4f')

    # 4) hit decomposition D3 vs RLN-10, split by where the target is
    logits = np.load(f'sasrec_logits/{variant}/{category}_{split}.npy', mmap_mode='r')
    _, by_title = load_catalog(D.info)
    titles_all, P = sasrec_title_probs(logits, list(rows.index), by_title)
    t_index = {t: i for i, t in enumerate(titles_all)}
    t_idx = np.array([t_index.get(t, -1) for t in targets])
    p_target = np.where(t_idx >= 0, P[np.arange(n), np.maximum(t_idx, 0)], 0.0)
    sas_rank = (P > p_target[:, None]).sum(axis=1)          # 0-based rank of the target title by SASRec alone
    sas_top10 = np.argsort(-P, axis=1)[:, :10]
    sas_lists = [[titles_all[j] for j in r] for r in sas_top10]
    pool50 = [set(l) for l in lists_from_json(base + 'rln_b50.json')] if os.path.exists(base + 'rln_b50.json') else None
    hd = ['run,kept,lost,gained,gained & target in SASRec top-10,gained & target in the LLM 50-pool,gained & outside the 50-pool']
    for k in [r for r in runs if r.startswith('D3') or r.startswith('fuse')]:
        h = scores[k][0][0][10]
        kept, lost, gained = int(((h == 1) & (ref_hit[10] == 1)).sum()), int(((h == 0) & (ref_hit[10] == 1)).sum()), (h == 1) & (ref_hit[10] == 0)
        in_sas = gained & (sas_rank < 10)
        in_pool = gained & np.array([targets[r] in pool50[r] for r in range(n)]) if pool50 else gained & False
        hd.append(f'{k},{kept},{lost},{int(gained.sum())},{int(in_sas.sum())},{int(in_pool.sum())},{int((gained & ~in_pool).sum())}')
    open(f'{out_dir}/e6_{name}_hits.csv', 'w').write('\n'.join(hd) + '\n')

    # 5) oracle: union of the RLN-10 list and SASRec's own top-10
    sas_hit = np.array([targets[r] in sas_lists[r] for r in range(n)], dtype=float)
    llm_hit = ref_hit[10]
    union = np.maximum(sas_hit, llm_hit)
    orc = [f'rows,{n}', f'HR@10 RLN-10,{llm_hit.mean():.4f}', f'HR@10 SASRec alone (by title),{sas_hit.mean():.4f}',
           f'HR@10 oracle union,{union.mean():.4f}',
           f'both hit,{int(((llm_hit == 1) & (sas_hit == 1)).sum())}', f'LLM only,{int(((llm_hit == 1) & (sas_hit == 0)).sum())}',
           f'SASRec only,{int(((llm_hit == 0) & (sas_hit == 1)).sum())}', f'neither,{int(((llm_hit == 0) & (sas_hit == 0)).sum())}',
           f'mean overlap of the two top-10 lists (titles),{np.mean([len(set(runs["RLN-10"][r]) & set(sas_lists[r])) for r in range(n)]):.3f}']
    gap = union.mean() - llm_hit.mean()
    for k in [r for r in runs if r.startswith('D3') or r.startswith('fuse')]:
        orc.append(f'share of the oracle gap closed by {k},{(scores[k][0][0][10].mean() - llm_hit.mean()) / gap:.3f}')
    open(f'{out_dir}/e6_{name}_oracle.csv', 'w').write('\n'.join(orc) + '\n')

    # 6) slices of the D3 - RLN-10 delta
    hist_ids = [ast.literal_eval(s) for s in rows['history_item_id']]
    hist_titles = [set(norm_title(t) for t in ast.literal_eval(s)) for s in rows['history_item_title']]
    per_list_rln, _ = D.run_metrics(runs['RLN-10'], rows)
    llm_conf = np.array([as_list(r['predict_score'])[0] for r in json.load(open(base + 'rln.json'))])
    tgt_item = np.array([D.title_item(t) if D.title_item(t) is not None else 0 for t in targets])
    tercile = lambda x: np.digitize(x, np.quantile(x, [1 / 3, 2 / 3]))
    slices = {'history length': tercile(np.array([len(h) for h in hist_ids])), 'target popularity (train)': tercile(D.pop[tgt_item]),
              'LLM confidence (top-1 score)': tercile(llm_conf), 'target in history': np.array([targets[r] in hist_titles[r] for r in range(n)]).astype(int),
              'SASRec rank of target (<10 / beyond)': (sas_rank >= 10).astype(int), 'RLN list homogeneity (BLEU)': tercile(per_list_rln['bleu'].values)}
    sl = ['slice,bin,rows,run,dHR@10 [95% CI],dNDCG@10 [95% CI]']
    for var, lab in slices.items():
        for b in np.unique(lab):
            m = lab == b
            for k in [r for r in runs if r.startswith('D3') or r.startswith('fuse50')]:
                dh = (scores[k][0][0][10] - ref_hit[10])[m]
                dn = (scores[k][0][1][10] - ref_ndcg[10])[m]
                ii = rng.integers(0, m.sum(), size=(B, m.sum()), dtype=np.int32)
                sl.append(f'{var},{b},{int(m.sum())},{k},{fmt(dh, ii)},{fmt(dn, ii)}')
    open(f'{out_dir}/e6_{name}_slices.csv', 'w').write('\n'.join(sl) + '\n')
    print(open(f'{out_dir}/e6_{name}_accuracy.csv').read())
    print(open(f'{out_dir}/e6_{name}_decomposition.csv').read())
    print(divdf[['HR@10', 'bleu', 'prefix_entropy', 'first_tokens', 'distinct', 'cat_entropy', 'coverage', 'gini', 'mean_log_pop']].round(3).to_string())
    print(open(f'{out_dir}/e6_{name}_hits.csv').read())
    print(open(f'{out_dir}/e6_{name}_oracle.csv').read())


if __name__ == '__main__':
    fire.Fire(main)
