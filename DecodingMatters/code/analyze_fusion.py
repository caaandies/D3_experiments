"""Decoding fusion vs late fusion on one fixed row sample of one dataset, with the diversity of every arm. No alpha is selected:
every arm of the grid is reported.

Arms (label in the csv: run tag in output_dir/<category>/final_result_<split>_n<rows>_<tag>.json):
  RLN-10         LLM alone, no length normalisation, 10 beams (tag rln)
  RLN-50 top-10  the first 10 of the LLM's 50 beams in its own order (tag rln_b50)
  DF-10 a=<x>    decoding fusion, 10 beams (tag d3_<variant>_a<x>_t1.0)
  DF-50 a=<x>    decoding fusion, 50 beams, its first 10 by the mixed score (tag d3_<variant>_a<x>_b50_t1.0)
  LF-10 / LF-50 a=<x>  late fusion of the LLM's 10 / 50 beams (reports/late_fusion_<name>_pool{10,50}.npz, code/late_fusion.py)
Writes reports/fusion_<name>_<what>.csv (';' separates the ends of a 95% paired-bootstrap interval):
  accuracy   HR/NDCG@5,10 of every arm and its difference to RLN-10
  effects    per alpha, the differences between arms that differ in one component, HR@10 and NDCG@10
  diversity  the measures of code/diversity.py for every arm
  hits       every DF and LF arm against RLN-10: rows kept, lost and gained, where the gained targets are (SASRec's own top-10, the
             LLM's 50 beams), and the share of the arm's top-10 titles that are among the LLM's 50 beams
  overlap    RLN-10 against SASRec's own top-10 over all titles: rows hit by both, by one, by neither; HR@10 of the union
  slices     DF-10 - RLN-10 by tercile of the within-list BLEU of the RLN-10 list
Usage (from DecodingMatters/): python code/analyze_fusion.py --split valid --variant ce --name games_ce
"""
import os

import fire
import numpy as np
import pandas as pd

from d3_utils import (bootstrap_idx, fmt, lists_from_json, lists_from_npz, load_catalog, load_npz, norm_title, per_row,
                      run_path, sampled_rows, sasrec_title_probs, split_csv)
from diversity import Diversity


def main(category='Video_Games', split='valid', max_rows=5000, variant='ce', name='games_ce', alphas=(0.9, 0.7, 0.5, 0.3),
         out_dir='reports', data_dir='data'):
    alphas = [float(a) for a in (alphas if isinstance(alphas, (list, tuple)) else [alphas])]
    rows = sampled_rows(split_csv(category, split, data_dir), max_rows)
    targets = [norm_title(t) for t in rows['item_title']]
    n = len(targets)
    idx = bootstrap_idx(n)
    path = lambda tag: run_path(category, split, max_rows, tag)
    os.makedirs(out_dir, exist_ok=True)

    runs = {'RLN-10': lists_from_json(path('rln'))}
    pool50 = lists_from_json(path('rln_b50'))
    runs['RLN-50 top-10'] = [l[:10] for l in pool50]
    for a in alphas:
        if os.path.exists(path(f'd3_{variant}_a{a}_t1.0')):
            runs[f'DF-10 a={a}'] = lists_from_json(path(f'd3_{variant}_a{a}_t1.0'))
        if os.path.exists(path(f'd3_{variant}_a{a}_b50_t1.0')):
            runs[f'DF-50 a={a}'] = [l[:10] for l in lists_from_json(path(f'd3_{variant}_a{a}_b50_t1.0'))]
    for K in (10, 50):
        z = load_npz(f'{out_dir}/late_fusion_{name}_pool{K}.npz')
        for a in alphas:
            runs[f'LF-{K} a={a}'] = lists_from_npz(z, a)
    fused = [k for k in runs if k.startswith('DF') or k.startswith('LF')]

    scores = {k: per_row(v, targets)[0] for k, v in runs.items()}
    H = lambda k: scores[k][0][10]
    ref_hit, ref_ndcg = scores['RLN-10'][0], scores['RLN-10'][1]

    # accuracy, with the paired difference to RLN-10
    lines = ['run,HR@5,HR@10,NDCG@5,NDCG@10,dHR@10 vs RLN-10 [95% CI],dNDCG@10 vs RLN-10 [95% CI]']
    for k, (hit, ndcg) in scores.items():
        lines.append(f'{k},{hit[5].mean():.4f},{hit[10].mean():.4f},{ndcg[5].mean():.4f},{ndcg[10].mean():.4f},'
                     f'{fmt(hit[10] - ref_hit[10], idx)},{fmt(ndcg[10] - ref_ndcg[10], idx)}')
    open(f'{out_dir}/fusion_{name}_accuracy.csv', 'w').write('\n'.join(lines) + '\n')

    # paired differences between arms that differ in one component
    pairs = (('LF-10', 'RLN-10'), ('RLN-50 top-10', 'RLN-10'), ('LF-50', 'RLN-50 top-10'), ('DF-10', 'LF-10'), ('DF-50', 'LF-50'),
             ('DF-50', 'DF-10'))
    eff = ['alpha,metric,' + ','.join(f'{x} - {y}' for x, y in pairs)]
    for a in alphas:
        arm = lambda x: x if x.startswith('RLN') else f'{x} a={a}'
        for metric, j in (('HR@10', 0), ('NDCG@10', 1)):
            cells = [fmt(scores[arm(x)][j][10] - scores[arm(y)][j][10], idx) if arm(x) in scores and arm(y) in scores else ''
                     for x, y in pairs]
            eff.append(f'{a},{metric},' + ','.join(cells))
    open(f'{out_dir}/fusion_{name}_effects.csv', 'w').write('\n'.join(eff) + '\n')

    # diversity of every arm
    D = Diversity(category, data_dir=data_dir)
    div = {k: D.run_metrics(lists, rows)[1] for k, lists in runs.items()}
    divdf = pd.DataFrame(div).T
    divdf.insert(0, 'HR@10', [H(k).mean() for k in divdf.index])
    divdf.to_csv(f'{out_dir}/fusion_{name}_diversity.csv', float_format='%.4f')

    # SASRec's own ranking over all titles (items that share a title merged)
    logits = np.load(f'sasrec_logits/{variant}/{category}_{split}.npy', mmap_mode='r')
    _, by_title = load_catalog(D.info)
    titles_all, P = sasrec_title_probs(logits, list(rows.index), by_title)
    t_index = {t: i for i, t in enumerate(titles_all)}
    t_idx = np.array([t_index.get(t, -1) for t in targets])
    p_target = np.where(t_idx >= 0, P[np.arange(n), np.maximum(t_idx, 0)], 0.0)
    sas_rank = (P > p_target[:, None]).sum(axis=1)          # 0-based rank of the target title by SASRec alone
    sas_lists = [[titles_all[j] for j in r] for r in np.argsort(-P, axis=1)[:, :10]]

    # hits of every DF and LF arm against RLN-10
    pool = [set(l) for l in pool50]
    in_pool = np.array([targets[r] in pool[r] for r in range(n)])
    hd = ["run,kept,lost,gained,gained & target in SASRec's top-10,gained & target in the LLM's 50 beams,"
          "gained & outside the LLM's 50 beams,share of the top-10 titles in the LLM's 50 beams"]
    for k in fused:
        h, h0 = H(k), ref_hit[10]
        gained = (h == 1) & (h0 == 0)
        share = np.mean([t in pool[r] for r, l in enumerate(runs[k]) for t in l])
        hd.append(f'{k},{int(((h == 1) & (h0 == 1)).sum())},{int(((h == 0) & (h0 == 1)).sum())},{int(gained.sum())},'
                  f'{int((gained & (sas_rank < 10)).sum())},{int((gained & in_pool).sum())},{int((gained & ~in_pool).sum())},{share:.4f}')
    open(f'{out_dir}/fusion_{name}_hits.csv', 'w').write('\n'.join(hd) + '\n')

    # overlap of the LLM's (RLN-10) and SASRec's top-10 lists
    sas_hit = np.array([targets[r] in sas_lists[r] for r in range(n)], dtype=float)
    llm_hit = ref_hit[10]
    ov = [f'rows,{n}', f'HR@10 of the LLM (RLN-10),{llm_hit.mean():.4f}', f'HR@10 of SASRec alone (by title),{sas_hit.mean():.4f}',
          f'HR@10 of the union of the two lists (20 titles),{np.maximum(sas_hit, llm_hit).mean():.4f}',
          f'hit by both,{int(((llm_hit == 1) & (sas_hit == 1)).sum())}', f'hit by the LLM only,{int(((llm_hit == 1) & (sas_hit == 0)).sum())}',
          f'hit by SASRec only,{int(((llm_hit == 0) & (sas_hit == 1)).sum())}', f'hit by neither,{int(((llm_hit == 0) & (sas_hit == 0)).sum())}',
          f'mean number of shared titles,{np.mean([len(set(runs["RLN-10"][r]) & set(sas_lists[r])) for r in range(n)]):.3f}']
    open(f'{out_dir}/fusion_{name}_overlap.csv', 'w').write('\n'.join(ov) + '\n')

    # DF-10 - RLN-10 by tercile of the within-list BLEU of the RLN-10 list (bin 0 = lowest BLEU = most diverse)
    bleu = D.run_metrics(runs['RLN-10'], rows)[0]['bleu'].values
    tercile = np.digitize(bleu, np.quantile(bleu, [1 / 3, 2 / 3]))
    sl = ['BLEU tercile of the RLN-10 list,rows,run,dHR@10 vs RLN-10 [95% CI],dNDCG@10 vs RLN-10 [95% CI]']
    for b, label in enumerate(('most diverse', 'middle', 'most homogeneous')):
        m = tercile == b
        ii = bootstrap_idx(int(m.sum()))
        for k in [r for r in runs if r.startswith('DF-10')]:
            sl.append(f'{label},{int(m.sum())},{k},{fmt((H(k) - ref_hit[10])[m], ii)},{fmt((scores[k][1][10] - ref_ndcg[10])[m], ii)}')
    open(f'{out_dir}/fusion_{name}_slices.csv', 'w').write('\n'.join(sl) + '\n')

    for what in ('accuracy', 'effects', 'hits', 'overlap', 'slices'):
        print(open(f'{out_dir}/fusion_{name}_{what}.csv').read())
    pd.set_option('display.width', 250)
    print(divdf.round(3).to_string())


if __name__ == '__main__':
    fire.Fire(main)
