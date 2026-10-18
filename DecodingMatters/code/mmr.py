"""H4 (EXPERIMENTS.md): maximal marginal relevance (MMR) over the LLM's own candidate pool, on one fixed row sample. CPU only.

For every row the pool is the list of titles of an LLM-only RLN beam search with K beams (default 50, tag rln_b50).
  relevance  r_i = softmax of the LLM sequence log-probs (predict_score) inside the pool;
  similarity cosine of the SASRec item embeddings (CE-SASRec, the configuration selected on valid). The embeddings are centred on
             the catalogue mean first: the raw ones share a common direction (mean cosine of random item pairs 0.63 raw, 0.00
             centred). A title shared by several items gets the normalised mean of their unit vectors; a title outside the
             catalogue gets a zero vector (similarity 0).
The list is built greedily: first the most relevant title, then at each step the title that maximises r_i - lambda * max_j sim(i, j)
over the titles j already chosen. lambda = 0 gives the LLM's own first 10 of the pool (RLN-50 top-10): the control that differs
only in the diversity term. The selection order is the ranking.
Writes reports/h4_<name>_mmr_{accuracy,diversity,pool}.csv: HR/NDCG with paired-bootstrap CIs vs lambda = 0 (';' separates the CI
ends), our diversity measures plus sasrec_sim (mean pairwise cosine inside the list, the quantity MMR lowers), and the pool facts.
Usage (from DecodingMatters/): python code/mmr.py --split valid --name games_ce
"""
import glob
import json
import os

import fire
import numpy as np
import pandas as pd
import torch

from analyze_e6 import B, fmt, lists_from_json, per_row
from d3_utils import as_list, load_catalog, norm_title, sampled_rows
from diversity import Diversity

LAMBDAS = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def item_unit_vectors(run_dir, grid_json):
    """Centred, unit-norm SASRec item embeddings [n_items, H] of the configuration selected on valid (row j == item_id j)."""
    sel = json.load(open(grid_json))['selected']
    w = torch.load(f'{run_dir}/{sel}.pt', map_location='cpu', weights_only=True)['item_emb.weight'][1:].double().numpy()
    w = w - w.mean(axis=0)
    return w / np.linalg.norm(w, axis=1, keepdims=True), sel


def title_vector(title, by_title, E):
    if title not in by_title:
        return np.zeros(E.shape[1])
    v = E[by_title[title]].mean(axis=0)
    return v / (np.linalg.norm(v) + 1e-12)


def mmr(r, S, lam, k=10):
    """Greedy MMR: indices of k pool entries (ties keep the pool order, so lambda = 0 returns the first k)."""
    chosen = [int(np.argmax(r))]
    free = np.ones(len(r), dtype=bool)
    free[chosen[0]] = False
    maxsim = S[chosen[0]].copy()
    for _ in range(min(k, len(r)) - 1):
        val = np.where(free, r - lam * maxsim, -np.inf)
        j = int(np.argmax(val))
        chosen.append(j)
        free[j] = False
        maxsim = np.maximum(maxsim, S[j])
    return chosen


def main(category='Video_Games', split='valid', max_rows=5000, pool='rln_b50', name='games_ce', lambdas=LAMBDAS, k=10,
         sasrec_dir=None, out_dir='reports', data_dir='data'):
    lambdas = [float(x) for x in (lambdas if isinstance(lambdas, (list, tuple)) else [lambdas])]
    rows = sampled_rows(glob.glob(f'{data_dir}/Amazon/{split}/{category}_5_*11.csv')[0], max_rows)
    targets = [norm_title(t) for t in rows['item_title']]
    n = len(targets)
    idx = np.random.default_rng(0).integers(0, n, size=(B, n), dtype=np.int32)
    _, by_title = load_catalog(glob.glob(f'{data_dir}/Amazon/info/{category}_5_*.txt')[0])
    E, sel = item_unit_vectors(sasrec_dir or f'sasrec/runs/{category}_ce', f'sasrec/runs/{category}_ce_grid.json')

    path = f'output_dir/{category}/final_result_{split}_n{max_rows}_{pool}.json'
    data = json.load(open(path))
    assert len(data) == n, f'{len(data)} records vs {n} sampled rows'
    titles = lists_from_json(path)
    lists = {lam: [] for lam in lambdas}
    sims = {lam: [] for lam in lambdas}
    unknown = 0
    for rec, ts in zip(data, titles):
        s = np.asarray(as_list(rec['predict_score']), dtype=np.float64)
        r = np.exp(s - s.max())
        r /= r.sum()
        V = np.stack([title_vector(t, by_title, E) for t in ts])
        unknown += sum(t not in by_title for t in ts)
        S = V @ V.T
        for lam in lambdas:
            c = mmr(r, S, lam, k)
            lists[lam].append([ts[j] for j in c])
            sub = S[np.ix_(c, c)]
            sims[lam].append((sub.sum() - np.trace(sub)) / (len(c) * (len(c) - 1)))
    assert all(l == t[:k] for l, t in zip(lists[0.0], titles)), 'lambda = 0 must reproduce the first k titles of the pool'

    K = len(titles[0])
    in_pool = np.mean([t in set(ts) for t, ts in zip(targets, titles)])
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame([{'pool': pool, 'K': K, 'rows': n, 'target in pool (HR@K)': round(in_pool, 4), 'titles outside the catalogue': unknown,
                   'sasrec config': sel}]).to_csv(f'{out_dir}/h4_{name}_mmr_pool.csv', index=False)

    sc = {lam: per_row(lists[lam], targets)[0] for lam in lambdas}
    H0, N0 = sc[0.0][0][10], sc[0.0][1][10]
    acc = ['lambda,HR@5,HR@10,NDCG@5,NDCG@10,dHR@10 vs lambda=0 [95% CI],dNDCG@10 vs lambda=0 [95% CI]']
    for lam in lambdas:
        (h, nd) = sc[lam]
        acc.append(f'{lam},{h[5].mean():.4f},{h[10].mean():.4f},{nd[5].mean():.4f},{nd[10].mean():.4f},'
                   f'{fmt(h[10] - H0, idx)},{fmt(nd[10] - N0, idx)}')
    open(f'{out_dir}/h4_{name}_mmr_accuracy.csv', 'w').write('\n'.join(acc) + '\n')

    D = Diversity(category, data_dir=data_dir)
    div = {}
    for lam in lambdas:
        div[lam] = D.run_metrics(lists[lam], rows)[1]
        div[lam]['sasrec_sim'] = float(np.mean(sims[lam]))
    divdf = pd.DataFrame(div).T
    divdf.index.name = 'lambda'
    divdf.insert(0, 'HR@10', [sc[lam][0][10].mean() for lam in lambdas])
    divdf.to_csv(f'{out_dir}/h4_{name}_mmr_diversity.csv', float_format='%.4f')
    print(open(f'{out_dir}/h4_{name}_mmr_pool.csv').read())
    print('\n'.join(acc))
    pd.set_option('display.width', 250)
    print(divdf.round(3).to_string())


if __name__ == '__main__':
    fire.Fire(main)
