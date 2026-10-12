"""Post-hoc control for E6: rerank the 50-beam LLM-only pool with a second signal that is NOT personalised, using the same mixed score
    S = alpha * (LLM sequence log-prob) + (1 - alpha) * log q(title)
with q = (a) the real SASRec distribution of this row, (b) the SASRec distribution of ANOTHER row of the sample (rows shuffled, no row keeps its own),
(c) global popularity (train counts + 1, summed over items sharing a title). No new LLM run: only the saved 50-beam json is reused.
Usage (from DecodingMatters/): python code/control_rerank.py --rln output_dir/Video_Games/final_result_valid_n5000_rln_b50.json --rln10 output_dir/Video_Games/final_result_valid_n5000_rln.json \
   --logits sasrec_logits/ce/Video_Games_valid.npy --category Video_Games --max_rows 5000
"""
import glob
import json

import fire
import numpy as np
import pandas as pd

from d3_utils import (as_list, hr_ndcg_from_ranks, load_catalog, log_p_title, log_softmax_row, norm_title, sampled_rows, target_rank)


def boot(d, idx):
    m = d[idx].mean(axis=1)
    return f'{d.mean():+.4f} [{np.percentile(m, 2.5):+.4f}; {np.percentile(m, 97.5):+.4f}]'


def boot_ci(d, idx):
    m = d[idx].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main(rln, rln10, logits, category='Video_Games', split='valid', max_rows=5000, alphas=(0.9, 0.7, 0.5, 0.3), data_dir='data', seed=0, out_csv=None):
    alphas = [float(a) for a in (alphas if isinstance(alphas, (list, tuple)) else [alphas])]
    rows = sampled_rows(glob.glob(f'{data_dir}/Amazon/{split}/{category}_5_*11.csv')[0], max_rows)
    _, by_title = load_catalog(glob.glob(f'{data_dir}/Amazon/info/{category}_5_*.txt')[0])
    n = len(rows)
    targets = [norm_title(t) for t in rows['item_title']]
    L = np.load(logits, mmap_mode='r')
    train = pd.read_csv(glob.glob(f'{data_dir}/Amazon/train/{category}_5_*11.csv')[0], usecols=['item_id'])
    cnt = np.bincount(train['item_id'].values, minlength=sum(len(v) for v in by_title.values())) + 1.0
    logpop = {t: np.log(cnt[ids].sum() / cnt.sum()) for t, ids in by_title.items()}

    data = json.load(open(rln))
    K = len(as_list(data[0]['predict']))
    titles = [[norm_title(p) for p in as_list(r['predict'])] for r in data]
    llm = np.array([as_list(r['predict_score']) for r in data])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    for i in np.where(perm == np.arange(n))[0]:       # no row may keep its own distribution
        j = (i + 1) % n
        perm[i], perm[j] = perm[j], perm[i]
    assert (perm != np.arange(n)).all()
    ids = rows.index.values
    unknown = 0
    q = {'SASRec (this user)': np.zeros((n, K)), 'SASRec of another user': np.zeros((n, K)), 'popularity': np.zeros((n, K))}
    for k in range(n):
        lp_own, lp_other = log_softmax_row(L[ids[k]]), log_softmax_row(L[ids[perm[k]]])
        for j, t in enumerate(titles[k]):
            if t not in by_title:      # unfinished hypothesis (hit the 64-token limit): not a catalogue title, never ranked first
                for v in q.values():
                    v[k, j] = -1e9
                unknown += 1
                continue
            q['SASRec (this user)'][k, j] = log_p_title(lp_own, by_title[t])
            q['SASRec of another user'][k, j] = log_p_title(lp_other, by_title[t])
            q['popularity'][k, j] = logpop[t]

    print(f'pool entries that are not catalogue titles (unfinished, 64-token limit): {unknown} of {n * K}')

    def metrics(order_fn):
        ranks = [target_rank(targets[k], [titles[k][j] for j in order_fn(k)]) for k in range(n)]
        return hr_ndcg_from_ranks(ranks, (10,))
    idx = rng.integers(0, n, size=(2000, n), dtype=np.int32)
    ref_hit, ref_ndcg = metrics(lambda k: np.arange(10))            # LLM order of the 50 pool, top 10
    d10 = json.load(open(rln10))
    r10 = [target_rank(targets[k], [norm_title(p) for p in as_list(d10[k]['predict'])]) for k in range(n)]
    h10, n10 = hr_ndcg_from_ranks(r10, (10,))
    # popularity recommender alone: the 10 most popular titles for everybody
    top_pop = sorted(logpop, key=logpop.get, reverse=True)[:10]
    pop_hit = np.mean([targets[k] in top_pop for k in range(n)])
    print(f'rows {n}; RLN-10 HR@10 {h10[10].mean():.4f}; 50-pool in LLM order (top 10) {ref_hit[10].mean():.4f}; the 10 globally most popular titles alone: HR@10 {pop_hit:.4f}')
    print(f'{"second signal":26s} {"alpha":>5s} {"HR@10":>7s} {"NDCG@10":>8s}  {"dHR@10 vs LLM order of the pool":34s} {"dHR@10 vs RLN-10":34s}')
    table = ['signal,alpha,HR@10,NDCG@10,dHR@10_vs_pool,dHR@10_lo,dHR@10_hi,dHR@10_vs_RLN10,dHR@10_vs_RLN10_lo,dHR@10_vs_RLN10_hi']
    for name, qq in q.items():
        for a in alphas:
            s = a * llm + (1 - a) * qq
            order = np.argsort(-s, axis=1, kind='stable')[:, :10]
            hit, ndcg = metrics(lambda k: order[k])
            print(f'{name:26s} {a:5.1f} {hit[10].mean():7.4f} {ndcg[10].mean():8.4f}  {boot(hit[10] - ref_hit[10], idx):34s} {boot(hit[10] - h10[10], idx):34s}')
            c1, c2 = boot_ci(hit[10] - ref_hit[10], idx), boot_ci(hit[10] - h10[10], idx)
            table.append(f'{name},{a},{hit[10].mean():.4f},{ndcg[10].mean():.4f},' + ','.join(f'{v:.4f}' for v in (*c1, *c2)))
    if out_csv:
        open(out_csv, 'w').write('\n'.join(table) + '\n')


if __name__ == '__main__':
    fire.Fire(main)
