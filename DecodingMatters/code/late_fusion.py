"""Late fusion of an LLM-only candidate pool with SASRec: the mixed score of decoding fusion applied to finished titles only.

For every row the pool is the list of titles returned by an LLM-only (RLN) beam search with K beams. Every title gets
    S_alpha = alpha * (LLM sequence log-prob, saved as predict_score) + (1 - alpha) * log p_SASRec(title)
(the SASRec probability is summed over items that share a title, like the trie does) and the pool is re-sorted by S_alpha;
the top 10 are kept. alpha=1 gives the LLM-only order. For K=10 only the order inside the same 10 titles changes, so HR@10 cannot
change (only HR@5 / NDCG); K=50 lets SASRec pull titles from beyond the LLM's own top 10 into the list.

Usage (from DecodingMatters/):
  python code/late_fusion.py --rln output_dir/Video_Games/final_result_valid_n5000_rln_b50.json --logits sasrec_logits/ce/Video_Games_valid.npy \
      --csv "data/Amazon/valid/Video_Games_5_*11.csv" --info "data/Amazon/info/Video_Games_5_*.txt" --max_rows 5000 --out reports/late_fusion_games_ce_pool50
Writes <out>.csv (metrics per alpha) and <out>.npz (alphas, order[n_alpha, n_rows, 10] = indices into the pool, pool titles).
"""
import glob
import json
import os

import fire
import numpy as np

from d3_utils import (as_list, hr_ndcg_from_ranks, load_catalog, log_p_title, log_softmax_row, norm_title, sampled_rows,
                      target_rank)

DEFAULT_ALPHAS = [round(a, 2) for a in np.arange(0, 1.0001, 0.05)]


def load_pool(rln, rows, logits, by_title):
    """Arrays llm[n, K], tf[n, K] and the normalised titles of the pool (list of lists) for the sampled rows."""
    data = json.load(open(rln))
    assert len(data) == len(rows), f'{len(data)} records vs {len(rows)} sampled rows'
    L = np.load(logits, mmap_mode='r')
    K = len(as_list(data[0]['predict']))
    llm = np.zeros((len(data), K))
    tf = np.zeros((len(data), K))
    titles = []
    for k, (rec, row_id, tgt) in enumerate(zip(data, rows.index, rows['item_title'])):
        target = rec['output'][0] if isinstance(rec['output'], list) else rec['output']
        assert norm_title(target) == norm_title(tgt), f'row {k}: output does not match the csv row {row_id}'
        lp = log_softmax_row(L[row_id])
        preds = [norm_title(p) for p in as_list(rec['predict'])]
        llm[k] = as_list(rec['predict_score'])
        tf[k] = [log_p_title(lp, by_title[t]) if t in by_title else -1e9 for t in preds]
        titles.append(preds)
    return llm, tf, titles


def fuse_order(llm, tf, alpha, keep=10):
    """Indices of the top-`keep` pool entries by the mixed score (stable: ties keep the LLM-only order)."""
    s = alpha * llm + (1 - alpha) * tf
    return np.argsort(-s, axis=1, kind='stable')[:, :keep]


def evaluate_orders(order, titles, targets, ks=(5, 10)):
    ranks = [target_rank(norm_title(t), [titles[r][j] for j in order[r]]) for r, t in enumerate(targets)]
    return hr_ndcg_from_ranks(ranks, ks)


def main(rln, logits, csv, info, max_rows=None, out='reports/late_fusion', alphas=None):
    csv, info = glob.glob(csv)[0], glob.glob(info)[0]
    if alphas is None:
        alphas = DEFAULT_ALPHAS
    else:  # fire gives a tuple for --alphas 1.0,0.9 and a float for a single value
        alphas = [float(a) for a in (alphas if isinstance(alphas, (list, tuple)) else [alphas])]
    rows = sampled_rows(csv, max_rows)
    _, by_title = load_catalog(info)
    llm, tf, titles = load_pool(rln, rows, logits, by_title)
    targets = rows['item_title'].tolist()
    K = llm.shape[1]
    base_hit, base_ndcg = evaluate_orders(fuse_order(llm, tf, 1.0), titles, targets)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    orders, lines = [], ['alpha,pool,HR@5,HR@10,NDCG@5,NDCG@10,dHR@10,dHR@10_se,dNDCG@10,dNDCG@10_se']
    n = len(targets)
    for a in alphas:
        order = fuse_order(llm, tf, a)
        orders.append(order.astype(np.uint8))
        hit, ndcg = evaluate_orders(order, titles, targets)
        d_hr, d_nd = hit[10] - base_hit[10], ndcg[10] - base_ndcg[10]
        lines.append(f'{a},{K},{hit[5].mean():.5f},{hit[10].mean():.5f},{ndcg[5].mean():.5f},{ndcg[10].mean():.5f},'
                     f'{d_hr.mean():+.5f},{d_hr.std(ddof=1) / np.sqrt(n):.5f},{d_nd.mean():+.5f},{d_nd.std(ddof=1) / np.sqrt(n):.5f}')
    open(out + '.csv', 'w').write('\n'.join(lines) + '\n')
    np.savez_compressed(out + '.npz', alphas=np.array(alphas), order=np.stack(orders), row_ids=rows.index.values,
                        titles=np.array([json.dumps(t) for t in titles]))
    print('\n'.join(lines))


if __name__ == '__main__':
    fire.Fire(main)
