"""Shared helpers for the analysis scripts: catalogue titles, the row sample used by split.py, the run files, per-row HR/NDCG, the
paired bootstrap, the SASRec probability of a title and the title normalisation of calc.py."""
import glob
import json
import re

import numpy as np
import pandas as pd

B = 2000   # bootstrap resamples of the rows


def split_csv(category, split, data_dir='data'):
    return glob.glob(f'{data_dir}/Amazon/{split}/{category}_5_*11.csv')[0]


def run_path(category, split, max_rows, tag):
    """The merged result json of one run (eval_common.sh: final_result_<split>_n<rows>_<tag>.json)."""
    return f'output_dir/{category}/final_result_{split}_n{max_rows}_{tag}.json'


def norm_title(t):
    """The same stripping as calc.py applies to predictions."""
    return t.strip(" \n").strip("\"").strip(" ")


def load_catalog(info_file):
    """Return (titles, title -> list of item ids). Titles are normalised like calc.py does for the info file."""
    titles = [l.split('\t')[0].strip("\"").strip(" ").strip('\n').strip('\"') for l in open(info_file)]
    by_title = {}
    for i, t in enumerate(titles):
        by_title.setdefault(t, []).append(i)
    return titles, by_title


def sampled_rows(csv_path, max_rows=None, seed=0):
    """The rows split.py selects (original csv row position is the index = row id of the logits file)."""
    df = pd.read_csv(csv_path)
    if max_rows:
        df = df.sample(n=min(int(max_rows), len(df)), random_state=seed).sort_index()
    return df


def as_list(x):
    return json.loads(x) if isinstance(x, str) else x


def log_softmax_row(logits_row):
    x = np.asarray(logits_row, dtype=np.float64)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


def log_p_title(log_probs_row, ids):
    """log of the summed SASRec probability of all items that share a title (the trie sums them too)."""
    v = log_probs_row[ids]
    m = v.max()
    return m + np.log(np.exp(v - m).sum())


def target_rank(target, preds):
    """Rank (0-based) of the target in a list of normalised titles; calc.py/summarize.py keep the LAST match, 10**6 = miss."""
    rank = 10 ** 6
    for i, p in enumerate(preds):
        if p == target:
            rank = i
    return rank


def hr_ndcg_from_ranks(ranks, ks=(5, 10)):
    """Per-row hit and NDCG arrays for every K from 0-based ranks (same definition as summarize.row_scores / calc.py)."""
    ranks = np.asarray(ranks)
    hit = {k: (ranks < k).astype(float) for k in ks}
    ndcg = {k: np.where(ranks < k, 1.0 / np.log2(ranks + 2.0), 0.0) for k in ks}
    return hit, ndcg


def lists_from_json(path):
    """Per-row lists of normalised titles of a merged result json, in the run's own order."""
    return [[norm_title(p) for p in as_list(r['predict'])] for r in json.load(open(path))]


def load_npz(path):
    """Late-fusion orders of code/late_fusion.py."""
    z = np.load(path)   # NpzFile re-reads and decompresses an array on EVERY access: read each once
    return {'alphas': z['alphas'], 'order': z['order'], 'titles': [json.loads(t) for t in z['titles']]}


def lists_from_npz(z, alpha):
    """The late-fusion top-10 lists at one alpha of the grid."""
    a = int(np.argmin(np.abs(z['alphas'] - alpha)))
    assert abs(z['alphas'][a] - alpha) < 1e-9, f'alpha {alpha} not in the fusion grid'
    order, titles = z['order'][a], z['titles']
    return [[titles[r][j] for j in order[r]] for r in range(len(titles))]


def per_row(lists, targets):
    """((hit, ndcg) dicts keyed by K = 5, 10 with per-row arrays, 0-based target ranks)."""
    ranks = [target_rank(t, l) for t, l in zip(targets, lists)]
    return hr_ndcg_from_ranks(ranks, (5, 10)), np.array(ranks)


def bootstrap_idx(n, seed=0):
    """Row indices of B bootstrap resamples [B, n]; the same resamples serve every paired difference on these rows."""
    return np.random.default_rng(seed).integers(0, n, size=(B, n), dtype=np.int32)


def fmt(d, idx):
    """Mean of a per-row difference and its 95% percentile bootstrap interval: '+0.0034 [+0.0006; +0.0062]'
    (';' inside the interval keeps the csv columns intact)."""
    m = d[idx].mean(axis=1)
    return f'{d.mean():+.4f} [{np.percentile(m, 2.5):+.4f}; {np.percentile(m, 97.5):+.4f}]'


def parse_ci(s):
    """'+0.0034 [+0.0006; +0.0062]' -> (mean, lo, hi)"""
    return tuple(float(x) for x in re.findall(r'[+-]\d+\.\d+', s))


def title_groups(by_title):
    """Group items by title: returns (titles, perm, starts) such that P[:, perm] summed with reduceat(starts) gives per-title mass."""
    titles = list(by_title)
    perm = np.concatenate([np.asarray(by_title[t]) for t in titles])
    starts = np.cumsum([0] + [len(by_title[t]) for t in titles[:-1]])
    return titles, perm, starts


def sasrec_title_probs(logits, row_ids, by_title, chunk=500):
    """Softmax of the SASRec logits of the given rows, summed over items that share a title: array [n_rows, n_titles] (float32)."""
    titles, perm, starts = title_groups(by_title)
    out = np.zeros((len(row_ids), len(titles)), dtype=np.float32)
    for s in range(0, len(row_ids), chunk):
        x = np.asarray(logits[list(row_ids[s:s + chunk])], dtype=np.float64)
        x = np.exp(x - x.max(axis=1, keepdims=True))
        x /= x.sum(axis=1, keepdims=True)
        out[s:s + chunk] = np.add.reduceat(x[:, perm], starts, axis=1)
    return titles, out
