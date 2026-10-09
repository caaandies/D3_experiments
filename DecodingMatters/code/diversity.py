"""Diversity / homogeneity measures of top-10 lists (our operationalisation: the paper gives no formulas, see EXPERIMENTS.md E6).

List level (per row, then averaged):
  bleu            mean pairwise smoothed BLEU-4 between the first 5 tokens of the 10 titles (higher = more similar = more homogeneous)
  prefix_entropy  entropy (nats) of the distribution of the 5-token prefixes inside the list (max ln 10 = 2.30; lower = more homogeneous)
  first_tokens    number of distinct first tokens in the list
  distinct        number of distinct titles in the list (diverse beam search can return duplicates)
  cat_entropy     entropy of the item categories in the list (category = second level of the Amazon `category` field of the item)
  hist_repeat     share of the recommended titles that the user already has in the history
  hist_cat        share of the recommended items whose category occurs in the user's history
Catalogue level (over all rows): coverage@10 (distinct recommended items / catalogue size), gini of the exposure, mean log-popularity
(log(1 + number of train targets)) of the recommended items.
A title shared by several items is represented by its first item id (3.5% of the Games items share a title).
"""
import ast
import glob
import json
import math
from collections import Counter

import numpy as np
import pandas as pd

from d3_utils import as_list, load_catalog, norm_title


def bleu4(a, b):
    """Smoothed sentence BLEU-4 of token list a against reference b (add-one smoothing for n > 1, no brevity penalty: equal lengths)."""
    logp = 0.0
    for n in range(1, 5):
        ga = Counter(tuple(a[i:i + n]) for i in range(len(a) - n + 1))
        gb = Counter(tuple(b[i:i + n]) for i in range(len(b) - n + 1))
        tot = sum(ga.values())
        match = sum(min(c, gb[g]) for g, c in ga.items())
        if n == 1:
            p = match / tot if tot else 0.0
            if p == 0:
                return 0.0
        else:
            p = (match + 1.0) / (tot + 1.0)
        logp += math.log(p) / 4
    return math.exp(logp)


def entropy(counts):
    c = np.asarray(list(counts), dtype=float)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


class Diversity:
    def __init__(self, category, data_dir='data', model_dir=None, n_tok=5):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir or f'output_dir/{category}')
        self.n_tok = n_tok
        self.info = glob.glob(f'{data_dir}/Amazon/info/{category}_5_*.txt')[0]
        _, self.by_title = load_catalog(self.info)
        self.n_items = sum(len(v) for v in self.by_title.values())
        self._tok_cache = {}
        train = pd.read_csv(glob.glob(f'{data_dir}/Amazon/train/{category}_5_*11.csv')[0], usecols=['item_id', 'item_asin'])
        self.pop = np.log1p(np.bincount(train['item_id'].values, minlength=self.n_items))
        self.counts = np.bincount(train['item_id'].values, minlength=self.n_items)
        self.id2asin = dict(zip(train['item_id'], train['item_asin']))
        self._categories = None
        self.category, self.data_dir = category, data_dir

    # ---- categories (lazy: reads the raw meta file once) ----
    def categories(self):
        if self._categories is None:
            need = set(self.id2asin.values())
            cats = {}
            for line in open(f'{self.data_dir}/meta_{self.category}.json'):
                if '"asin"' not in line:
                    continue
                d = json.loads(line)
                if d['asin'] in need:
                    c = d.get('category') or [d.get('main_cat', 'unknown')]
                    cats[d['asin']] = c[1] if len(c) > 1 else c[0]
            self._categories = cats
        return self._categories

    def item_cat(self, item_id):
        return self.categories().get(self.id2asin.get(item_id), 'unknown')

    def title_tokens(self, title):
        if title not in self._tok_cache:
            self._tok_cache[title] = tuple(self.tok(title, add_special_tokens=False).input_ids[:self.n_tok])
        return self._tok_cache[title]

    def title_item(self, title):
        return self.by_title[title][0] if title in self.by_title else None

    def list_metrics(self, titles, history_titles=None, history_cats=None):
        toks = [self.title_tokens(t) for t in titles]
        pairs = [bleu4(a, b) for i, a in enumerate(toks) for j, b in enumerate(toks) if i != j]
        items = [self.title_item(t) for t in titles]
        cats = [self.item_cat(i) for i in items if i is not None]
        out = {'bleu': float(np.mean(pairs)) if pairs else 0.0,
               'prefix_entropy': entropy(Counter(toks).values()),
               'first_tokens': len({t[0] for t in toks if t}),
               'distinct': len(set(titles)),
               'cat_entropy': entropy(Counter(cats).values()) if cats else 0.0}
        if history_titles is not None:
            hs = set(history_titles)
            out['hist_repeat'] = float(np.mean([t in hs for t in titles]))
            out['hist_cat'] = float(np.mean([c in history_cats for c in cats])) if cats else 0.0
        return out

    def run_metrics(self, lists, rows=None):
        """lists: per-row lists of normalised titles; rows: the sampled csv rows (history titles / asins) or None."""
        per = []
        for k, titles in enumerate(lists):
            hist_t = hist_c = None
            if rows is not None:
                hist_t = [norm_title(t) for t in as_list(ast.literal_eval(rows['history_item_title'].iloc[k]))]
                hist_c = {self.item_cat(i) for i in ast.literal_eval(rows['history_item_id'].iloc[k])}
            per.append(self.list_metrics(titles, hist_t, hist_c))
        df = pd.DataFrame(per)
        items = [self.title_item(t) for ts in lists for t in ts]
        items = [i for i in items if i is not None]
        expo = np.bincount(items, minlength=self.n_items)
        summary = df.mean().to_dict()
        summary.update(coverage=float((expo > 0).sum() / self.n_items), gini=gini(expo),
                       mean_log_pop=float(np.mean(self.pop[items])))
        return df, summary
