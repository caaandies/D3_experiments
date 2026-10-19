"""Checks of our D3 implementation (decoding fusion) on one run.

V2  the score of a finished title in a decoding-fusion run equals alpha * (LLM-only score of that title) + (1 - alpha) * log p_SASRec(title);
    at alpha=0 the LLM term vanishes, so predict_score == log p_SASRec(title) exactly (no RLN run needed).
V4  at alpha=0 the lists are SASRec's own ranking: compare HR@10 with SASRec ranked directly from the logits on the same rows.
V6  row alignment: the target of every output record equals item_title of the sampled csv row.

Usage (from DecodingMatters/):
  python code/check_identity.py --result output_dir/Video_Games/final_result_valid_n500_d3_ce_a0.0_t1.0.json --alpha 0.0 \
      --logits sasrec_logits/ce/Video_Games_valid.npy --csv data/Amazon/valid/Video_Games_5_*.csv --max_rows 500 \
      --info data/Amazon/info/Video_Games_5_*.txt [--rln <RLN-only json on the same rows>]
"""
import glob
import json

import fire
import numpy as np

from d3_utils import as_list, load_catalog, log_p_title, log_softmax_row, norm_title, sampled_rows


def main(result, alpha, logits, csv, info, max_rows=None, rln=None, tol=1e-3):
    csv = glob.glob(csv)[0]
    info = glob.glob(info)[0]
    alpha = float(alpha)
    rows = sampled_rows(csv, max_rows)
    data = json.load(open(result))
    assert len(data) == len(rows), f'{len(data)} records vs {len(rows)} sampled rows'
    titles, by_title = load_catalog(info)
    L = np.load(logits, mmap_mode='r')

    # V6 alignment
    bad = sum(norm_title(r['output'][0] if isinstance(r['output'], list) else r['output']) != norm_title(t)
              for r, t in zip(data, rows['item_title']))
    print(f'V6 alignment: {len(data)} records, targets differing from the csv rows: {bad}')

    rln_data = json.load(open(rln)) if rln else None
    diffs, unknown, n_cmp, hits_d3, hits_sas = [], 0, 0, 0, 0
    for k, (rec, row_id) in enumerate(zip(data, rows.index)):
        lp = log_softmax_row(L[row_id])
        preds = [norm_title(p) for p in as_list(rec['predict'])]
        scores = as_list(rec['predict_score'])
        rln_score = None
        if rln_data is not None:
            rln_score = {norm_title(p): s for p, s in zip(as_list(rln_data[k]['predict']), as_list(rln_data[k]['predict_score']))}
        for t, s in zip(preds, scores):
            if t not in by_title:
                unknown += 1
                continue
            tf = log_p_title(lp, by_title[t])
            if alpha == 0.0:
                expected = tf
            elif rln_score is not None and t in rln_score:
                expected = alpha * rln_score[t] + (1 - alpha) * tf
            else:
                continue
            diffs.append(abs(s - expected))
            n_cmp += 1
        target = norm_title(rows['item_title'].iloc[k])
        hits_d3 += target in preds[:10]
        # SASRec alone, ranked over the whole catalogue and aggregated by title (hits are matched by title)
        agg = {}
        for t, ids in by_title.items():
            agg[t] = log_p_title(lp, ids)
        top = sorted(agg, key=agg.get, reverse=True)[:10]
        hits_sas += target in top
    diffs = np.array(diffs)
    print(f'V2 compared {n_cmp} (row, beam) scores; titles not in the catalogue: {unknown}')
    if n_cmp:
        print(f'   |score - expected|: median {np.median(diffs):.2e}, 95% {np.quantile(diffs, 0.95):.2e}, max {diffs.max():.2e}, '
              f'share within {tol}: {np.mean(diffs < tol):.4f}')
    n = len(data)
    print(f'V4 HR@10 of this run: {hits_d3 / n:.4f}; SASRec alone (by title) on the same rows: {hits_sas / n:.4f} ({n} rows)')


if __name__ == '__main__':
    fire.Fire(main)
