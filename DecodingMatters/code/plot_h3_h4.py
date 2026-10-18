"""Figure of H4 (EXPERIMENTS.md): accuracy against list diversity for MMR over the LLM's 50-beam pool (code/mmr.py) and for diverse
beam search (code/analyze_e7_e8.py), valid and test. Run from DecodingMatters/: python code/plot_h3_h4.py -> reports/figures/h4_games_mmr_vs_dbs.png
"""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

R, OUT = 'reports', 'reports/figures'
C = {'mmr': '#0072b2', 'dbs': '#8c3fa8', 'ref': '#000000'}   # Okabe-Ito blue, the purple of the DBS points in plot_e7_e8.py
MEASURES = (('bleu', 'within-list BLEU of the first 5 tokens\n(lower = more diverse; axis reversed)', True),
            ('cat_entropy', 'entropy of the item categories in the list\n(higher = more diverse)', False))


def parse_ci(s):
    return tuple(float(x) for x in re.findall(r'[+-]\d+\.\d+', s))


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), sharey='row')
    for row, (split, name) in enumerate((('valid', 'games_ce'), ('test', 'games_test_ce'))):
        mdiv = pd.read_csv(f'{R}/h4_{name}_mmr_diversity.csv', index_col=0)
        macc = pd.read_csv(f'{R}/h4_{name}_mmr_accuracy.csv', index_col=0)
        ddiv = pd.read_csv(f'{R}/e7_{name}_diversity.csv', index_col=0)
        dacc = pd.read_csv(f'{R}/e7_{name}_accuracy.csv').set_index('run')
        dbs = [k for k in ddiv.index if k.startswith('DBS') and 'control' not in k]
        h0, href = mdiv['HR@10'].iloc[0], ddiv.loc['RLN-10', 'HR@10']
        for col, (meas, xlab, invert) in enumerate(MEASURES):
            ax = axes[row, col]
            m = [parse_ci(s) for s in macc['dHR@10 vs lambda=0 [95% CI]']]
            ax.errorbar(mdiv[meas], mdiv['HR@10'], yerr=[[x[0] - x[1] for x in m], [x[2] - x[0] for x in m]], color=C['mmr'],
                        marker='o', ms=5, lw=2, capsize=2, label='MMR over the 50 LLM beams (lambda 0 ... 1)')
            for lam in (0.0, 0.03, 0.1, 1.0):
                ax.annotate(f'{lam:g}', (mdiv.loc[lam, meas], mdiv.loc[lam, 'HR@10']), textcoords='offset points', xytext=(5, 3),
                            fontsize=7, color=C['mmr'])
            for i, k in enumerate(dbs):
                lo, hi = parse_ci(dacc.loc[k, 'dHR@10 vs RLN-10 [95% CI]'])[1:]
                y = ddiv.loc[k, 'HR@10']
                ax.errorbar(ddiv.loc[k, meas], y, yerr=[[y - (href + lo)], [href + hi - y]], fmt='s', color=C['dbs'], ms=5, capsize=2,
                            lw=1, label='diverse beam search (7 configurations)' if i == 0 else None)
            ax.plot(ddiv.loc['RLN-10', meas], href, 'D', color=C['ref'], ms=6, ls='', label='RLN-10 (LLM, 10 beams)')
            ax.set_xlabel(xlab, fontsize=8)
            if col == 0:
                ax.set_ylabel(f'HR@10 ({split})')
            ax.grid(alpha=0.25)
            if invert:
                ax.invert_xaxis()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc='lower center', ncol=3)
    fig.suptitle('Games, 5000 rows per split, LLM without assistant (RLN). To the right = more diverse. MMR labels = lambda (lambda 0 = '
                 'RLN-50 top 10);\nbars = paired-bootstrap 95% CI of the difference to lambda 0 (MMR) or to RLN-10 (DBS)', fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f'{OUT}/h4_games_mmr_vs_dbs.png', dpi=130)


if __name__ == '__main__':
    main()
