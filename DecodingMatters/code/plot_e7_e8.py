"""Figures of E7 (diverse beam search) and E8 (assistant with length normalisation), Games, valid, 5000 rows, from the committed csv in reports/:
python code/plot_e7_e8.py (run from DecodingMatters/).
  e7_games_dbs_hr_vs_diversity.png   HR@10 against two diversity measures: diverse beam search configurations with the E6 curves (D3, rerank of 50 beams) as references
  e8_games_ln_vs_rln.png             (left) assistant effect on HR@10 against alpha under length normalisation and under RLN; (right) list homogeneity (BLEU) against alpha in both regimes
"""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

R, OUT = 'reports', 'reports/figures'
os.makedirs(OUT, exist_ok=True)
C = {'D3': '#d55e00', 'fuse50': '#0072b2', 'rln': '#000000', 'dbs': '#8c3fa8', 'ln': '#009e73'}
ALPHAS = [0.9, 0.7, 0.5, 0.3]


def parse_ci(s):
    return tuple(float(x) for x in re.findall(r'[+-]\d+\.\d+', s))


def fig_e7():
    d7 = pd.read_csv(f'{R}/e7_games_ce_diversity.csv', index_col=0)
    acc = pd.read_csv(f'{R}/e7_games_ce_accuracy.csv').set_index('run')
    d6 = pd.read_csv(f'{R}/e6_games_ce_diversity.csv', index_col=0)
    ref = d6.loc['RLN-10', 'HR@10']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, col, xlab, invert in ((axes[0], 'bleu', 'within-list BLEU of the first 5 tokens (higher = more homogeneous)', True),
                                  (axes[1], 'cat_entropy', 'entropy of the item categories in the list (higher = more diverse)', False)):
        for prefix, color, label in (('D3', C['D3'], 'D3 (10 beams, alpha 0.9 ... 0.3)'), ('fuse50', C['fuse50'], 'rerank of the 50 LLM beams (alpha 0.9 ... 0.3)')):
            runs = [f'{prefix} a={a}' for a in ALPHAS]
            ax.plot(d6.loc[runs, col], d6.loc[runs, 'HR@10'], '-o', color=color, label=label, ms=4, lw=1.1, alpha=0.8)
        for run, marker in (('RLN-10', 's'), ('RLN-50 top10', 'D')):
            ax.plot(d6.loc[run, col], d6.loc[run, 'HR@10'], marker, color=C['rln'], ms=6, ls='', label=run)
        dbs = [k for k in d7.index if k.startswith('DBS')]
        for k in dbs:
            lo, hi = parse_ci(acc.loc[k, 'dHR@10 vs RLN-10 [95% CI]'])[1:]
            y = d7.loc[k, 'HR@10']
            ax.errorbar(d7.loc[k, col], y, yerr=[[y - (ref + lo)], [ref + hi - y]], fmt='o', color=C['dbs'], ms=5, capsize=2, lw=1, label='diverse beam search' if k == dbs[0] else None)
            g, l = k.replace('DBS G=', '').replace(' lambda=', '/').split('/')
            ax.annotate(f'G{g} l{l}', (d7.loc[k, col], y), textcoords='offset points', xytext=(4, -9), fontsize=6.5, color=C['dbs'])
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel('HR@10')
        ax.margins(x=0.06)
        ax.grid(alpha=0.25)
        if invert:
            ax.invert_xaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc='lower center', ncol=3)
    fig.suptitle('Games, valid, 5000 rows: diverse beam search (RLN, no assistant; G = groups, l = lambda; bars = paired-bootstrap 95% CI) against D3 and rerank;\nto the right = more diverse', fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(f'{OUT}/e7_games_dbs_hr_vs_diversity.png', dpi=130)


def fig_e8():
    eff = pd.read_csv(f'{R}/e8_games_ce_effects.csv')
    eff = eff[eff['metric'] == 'HR@10'].set_index('alpha')
    div = pd.read_csv(f'{R}/e8_games_ce_diversity.csv', index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    ax.axhline(0, color=C['rln'], lw=0.8)
    for col, color, label, dx in (('assistant effect under LN (D3-LN - LN-10)', C['ln'], 'length-normalised decoding (D3-LN minus LN-10)', -0.012),
                                  ('assistant effect under RLN (D3 - RLN-10)', C['D3'], 'RLN decoding (D3 minus RLN-10)', 0.012)):
        v = [parse_ci(eff.loc[a, col]) for a in ALPHAS]
        y = [x[0] for x in v]
        ax.errorbar([a + dx for a in ALPHAS], y, yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], color=color, marker='o', ms=5, lw=1.4, capsize=3, label=label)
    ax.set_xlabel('alpha (weight of the LLM)')
    ax.set_ylabel('dHR@10: assistant on vs off, same decoding')
    ax.set_xlim(1.0, 0.25)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc='lower right')
    ax = axes[1]
    for prefix, color, label in (('D3-LN', C['ln'], 'length normalisation + assistant'), ('D3', C['D3'], 'RLN + assistant')):
        ax.plot(ALPHAS, [div.loc[f'{prefix} a={a}', 'bleu'] for a in ALPHAS], '-o', color=color, ms=5, lw=1.4, label=label)
    for run, color, label in (('LN-10', C['ln'], 'length normalisation, no assistant'), ('RLN-10', C['D3'], 'RLN, no assistant')):
        ax.axhline(div.loc[run, 'bleu'], color=color, ls='--', lw=1, label=label)
    ax.set_xlabel('alpha (weight of the LLM)')
    ax.set_ylabel('within-list BLEU (higher = more homogeneous)')
    ax.set_xlim(1.0, 0.25)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc='center right')
    fig.suptitle('Games, valid, 5000 rows, CE-SASRec: the assistant under length normalisation and under RLN (bars: paired-bootstrap 95% CI)', fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f'{OUT}/e8_games_ln_vs_rln.png', dpi=130)


if __name__ == '__main__':
    fig_e7()
    fig_e8()
