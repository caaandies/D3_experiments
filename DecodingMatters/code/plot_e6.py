"""Figures of E6 (Games, valid, 5000 rows) from the committed csv in reports/: python code/plot_e6.py  (run from DecodingMatters/).
  e6_games_alpha_curves.png     dHR@10 / dNDCG@10 vs RLN-10 as a function of alpha: D3, rerank of the 50-beam pool, rerank of the 10-beam pool
  e6_games_hr_vs_diversity.png  HR@10 against two list-diversity measures (alpha is only the curve parameter)
  e6_games_controls_bce.png     (a) rerank of the 50-beam pool with a non-personal second signal, (b) CE-SASRec vs BCE-SASRec
  e6_games_valid_vs_test.png    dHR@10 vs RLN-10 as a function of alpha on valid (exploration) and on test (confirmation, same grid, same plot)
"""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = 'reports'
OUT = f'{R}/figures'
os.makedirs(OUT, exist_ok=True)
C = {'D3': '#d55e00', 'fuse50': '#0072b2', 'fuse10': '#7f7f7f', 'rln': '#000000', 'bce': '#cc79a7', 'other': '#009e73', 'pop': '#e69f00'}
ALPHAS = [0.9, 0.7, 0.5, 0.3]


def parse_ci(s):
    """'+0.0034 [+0.0006; +0.0062]' -> (mean, lo, hi)"""
    return tuple(float(x) for x in re.findall(r'[+-]\d+\.\d+', s))


def acc_table():
    df = pd.read_csv(f'{R}/e6_games_ce_accuracy.csv').set_index('run')
    out = {}
    for m in ('HR@10', 'NDCG@10'):
        col = f'd{m} vs RLN-10 [95% CI]'
        out[m] = {run: parse_ci(v) for run, v in df[col].items()}
    return out


def series(tab, prefix):
    pts = [tab[f'{prefix} a={a}'] for a in ALPHAS]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts]), np.array([p[2] for p in pts])


def errbar(ax, x, y, lo, hi, color, label, dx=0.0, marker='o'):
    ax.errorbar(np.asarray(x) + dx, y, yerr=[y - lo, hi - y], color=color, label=label, marker=marker, ms=5, lw=1.4, capsize=3)


def fig_alpha_curves():
    tab = acc_table()
    fine = pd.read_csv(f'{R}/fusion_games_ce_pool50.csv')   # its dHR@10 column is relative to the pool's LLM order, so subtract RLN-10 ourselves
    base = pd.read_csv(f'{R}/e6_games_ce_accuracy.csv').set_index('run').loc['RLN-10']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, m, ylab in zip(axes, ('HR@10', 'NDCG@10'), ('dHR@10 vs RLN-10', 'dNDCG@10 vs RLN-10')):
        ax.axhline(0, color=C['rln'], lw=0.8)
        r50 = tab[m]['RLN-50 top10']
        ax.axhspan(r50[1], r50[2], color=C['rln'], alpha=0.07)
        ax.axhline(r50[0], color=C['rln'], lw=1, ls='--', label='RLN-50 top-10 (no assistant), shaded: its CI')
        ax.plot(fine['alpha'], fine[m] - base[m], color=C['fuse50'], lw=0.8, alpha=0.5)
        for key, prefix, label, dx in (('fuse10', 'fuse10', 'rerank of the 10 LLM beams', -0.012), ('D3', 'D3', 'D3 (assistant inside the beam search)', 0.0),
                                       ('fuse50', 'fuse50', 'rerank of the 50 LLM beams', 0.012)):
            y, lo, hi = series(tab[m], prefix)
            errbar(ax, ALPHAS, y, lo, hi, C[key], label, dx)
        ax.set_xlabel('alpha (weight of the LLM; 1 = assistant off)')
        ax.set_ylabel(ylab)
        ax.set_xlim(1.0, 0.25)
        ax.grid(alpha=0.25)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc='lower center', ncol=4)
    fig.suptitle('Games, valid, 5000 rows, CE-SASRec: gain over RLN-10 as a function of alpha (bars: paired-bootstrap 95% CI; thin line: rerank-50 on a fine grid)', fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(f'{OUT}/e6_games_alpha_curves.png', dpi=130)


def fig_valid_vs_test():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, split, name in ((axes[0], 'valid', 'e6_games_ce_accuracy.csv'), (axes[1], 'test', 'e6_games_test_ce_accuracy.csv')):
        df = pd.read_csv(f'{R}/{name}').set_index('run')
        tab = {run: parse_ci(v) for run, v in df['dHR@10 vs RLN-10 [95% CI]'].items()}
        ax.axhline(0, color=C['rln'], lw=0.8)
        r50 = tab['RLN-50 top10']
        ax.axhspan(r50[1], r50[2], color=C['rln'], alpha=0.07)
        ax.axhline(r50[0], color=C['rln'], lw=1, ls='--', label='RLN-50 top-10 (no assistant), shaded: its CI')
        for key, prefix, label, dx in (('fuse10', 'fuse10', 'rerank of the 10 LLM beams', -0.012), ('D3', 'D3', 'D3 (assistant inside the beam search)', 0.0),
                                       ('fuse50', 'fuse50', 'rerank of the 50 LLM beams', 0.012)):
            y, lo, hi = series({'HR@10': tab}['HR@10'], prefix)
            errbar(ax, ALPHAS, y, lo, hi, C[key], label, dx)
        ax.set_title(f'{split}: HR@10 of RLN-10 = {df.loc["RLN-10", "HR@10"]:.4f}', fontsize=9)
        ax.set_xlabel('alpha (weight of the LLM; 1 = assistant off)')
        ax.set_xlim(1.0, 0.25)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel('dHR@10 vs RLN-10')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc='lower center', ncol=4)
    fig.suptitle('Games, CE-SASRec, 5000 rows per split: the pre-declared alpha grid on valid (exploration) and on test (confirmation); bars = paired-bootstrap 95% CI', fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(f'{OUT}/e6_games_valid_vs_test.png', dpi=130)


def fig_diversity():
    d = pd.read_csv(f'{R}/e6_games_ce_diversity.csv', index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, col, xlab, invert in ((axes[0], 'bleu', 'within-list BLEU of the first 5 tokens (higher = more homogeneous)', True),
                                  (axes[1], 'cat_entropy', 'entropy of the item categories in the list (higher = more diverse)', False)):
        for prefix, color, label in (('D3', C['D3'], 'D3'), ('fuse50', C['fuse50'], 'rerank of the 50 LLM beams')):
            runs = [f'{prefix} a={a}' for a in ALPHAS]
            ax.plot(d.loc[runs, col], d.loc[runs, 'HR@10'], '-o', color=color, label=label, ms=5, lw=1.2)
            for a, run in zip(ALPHAS, runs):
                ax.annotate(f'{a}', (d.loc[run, col], d.loc[run, 'HR@10']), textcoords='offset points', xytext=(4, 4), fontsize=7, color=color)
        for run, marker in (('RLN-10', 's'), ('RLN-50 top10', 'D')):
            ax.plot(d.loc[run, col], d.loc[run, 'HR@10'], marker, color=C['rln'], ms=6, label=run, ls='')
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel('HR@10')
        ax.grid(alpha=0.25)
        ax.margins(x=0.06)
        if invert:
            ax.invert_xaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc='lower center', ncol=4)
    fig.suptitle('Games, valid, 5000 rows, CE-SASRec: accuracy against list diversity (labels = alpha; to the right = more diverse)', fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(f'{OUT}/e6_games_hr_vs_diversity.png', dpi=130)


def fig_controls_bce():
    ctl = pd.read_csv(f'{R}/e6_games_ce_controls.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.axhline(0, color=C['rln'], lw=0.8)
    for sig, key, label, dx in (('SASRec (this user)', 'fuse50', 'SASRec of this user', -0.012), ('SASRec of another user', 'other', 'SASRec of another user (rows shuffled)', 0.0),
                                ('popularity', 'pop', 'popularity (train counts)', 0.012)):
        s = ctl[ctl['signal'] == sig].sort_values('alpha', ascending=False)
        errbar(ax, s['alpha'].values, s['dHR@10_vs_pool'].values, s['dHR@10_lo'].values, s['dHR@10_hi'].values, C[key], label, dx)
    ax.set_xlabel('alpha (weight of the LLM)')
    ax.set_ylabel('dHR@10 vs the LLM order of the same 50 beams')
    ax.set_title('(a) second signal that is not about this user', fontsize=9)
    ax.set_xlim(1.0, 0.25)
    ax.legend(fontsize=7.5, loc='lower left')
    ax.grid(alpha=0.25)
    ax = axes[1]
    ax.axhline(0, color=C['rln'], lw=0.8)
    for tag, key, label in (('ce', 'fuse50', 'CE-SASRec (valid HR@10 0.1012 alone)'), ('bce', 'bce', 'BCE-SASRec (valid HR@10 0.0689 alone)')):
        f = pd.read_csv(f'{R}/fusion_games_{tag}_pool50.csv')
        ax.plot(f['alpha'], f['dHR@10'], color=C[key], label=label, lw=1.4)
        ax.fill_between(f['alpha'], f['dHR@10'] - 1.96 * f['dHR@10_se'], f['dHR@10'] + 1.96 * f['dHR@10_se'], color=C[key], alpha=0.15)
    ax.set_xlabel('alpha (weight of the LLM)')
    ax.set_ylabel('dHR@10 vs the LLM order of the same 50 beams')
    ax.set_title('(b) assistant quality: CE vs BCE', fontsize=9)
    ax.set_xlim(1.0, 0.0)
    ax.legend(fontsize=7.5, loc='lower left')
    ax.grid(alpha=0.25)
    fig.suptitle('Games, valid, 5000 rows (bars: paired-bootstrap 95% CI; bands: +-1.96 paired SE)', fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f'{OUT}/e6_games_controls_bce.png', dpi=130)


if __name__ == '__main__':
    fig_alpha_curves()
    fig_diversity()
    fig_controls_bce()
    fig_valid_vs_test()
