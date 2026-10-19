"""The figures of EXPERIMENTS.md, Games, 5000 rows per split, from the committed csv in reports/. Run from DecodingMatters/:
python code/figures.py [ablation width dbs mmr]   (no argument = all four) -> reports/figures/
  ablation_games_ln_vs_rln.png   (left) assistant effect on HR@10 against alpha under length normalisation and under RLN; (right) list
                                 homogeneity (BLEU) against alpha in both regimes. Valid, CE-SASRec.
  fusion_games_width.png         decoding fusion minus late fusion against the beam width, HR@10 and NDCG@10, valid and test. CE-SASRec.
  dbs_games_hr_vs_diversity.png  HR@10 against two diversity measures: diverse beam search, with DF-10 and LF-50 (alpha curves). Valid.
  mmr_games_vs_dbs.png           HR@10 against two diversity measures: MMR over the LLM's 50 beams and diverse beam search, valid and test.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from d3_utils import parse_ci

R, OUT = 'reports', 'reports/figures'
C = {'df': '#d55e00', 'lf': '#0072b2', 'ref': '#000000', 'dbs': '#8c3fa8', 'ln': '#009e73', 'mmr': '#0072b2'}   # Okabe-Ito
ALPHAS = [0.9, 0.7, 0.5, 0.3]
MEASURES = (('bleu', 'within-list BLEU of the first 5 tokens\n(lower = more diverse; axis reversed)', True),
            ('cat_entropy', 'entropy of the item categories in the list\n(higher = more diverse)', False))


def ablation():
    eff = pd.read_csv(f'{R}/ablation_games_ce_effects.csv')
    eff = eff[eff['metric'] == 'HR@10'].set_index('alpha')
    div = pd.read_csv(f'{R}/ablation_games_ce_diversity.csv', index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    ax.axhline(0, color=C['ref'], lw=0.8)
    for col, color, label, dx in (('assistant under LN (DF-LN-10 - LN-10)', C['ln'], 'length-normalised decoding (DF-LN-10 minus LN-10)', -0.012),
                                  ('assistant under RLN (DF-10 - RLN-10)', C['df'], 'RLN decoding (DF-10 minus RLN-10)', 0.012)):
        v = [parse_ci(eff.loc[a, col]) for a in ALPHAS]
        ax.errorbar([a + dx for a in ALPHAS], [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]],
                    color=color, marker='o', ms=5, lw=1.4, capsize=3, label=label)
    ax.set_xlabel('alpha (weight of the LLM)')
    ax.set_ylabel('dHR@10: assistant on vs off, same decoding')
    ax.set_xlim(1.0, 0.25)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc='lower right')
    ax = axes[1]
    for prefix, color, label in (('DF-LN-10', C['ln'], 'length normalisation + assistant (DF-LN-10)'), ('DF-10', C['df'], 'RLN + assistant (DF-10)')):
        ax.plot(ALPHAS, [div.loc[f'{prefix} a={a}', 'bleu'] for a in ALPHAS], '-o', color=color, ms=5, lw=1.4, label=label)
    for run, color, label in (('LN-10', C['ln'], 'length normalisation, no assistant (LN-10)'), ('RLN-10', C['df'], 'RLN, no assistant (RLN-10)')):
        ax.axhline(div.loc[run, 'bleu'], color=color, ls='--', lw=1, label=label)
    ax.set_xlabel('alpha (weight of the LLM)')
    ax.set_ylabel('within-list BLEU (higher = more homogeneous)')
    ax.set_xlim(1.0, 0.25)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc='center right')
    fig.suptitle('Games, valid, 5000 rows, CE-SASRec: the assistant under length normalisation and under RLN (bars: paired-bootstrap 95% CI)', fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f'{OUT}/ablation_games_ln_vs_rln.png', dpi=130)


def width():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, col, ylab in ((axes[0], 'dHR@10 DF-LF [95% CI]', 'dHR@10, DF-B minus LF-B'),
                          (axes[1], 'dNDCG@10 DF-LF [95% CI]', 'dNDCG@10, DF-B minus LF-B')):
        ax.axhline(0, color=C['ref'], lw=0.8)
        widths = set()
        for split, name, color, marker, ls, dx in (('valid', 'games_ce', C['lf'], 'o', '-', -0.6), ('test', 'games_test_ce', C['df'], 's', '--', 0.6)):
            d = pd.read_csv(f'{R}/fusion_{name}_width.csv')
            v = [parse_ci(s) for s in d[col]]
            b = d['beams'].tolist()
            widths |= set(b)
            ax.errorbar([x + dx for x in b], [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]],
                        color=color, marker=marker, ls=ls, ms=6, lw=2, capsize=3, label=split)
        ax.set_xlabel('beam width B')
        ax.set_ylabel(ylab)
        ax.set_xticks(sorted(widths))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle('Games, 5000 rows per split, CE-SASRec, alpha 0.7, RLN: decoding fusion minus late fusion at equal width B '
                 '(same rows; bars = paired-bootstrap 95% CI)', fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f'{OUT}/fusion_games_width.png', dpi=130)


def dbs_points(ax, div, acc, meas, annotate):
    """The seven diverse-beam-search configurations, bars = CI of the difference to RLN-10 drawn around RLN-10's HR@10."""
    href = div.loc['RLN-10', 'HR@10']
    runs = [k for k in div.index if k.startswith('DBS') and 'control' not in k]
    for i, k in enumerate(runs):
        lo, hi = parse_ci(acc.loc[k, 'dHR@10 vs RLN-10 [95% CI]'])[1:]
        y = div.loc[k, 'HR@10']
        ax.errorbar(div.loc[k, meas], y, yerr=[[y - (href + lo)], [href + hi - y]], fmt='s', color=C['dbs'], ms=5, capsize=2, lw=1,
                    label='diverse beam search (7 configurations)' if i == 0 else None)
        if annotate:
            g, l = k.replace('DBS G=', '').replace(' lambda=', '/').split('/')
            ax.annotate(f'G{g} l{l}', (div.loc[k, meas], y), textcoords='offset points', xytext=(4, -9), fontsize=6.5, color=C['dbs'])


def dbs():
    ddiv = pd.read_csv(f'{R}/dbs_games_diversity.csv', index_col=0)
    dacc = pd.read_csv(f'{R}/dbs_games_accuracy.csv').set_index('run')
    fdiv = pd.read_csv(f'{R}/fusion_games_ce_diversity.csv', index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (meas, xlab, invert) in zip(axes, MEASURES):
        for prefix, color in (('DF-10', C['df']), ('LF-50', C['lf'])):
            runs = [f'{prefix} a={a}' for a in ALPHAS]
            ax.plot(fdiv.loc[runs, meas], fdiv.loc[runs, 'HR@10'], '-o', color=color, label=f'{prefix} (alpha 0.9 ... 0.3)', ms=4, lw=1.1, alpha=0.8)
        for run, marker in (('RLN-10', 's'), ('RLN-50 top-10', 'D')):
            ax.plot(fdiv.loc[run, meas], fdiv.loc[run, 'HR@10'], marker, color=C['ref'], ms=6, ls='', label=run)
        dbs_points(ax, ddiv, dacc, meas, annotate=True)
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel('HR@10')
        ax.margins(x=0.06)
        ax.grid(alpha=0.25)
        if invert:
            ax.invert_xaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc='lower center', ncol=3)
    fig.suptitle('Games, valid, 5000 rows: diverse beam search (RLN, no assistant; G = groups, l = lambda; bars = paired-bootstrap 95% CI) '
                 'against DF-10 and LF-50 (CE-SASRec);\nto the right = more diverse', fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(f'{OUT}/dbs_games_hr_vs_diversity.png', dpi=130)


def mmr():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), sharey='row')
    for row, (split, name) in enumerate((('valid', 'games'), ('test', 'games_test'))):
        mdiv = pd.read_csv(f'{R}/mmr_{name}_diversity.csv', index_col=0)
        macc = pd.read_csv(f'{R}/mmr_{name}_accuracy.csv', index_col=0)
        ddiv = pd.read_csv(f'{R}/dbs_{name}_diversity.csv', index_col=0)
        dacc = pd.read_csv(f'{R}/dbs_{name}_accuracy.csv').set_index('run')
        for col, (meas, xlab, invert) in enumerate(MEASURES):
            ax = axes[row, col]
            m = [parse_ci(s) for s in macc['dHR@10 vs lambda=0 [95% CI]']]
            ax.errorbar(mdiv[meas], mdiv['HR@10'], yerr=[[x[0] - x[1] for x in m], [x[2] - x[0] for x in m]], color=C['mmr'],
                        marker='o', ms=5, lw=2, capsize=2, label='MMR over the 50 LLM beams (lambda 0 ... 1)')
            for lam in (0.0, 0.03, 0.1, 1.0):
                ax.annotate(f'{lam:g}', (mdiv.loc[lam, meas], mdiv.loc[lam, 'HR@10']), textcoords='offset points', xytext=(5, 3),
                            fontsize=7, color=C['mmr'])
            dbs_points(ax, ddiv, dacc, meas, annotate=False)
            ax.plot(ddiv.loc['RLN-10', meas], ddiv.loc['RLN-10', 'HR@10'], 'D', color=C['ref'], ms=6, ls='', label='RLN-10 (LLM, 10 beams)')
            ax.set_xlabel(xlab, fontsize=8)
            if col == 0:
                ax.set_ylabel(f'HR@10 ({split})')
            ax.grid(alpha=0.25)
            if invert:
                ax.invert_xaxis()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc='lower center', ncol=3)
    fig.suptitle('Games, 5000 rows per split, LLM without assistant (RLN). To the right = more diverse. MMR labels = lambda (lambda 0 = '
                 'RLN-50 top-10);\nbars = paired-bootstrap 95% CI of the difference to lambda 0 (MMR) or to RLN-10 (DBS)', fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(f'{OUT}/mmr_games_vs_dbs.png', dpi=130)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    figures = {'ablation': ablation, 'width': width, 'dbs': dbs, 'mmr': mmr}
    for f in sys.argv[1:] or figures:
        figures[f]()
