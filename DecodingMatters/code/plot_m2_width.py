"""Figure of M2 (EXPERIMENTS.md): decoding fusion vs late fusion against the beam width, from reports/m2_games_ce_width.csv
(code/analyze_width.py). Run from DecodingMatters/: python code/plot_m2_width.py -> reports/figures/m2_games_width.png
"""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

R, OUT = 'reports', 'reports/figures'
C = {'DF': '#d55e00', 'LF': '#0072b2', 'rln': '#000000'}   # Okabe-Ito, as in plot_e7_e8.py


def parse_ci(s):
    return tuple(float(x) for x in re.findall(r'[+-]\d+\.\d+', s))


def main():
    d = pd.read_csv(f'{R}/m2_games_ce_width.csv')
    b = d['beams'].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    ax = axes[0]
    for col, color, marker, ls, label in (('HR@10 DF', C['DF'], 'o', '-', 'decoding fusion, DF-B'),
                                          ('HR@10 LF', C['LF'], 's', '--', 'late fusion of the LLM pool, LF-B'),
                                          ('HR@10 RLN top10', C['rln'], 'D', ':', 'LLM alone, RLN-B top 10')):
        ax.plot(b, d[col], marker=marker, ls=ls, color=color, ms=6, lw=2, label=label)
    ax.set_xlabel('beam width B')
    ax.set_ylabel('HR@10')
    ax.set_xticks(b)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc='lower right')
    ax = axes[1]
    v = [parse_ci(s) for s in d['dHR@10 DF-LF [95% CI]']]
    y = [x[0] for x in v]
    ax.axhline(0, color=C['rln'], lw=0.8)
    ax.errorbar(b, y, yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], color=C['DF'], marker='o', ms=6, lw=2, capsize=3)
    ax.set_xlabel('beam width B')
    ax.set_ylabel('dHR@10, DF-B minus LF-B (same rows)')
    ax.set_xticks(b)
    ax.grid(alpha=0.25)
    fig.suptitle('Games, valid, 5000 rows, CE-SASRec, alpha 0.7, RLN; right: bars = paired-bootstrap 95% CI', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f'{OUT}/m2_games_width.png', dpi=130)


if __name__ == '__main__':
    main()
