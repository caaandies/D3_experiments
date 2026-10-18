"""Figure of M2 (EXPERIMENTS.md): decoding fusion minus late fusion against the beam width, valid and test, from
reports/m2_games{,_test}_ce_width.csv (code/analyze_width.py). Run from DecodingMatters/: python code/plot_m2_width.py
-> reports/figures/m2_games_width.png
"""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

R, OUT = 'reports', 'reports/figures'
SPLITS = (('valid', 'games_ce', '#0072b2', 'o', '-', -0.6), ('test', 'games_test_ce', '#d55e00', 's', '--', 0.6))   # Okabe-Ito


def parse_ci(s):
    return tuple(float(x) for x in re.findall(r'[+-]\d+\.\d+', s))


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, col, ylab in ((axes[0], 'dHR@10 DF-LF [95% CI]', 'dHR@10, DF-B minus LF-B'),
                          (axes[1], 'dNDCG@10 DF-LF [95% CI]', 'dNDCG@10, DF-B minus LF-B')):
        ax.axhline(0, color='#000000', lw=0.8)
        widths = set()
        for split, name, color, marker, ls, dx in SPLITS:
            p = f'{R}/m2_{name}_width.csv'
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p)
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
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f'{OUT}/m2_games_width.png', dpi=130)


if __name__ == '__main__':
    main()
