# -*- coding: utf-8 -*-
"""Task 5 selected: accuracy-cost Pareto scatter, ONE subplot per dataset.

4 datasets -> 2x2 subplots, 8 models each (32 points total).
  x        : test MSE (log scale, smaller = better)
  y        : training time (s, log scale, per-panel auto range)
  size     : bubble area proportional to parameter count (global mapping)
  marker   : one shape per model; FDON = five-pointed star '*'
  facecolor: HSV hue encoding the number of training epochs (shared colour bar)

Subplot titles are the bare dataset names. x-labels only on the bottom row,
y-labels only on the left column. FDON is drawn exactly like the others
(same size/edge), distinguished only by the star marker.
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter, NullFormatter

# ---- Unified typography (论文图件规范 §0.2 / §2.1: every element x 1.5) ----
FS_AXIS = 15.75    # xlabel / ylabel        (10.5 -> 15.75)
FS_TICK = 13.5     # all ticks, cbar ticks  (9 -> 13.5)
FS_CBAR = 16.5     # colourbar label        (11 -> 16.5)
FS_LEG = 14.25     # legend text            (9.5 -> 14.25)
FS_LEGTIT = 15.75  # legend title           (10.5 -> 15.75)
FS_PANEL = 15.0    # panel letters (a)-(d)

# Plain-decimal x ticks per panel (hand-picked from data range, no 10^n labels)
XTICKS = {
    'A1/traffic':    [0.50, 0.55, 0.60],
    'B5/sunspot_zs': [0.25, 0.30, 0.40, 0.50],
    'B6/laser_zs':   [0.02, 0.03, 0.04, 0.05],
    'B8/eeg_zs':     [0.80, 1.00, 1.20],
}

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = r'E:/教研科研/26文章FastDON-wraped/任务5_节选_三组合并表.csv'
FIGDIR = os.path.join(HERE, 'figs')
os.makedirs(FIGDIR, exist_ok=True)
PNG = os.path.join(FIGDIR, 'task5_selected_pareto.png')
PDF = os.path.join(FIGDIR, 'task5_selected_pareto.pdf')

KEYS = ['A1/traffic', 'B5/sunspot_zs', 'B6/laser_zs', 'B8/eeg_zs']
DATASET_LABEL = {
    'A1/traffic': 'Traffic',
    'B5/sunspot_zs': 'Sunspot',
    'B6/laser_zs': 'Laser',
    'B8/eeg_zs': 'EEG',
}
MARKERS = {
    'FDON': '*', 'LSTM': 'o', 'GRU': 's', 'TCN': '^',
    'NBEATS': 'D', 'TimesNet': 'v', 'TimeXer': 'P', 'iTransformer': 'X',
}
MODEL_ORDER = ['FDON', 'LSTM', 'GRU', 'TCN', 'NBEATS', 'TimesNet', 'TimeXer', 'iTransformer']


def main():
    rows = list(csv.DictReader(open(CSV, encoding='utf-8-sig')))
    assert len(rows) == 32, len(rows)

    params = np.array([float(r['n_params']) for r in rows])
    epochs = np.array([float(r['epochs']) for r in rows])

    pmin, pmax = params.min(), params.max()
    S_MIN, S_MAX = 105.0, 720.0
    s = S_MIN + (params - pmin) / (pmax - pmin) * (S_MAX - S_MIN)

    cmap = ListedColormap(plt.cm.hsv(np.linspace(0.0, 0.8, 256)), name='hsv08')
    norm = Normalize(vmin=epochs.min(), vmax=epochs.max())

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
    axes = axes.ravel()

    for idx, (ax, key) in enumerate(zip(axes, KEYS)):
        sub = [r for r in rows if r['exp_key'] == key]
        times = [float(r['train_time_s']) for r in sub]
        for r in sub:
            i = rows.index(r)
            z = 4 if r['model'] == 'FDON' else 3
            ax.scatter(float(r['mse_mean']), float(r['train_time_s']), s=s[i],
                       c=epochs[i], cmap=cmap, norm=norm, marker=MARKERS[r['model']],
                       edgecolors='face', linewidths=1.0, alpha=0.92, zorder=z)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.grid(True, which='both', ls='--', lw=0.4, alpha=0.45)
        ax.tick_params(axis='both', which='major', labelsize=FS_TICK)
        # plain decimal x ticks (log axis) -> no 10^n scientific notation
        ax.set_xticks(XTICKS[key])
        fmt = ScalarFormatter(useMathText=False)
        fmt.set_scientific(False)
        ax.xaxis.set_major_formatter(fmt)
        # suppress log-axis minor tick labels (0.9 -> "9 x 10^-1" otherwise)
        ax.xaxis.set_minor_formatter(NullFormatter())
        # panel letter at LOWER-RIGHT of the plotting area, per Fig. 5.1 caption
        ax.text(0.96, 0.05, f'({chr(97 + idx)})', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=FS_PANEL, fontweight='bold',
                zorder=10, bbox=dict(fc='white', ec='none', alpha=0.7, pad=1.2))
        # per-panel y range so the points spread out more (extra headroom for large bubbles)
        ax.set_ylim(min(times) / 1.6, max(times) * 2.0)

    # shared-axis labels: x only on bottom row, y only on left column
    for i, ax in enumerate(axes):
        if i >= 2:
            ax.set_xlabel('Test MSE (log scale)', fontsize=FS_AXIS)
        if i % 2 == 0:
            ax.set_ylabel('Training time (s, log scale)', fontsize=FS_AXIS)

    # Whole-figure title & per-panel dataset titles are carried by the caption
    # (see Fig. 5.1), so nothing is printed above the axes.

    # shared colour bar = epochs
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, pad=0.035, fraction=0.045, aspect=30)
    cb.set_label('Epochs (marker face colour)', fontsize=FS_CBAR)
    cb.ax.tick_params(labelsize=FS_TICK)

    # shared model-marker legend at the bottom
    model_handles = [Line2D([], [], marker=MARKERS[m], color='none',
                            markerfacecolor='0.55', markeredgecolor='0.25',
                            markersize=10, markeredgewidth=1.1, label=m)
                     for m in MODEL_ORDER]
    fig.legend(handles=model_handles, loc='lower center', ncol=8, frameon=False,
               title='Model (marker shape)', title_fontsize=FS_LEGTIT,
               fontsize=FS_LEG,
               bbox_to_anchor=(0.5, -0.015), handletextpad=0.25, columnspacing=0.9)

    fig.subplots_adjust(left=0.075, right=0.86, bottom=0.15, top=0.97,
                        wspace=0.24, hspace=0.30)

    fig.savefig(PNG, dpi=300, bbox_inches='tight')
    fig.savefig(PDF, bbox_inches='tight')
    print('saved:', PNG)
    print('saved:', PDF)
    for key in KEYS:
        ts = [float(r['train_time_s']) for r in rows if r['exp_key'] == key]
        print(f'{DATASET_LABEL[key]:8s} time range {min(ts):.2f} - {max(ts):.2f}')


if __name__ == '__main__':
    main()
