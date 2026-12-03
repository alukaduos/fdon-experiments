# -*- coding: utf-8 -*-
"""Task 4 figures: cross-model comparison (bar + Pareto) from frozen summary.csv.

Reads case3_compare/results/summary.csv (8-model, 20-seed, noisy Lorenz-63,
rho-generalization protocol) and renders publication figures at 300 dpi + PDF.

Significance markers are frozen conclusions from results/significance.txt
(paired two-sided t-test vs FDON): LSTM/GRU n.s., all others p<0.001 (***).
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

# Fixed canvas for BOTH task4 panels (per 论文图件规范 + 2026-11-22 accord):
# 3000 x 1800 px at 300 dpi (figsize 10 x 6). These are standalone full figures
# (8 bars + significance/n labels; 8 model annotations), denser than a 2x2 panel,
# so they need a full-figure canvas, not the 2372x1292 single-panel size used by C1.
# No bbox_inches='tight' -> figsize*dpi maps exactly to pixel size.
FIG_W, FIG_H = 10, 6

RED, ORANGE, BLUE = "#d62728", "#ff7f0e", "#1e90ff"
ORDER = ["FDON", "LSTM", "GRU", "TCN", "NBEATS", "iTransformer",
         "TimeXer", "TimesNet"]
# significance vs FDON (frozen from significance.txt)
SIG = {"LSTM": "n.s.", "GRU": "n.s.", "TCN": "***", "NBEATS": "***",
       "iTransformer": "***", "TimeXer": "***", "TimesNet": "***"}


def load():
    rows = {}
    with open(os.path.join(RESULTS, "summary.csv")) as f:
        for r in csv.DictReader(f):
            # frozen CSV keeps the internal tag "FDON-opt"; the paper name is "FDON"
            name = "FDON" if r["model"] == "FDON-opt" else r["model"]
            rows[name] = r
    return rows


def color(name):
    if name == "FDON":
        return RED
    if name in ("LSTM", "GRU"):
        return ORANGE
    return BLUE


def main():
    rows = load()
    names = ORDER
    mse = np.array([float(rows[n]["mse_mean"]) for n in names])
    std = np.array([float(rows[n]["mse_std"]) for n in names])
    params = np.array([int(rows[n]["n_params"]) for n in names])
    time = np.array([float(rows[n]["time_mean_s"]) for n in names])
    nseeds = np.array([int(rows[n]["n_seeds"]) for n in names])
    colors = [color(n) for n in names]

    # ---------- Fig 1: MSE bar chart with significance ----------
    # Fonts below are ALREADY scaled x1.5 per 论文图件规范 §2.1.
    # Do NOT run redraw_font15.py on this script (would scale a second time).
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=300)
    x = np.arange(len(names))
    bars = ax.bar(x, mse, yerr=std, capsize=4, color=colors, alpha=0.88,
                  edgecolor="black", linewidth=0.6, error_kw=dict(lw=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=15)
    ax.set_ylabel("Zero-shot test MSE", fontsize=16.5)
    ax.tick_params(axis="y", labelsize=15)
    ax.set_ylim(0, 22.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    # numeric value + n above each bar
    for b, s, sd, ns in zip(bars, mse, std, nseeds):
        ax.text(b.get_x() + b.get_width() / 2, s + sd + 0.35,
                f"{s:.2f}", ha="center", va="bottom", fontsize=12.75)
        ax.text(b.get_x() + b.get_width() / 2, s + sd + 1.15,
                f"n={ns}", ha="center", va="bottom", fontsize=10.5, color="gray")
    # significance marker (vs FDON) at a single fixed height above all bars
    for i, n in enumerate(names):
        if n == "FDON":
            continue
        b = bars[i]
        ax.text(b.get_x() + b.get_width() / 2, 20.9, SIG[n],
                ha="center", va="bottom", fontsize=13.5,
                color=RED if SIG[n] != "n.s." else "gray",
                fontweight="bold" if SIG[n] == "***" else "normal")

    # dashed reference at FDON level
    ax.axhline(mse[0], color=RED, linestyle="--", lw=1, alpha=0.5)
    ax.text(len(names) - 0.45, mse[0] + 0.25, "FDON level",
            color=RED, fontsize=12, ha="right")

    handles = [Patch(color=RED, label="FDON (ours)"),
               Patch(color=ORANGE, label="RNN (LSTM / GRU)"),
               Patch(color=BLUE, label="Other baselines")]
    ax.legend(handles=handles, loc="upper left", fontsize=13.5, framealpha=0.9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGS, f"task4_comparison_bar.{ext}"),
                    dpi=300, facecolor="white")
    plt.close(fig)

    # ---------- Fig 2: Pareto (accuracy vs training cost) ----------
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=300)
    sizes = 140 * np.sqrt(params / params.min())
    ax.scatter(time, mse, s=sizes, c=colors, alpha=0.8, edgecolor="black",
               linewidth=0.7, zorder=3)

    offsets = {
        # keep every label inside the plotting box: FDON/LSTM sit at the top
        # (inverted y), TimesNet at the right edge -> move those labels inward
        "FDON": (10, -30), "LSTM": (10, -30), "GRU": (-58, -18),
        "TCN": (8, -26), "NBEATS": (10, 6), "iTransformer": (-48, 24),
        "TimeXer": (34, 24), "TimesNet": (-95, -5),
    }
    for n, t, m, p in zip(names, time, mse, params):
        dx, dy = offsets[n]
        ax.annotate(f"{n}\n({p/1000:.0f}K)", (t, m),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=12.75, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec="none", alpha=0.7))

    ax.set_xscale("log")
    ax.set_xlabel("Training time per seed (s, log scale)", fontsize=16.5)
    ax.set_ylabel("Zero-shot test MSE (upper = better)", fontsize=16.5)
    ax.tick_params(axis="both", labelsize=15)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

    # Pareto frontier FDON -> LSTM
    fi = [names.index("FDON"), names.index("LSTM")]
    ax.plot(time[fi], mse[fi], "k--", lw=1.2, alpha=0.7, zorder=2)
    for i in fi:
        ax.scatter([time[i]], [mse[i]], s=260, facecolors="none",
                   edgecolors="black", linewidth=1.6, zorder=5)

    handles = [Patch(color=RED, label="FDON (ours)"),
               Patch(color=ORANGE, label="RNN (LSTM / GRU)"),
               Patch(color=BLUE, label="Other baselines")]
    ax.legend(handles=handles, loc="upper right", fontsize=13.5, framealpha=0.9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGS, f"task4_pareto.{ext}"),
                    dpi=300, facecolor="white")
    plt.close(fig)

    print("Saved:")
    for f in ("task4_comparison_bar.png", "task4_comparison_bar.pdf",
              "task4_pareto.png", "task4_pareto.pdf"):
        print("  ", os.path.join(FIGS, f))


if __name__ == "__main__":
    main()
