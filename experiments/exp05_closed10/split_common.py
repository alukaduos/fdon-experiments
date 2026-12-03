# -*- coding: utf-8 -*-
"""Shared plotting style for split standalone figures.

All fonts are scaled by FS=1.5 relative to the original multi-panel figures,
because the paper tiles several panels side by side (each gets shrunk) and the
original labels became unreadable at reduced size.
"""
import os

FS = 1.5  # global font scale applied to every split figure

RED = "#d62728"
BLUE = "#1e90ff"
GREY = "#999999"


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11 * FS,
        "axes.labelsize": 11 * FS,
        "axes.titlesize": 12 * FS,
        "xtick.labelsize": 9 * FS,
        "ytick.labelsize": 9 * FS,
        "legend.fontsize": 9 * FS,
        "axes.unicode_minus": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })
    return plt


def save_both(fig, out_dir, stem):
    png = os.path.join(out_dir, stem + ".png")
    pdf = os.path.join(out_dir, stem + ".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    print("saved:", png)
    print("saved:", pdf)
