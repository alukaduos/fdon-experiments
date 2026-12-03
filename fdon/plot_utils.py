# -*- coding: utf-8 -*-
"""Shared plotting utilities (academic style, English labels only)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# palette
PRED_COLOR = "#d62728"      # red = forecast
TRUTH_COLOR = "#1e90ff"     # bright blue = ground truth
MEDIAN_COLOR = "#1f77b4"    # blue = median / lookback


def embed_colors(n):
    """n distinct colors for embedding-vector groups (tau groups)."""
    if n <= 10:
        return [cm.tab10(i) for i in range(n)]
    return [cm.tab20(i % 20) for i in range(n)]


def fan_band_colors():
    """Four quantile band colors (inner -> outer): deep -> light blue,
    spanning a wide luminance range (colorbrewer Blues) so bands separate."""
    return ["#08306b", "#2171b5", "#6baed6", "#c6dbef"]


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"[saved] {path}")
