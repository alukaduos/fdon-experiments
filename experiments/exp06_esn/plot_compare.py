# -*- coding: utf-8 -*-
"""Figures for Deepened FDON-nowrap (5 rolls) vs ESN -- read-only.

Design rule requested by the user: NO explanatory text inside the figures.
Only axis labels, ticks, the legend, roll-boundary guides and the secondary
x-axis are drawn; every interpretation lives in the task report and captions.

Outputs (independent files for LaTeX, PNG 300 dpi + vector PDF):
    figs/mg_noisefree_fdnowrap_vs_esn_closed5roll_nrmse.png       / .pdf  (linear)
    figs/mg_noisefree_fdnowrap_vs_esn_closed5roll_nrmse_log.png   / .pdf  (log y)
    figs/mg_noisefree_fdnowrap_vs_esn_1ls_nrmse.png               / .pdf  (log y)
    figs/mg_noisefree_fdnowrap_vs_esn_closed5roll_fresh_nrmse.png / .pdf  (log y)
File stems are kept unchanged so existing report includes stay valid.
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# Paper figures: all fonts enlarged by 50% (project convention). Both the
# global rcParams and every explicit fontsize/labelsize are patched, since
# changing rcParams alone does not override explicit keyword arguments.
FS = 1.5
matplotlib.rcParams.update({
    "font.size": 10 * FS,
    "axes.labelsize": 10 * FS,
    "xtick.labelsize": 9 * FS,
    "ytick.labelsize": 9 * FS,
    "legend.fontsize": 9 * FS,
})

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figs")

RED = "#d62728"        # Deepened FDON-nowrap (primary)
BLUE = "#1e90ff"       # ESN
GREY = "#cccccc"       # roll boundaries
LABEL_F = "Deepened FDON-nowrap"
LABEL_E = "ESN"


def dual_axis(ax, LS):
    ax.set_xlabel("prediction step", fontsize=10 * FS)
    sec = ax.secondary_xaxis(
        "top", functions=(lambda s: s / LS, lambda t: t * LS))
    sec.tick_params(labelsize=8 * FS)
    sec.set_xlabel(r"$t\,/\,\mathrm{LS}$", fontsize=9 * FS)


def draw(ax, xs, mean, sd, color, linestyle, label, log=False):
    lo, hi, curve = mean - sd, mean + sd, mean
    if log:
        # On a log axis mean-sd can be <= 0. Floor the lower edge of the
        # band at 25% of the mean: display-only, the curves/data are unchanged.
        lo = np.maximum(lo, 0.25 * np.maximum(curve, 1e-4))
        hi = np.maximum(hi, 1e-4)
        curve = np.maximum(curve, 1e-4)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.plot(xs, curve, color=color, lw=1.8, ls=linestyle, label=label)


def save(fig, stem):
    os.makedirs(FIG, exist_ok=True)
    png = os.path.join(FIG, stem + ".png")
    pdf = os.path.join(FIG, stem + ".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {png}\n[fig] {pdf}", flush=True)


def ymax_of(mf, sf, me, se, pad=1.10):
    parts = []
    for m, s in ((mf, sf), (me, se)):
        ok = np.isfinite(m)
        if ok.any():
            parts.append(m[ok] + s[ok])
    v = np.concatenate(parts) if parts else np.array([1.0])
    v = v[np.isfinite(v)]
    return float(np.max(v)) * pad if v.size else 1.0


def finish(ax, xs, LS, ylabel, *, log=False, ymax=None, boundaries=None,
           ymin=1e-3, yticks=None):
    if boundaries:
        for b in boundaries:
            ax.axvline(b, color=GREY, lw=0.8, ls=":", alpha=0.9)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylabel(ylabel, fontsize=10 * FS)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(bottom=ymin)
        if yticks is not None:
            ax.set_yticks(yticks)
            # LogFormatterSciNotation labels only exact powers of ten;
            # format explicit non-power ticks as plain decimals.
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda v, _pos: f"{v:g}"))
    else:
        ax.set_ylim(0, ymax)
    dual_axis(ax, LS)
    ax.legend(frameon=False, loc="upper left", fontsize=9 * FS)
    ax.tick_params(labelsize=9 * FS)


def panel(z, tag, upto, *, log=False):
    xs = np.arange(1, upto + 1)
    mf = z[f"mean_fdon_{tag}"][:upto]
    sf = z[f"std_fdon_{tag}"][:upto]
    me = z[f"mean_esn_{tag}"][:upto]
    se = z[f"std_esn_{tag}"][:upto]
    return xs, mf, sf, me, se


def main():
    z = np.load(os.path.join(RES, "fdnowrap_vs_esn_5roll_curves.npz"),
                allow_pickle=True)
    LS = int(z["LS"])
    H = int(z["HORIZON"])
    TOTAL = int(z["TOTAL"])
    proto = json.loads(str(z["protocol"]))
    print(f"[fig] {proto['purpose']}", flush=True)
    print(f"[fig] LS={LS} H={H} TOTAL={TOTAL}", flush=True)
    bounds = list(range(H, TOTAL, H))

    # ---- Fig. E1: five closed-loop rolls, linear scale ------------------
    xs, mf, sf, me, se = panel(z, "A", TOTAL)
    ymax = ymax_of(mf, sf, me, se)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    draw(ax, xs, mf, sf, RED, "-", LABEL_F)
    draw(ax, xs, me, se, BLUE, "--", LABEL_E)
    finish(ax, xs, LS, "stepwise NRMSE", ymax=ymax, boundaries=bounds)
    fig.tight_layout()
    save(fig, "mg_noisefree_fdnowrap_vs_esn_closed5roll_nrmse")

    # ---- Fig. E2: same curves on a log y-axis ---------------------------
    xs, mf, sf, me, se = panel(z, "A", TOTAL)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    draw(ax, xs, mf, sf, RED, "-", LABEL_F, log=True)
    draw(ax, xs, me, se, BLUE, "--", LABEL_E, log=True)
    finish(ax, xs, LS, "stepwise NRMSE", log=True, boundaries=bounds)
    fig.tight_layout()
    save(fig, "mg_noisefree_fdnowrap_vs_esn_closed5roll_nrmse_log")

    # ---- Fig. E3: first 1-LS window (native window), log y -------------
    xs, mf, sf, me, se = panel(z, "A", H)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    draw(ax, xs, mf, sf, RED, "-", LABEL_F, log=True)
    draw(ax, xs, me, se, BLUE, "--", LABEL_E, log=True)
    finish(ax, xs, LS, "stepwise NRMSE", log=True, ymin=1.5e-3,
           yticks=[2e-3, 5e-3, 1e-2, 2e-2, 4e-2])
    fig.tight_layout()
    save(fig, "mg_noisefree_fdnowrap_vs_esn_1ls_nrmse")

    # ---- Fig. E4: protocol B, fresh zero-shot set, log y ---------------
    xs, mf, sf, me, se = panel(z, "B", TOTAL)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    draw(ax, xs, mf, sf, RED, "-", LABEL_F, log=True)
    draw(ax, xs, me, se, BLUE, "--", LABEL_E, log=True)
    finish(ax, xs, LS, "stepwise NRMSE", log=True,
           boundaries=bounds, ymin=1.5e-3)
    fig.tight_layout()
    save(fig, "mg_noisefree_fdnowrap_vs_esn_closed5roll_fresh_nrmse")


if __name__ == "__main__":
    main()
