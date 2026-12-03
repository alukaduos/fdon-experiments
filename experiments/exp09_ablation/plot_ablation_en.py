"""Reproducible ENGLISH-label redraw of the FDON component-ablation figure (Fig. C2).

Redesign 2026-11-25
-------------------
The previous figure was hard to read because the tick labels alone had been
enlarged by an external runner to ~22 pt while the category labels, value
annotations and axis titles remained at 9-10 pt (a font-size inversion). This
version rebuilds the figure from the frozen CSVs with a single, uniform 1.5x
type scale, removes the in-axes subplot titles (carried by the caption), splits
the long bar annotations into a two-line block, orders both panels by
descending Delta MSE (full FDON kept on top as the reference), and uses a
balanced canvas. Data, colours and encodings are unchanged.

Scope / guarantees
------------------
* This script ONLY READS the frozen per-run CSVs and ``ablation_summary.csv``.
  It never writes to, edits, or re-generates any of them.
* The original Chinese-label figure ``results/ablation_bar.png`` is NEVER
  overwritten. Only two NEW files are produced:
      results/ablation_bar_en.png   (300 dpi raster)
      results/ablation_bar_en.pdf   (vector, TrueType fonts embedded)
* Every plotted number is recomputed from the 20 per-seed MSE values
  (mean, sample s.d. with ddof=1, and delta vs. the full model) and is
  asserted equal to the frozen summary to 4 decimals BEFORE drawing.
  If any mismatch is found the script aborts without producing a figure.
* Encodings that the caption promises are preserved exactly:
  panel (a) red = full FDON + pure-MLP control, grey = four single removals;
  error bars = 1 sample s.d. across seeds (NOT SEM/CI);
  panel (b) all bars share one red and magnitude is encoded by length only;
  model name is "FDON" (internal codenames are not used in figure text).
* p-values are NOT encoded in the figure; they are reported in Section 4.11.

Inputs (frozen; 20 matched seeds 2025..2044 in every arm)
    results/w18_cg128_mt16.csv      full FDON            58,709 params
    results/ab_no_wrap.csv          - in/out FNN wrap     39,949 params
    results/ab_no_deeponet.csv      - DeepONet head       59,163 params
    results/ab_no_fastformer.csv    - Fastformer front    56,777 params
    results/ab_no_embed.csv         - delay embedding     58,709 params
    results/ab_puremlp.csv          full model -> MLP     58,692 params
    results/ablation_summary.csv    frozen summary (audit reference)

Run
    C:/Users/aluka/anaconda3/envs/s3gm/python.exe plot_ablation_en.py
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "results")

# (key, csv, parameter count). Full label is carried by the caption; the
# plotting order below is DESCENDING DELTA MSE with full FDON on top.
VARIANTS = [
    ("full",          "w18_cg128_mt16",   58709),
    ("no_wrap",       "ab_no_wrap",       39949),
    ("puremlp",       "ab_puremlp",       58692),
    ("no_fastformer", "ab_no_fastformer", 56777),
    ("no_deeponet",   "ab_no_deeponet",   59163),
    ("no_embed",      "ab_no_embed",      58709),
]

CAT = {
    "full":          "Full FDON",
    "no_wrap":       "\u2212 in/out FNN wrap",
    "puremlp":       "Pure MLP",
    "no_fastformer": "\u2212 Fastformer front end",
    "no_deeponet":   "\u2212 DeepONet head",
    "no_embed":      "\u2212 delay embedding",
}
SHORT = {
    "no_wrap":       "in/out FNN wrap",
    "puremlp":       "Pure MLP",
    "no_fastformer": "Fastformer front end",
    "no_deeponet":   "DeepONet head",
    "no_embed":      "delay embedding",
}

RED = "#c0392b"
GREY = "#7f8c8d"
GREY_TEXT = "#333333"

# Uniform 1.5x type scale (original script: 10 pt labels / 9 pt annotations).
FS_LABEL = 15.0     # axis labels, 10 -> 15
FS_TICK = 13.0      # tick numbers, 10 -> ~13 (kept below label size)
FS_CAT = 14.0       # category names, 10 -> 14
FS_ANNOT = 13.5     # value annotations, 9 -> 13.5


def load_arm(csv_name):
    """Return (sorted seeds, mse array, parameter count) from one frozen CSV."""
    path = os.path.join(OUT_DIR, csv_name + ".csv")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in rows]
    mses = np.array([float(r["mse"]) for r in rows], dtype=np.float64)
    params = {int(r["n_params"]) for r in rows}
    if len(params) != 1:
        raise ValueError("Inconsistent n_params inside %s" % path)
    return seeds, mses, params.pop()


def main():
    # ---- load frozen data and recompute everything ----
    arms = {}
    for key, csv_name, params in VARIANTS:
        seeds, mses, params_from_csv = load_arm(csv_name)
        if params_from_csv != params:
            raise ValueError("n_params mismatch for %s" % key)
        arms[key] = dict(seeds=seeds, mses=mses, params=params,
                         mean=mses.mean(), std=mses.std(ddof=1))

    base_seeds = arms["full"]["seeds"]
    for key, a in arms.items():
        if len(a["seeds"]) != 20 or a["seeds"] != base_seeds:
            raise ValueError("Seed set / sample size mismatch for %s" % key)

    full_mean = arms["full"]["mean"]
    for key, a in arms.items():
        a["delta"] = a["mean"] - full_mean

    # ---- audit: recomputed values must equal the frozen summary ----
    with open(os.path.join(OUT_DIR, "ablation_summary.csv"), newline="") as f:
        summary = {r["variant"]: r for r in csv.DictReader(f)}
    for key, a in arms.items():
        s = summary[key]
        checks = [
            ("mse_mean",  "%.4f" % a["mean"],  s["mse_mean"]),
            ("mse_std",   "%.4f" % a["std"],   s["mse_std"]),
            ("delta_mse", "%.4f" % a["delta"], s["delta_mse"]),
            ("n_params",  str(a["params"]),    s["n_params"]),
        ]
        for field, got, expected in checks:
            if got != expected:
                raise AssertionError(
                    "AUDIT FAIL %s.%s: recomputed %s != frozen %s -- no figure written"
                    % (key, field, got, expected))
    print("AUDIT OK: 6 arms x 4 fields match ablation_summary.csv (4 dp).")
    print("%-14s %8s %8s %9s %9s" % ("variant", "mean", "s.d.", "delta", "params"))
    for key, _, _ in VARIANTS:
        a = arms[key]
        print("%-14s %8.4f %8.4f %9.4f %9d"
              % (key, a["mean"], a["std"], a["delta"], a["params"]))

    # ---- figure ----
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.labelsize": FS_LABEL,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,       # embed TrueType -> editable vector text
        "ps.fonttype": 42,
    })

    keys = [v[0] for v in VARIANTS]
    ab_keys = [k for k in keys if k != "full"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 8.5),
                             gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Panel (a): absolute test MSE with 1-s.d. error bars.
    ax = axes[0]
    # ypos ascending: with invert_yaxis() below, index 0 lands at the TOP.
    ypos = np.arange(len(keys))
    means = [arms[k]["mean"] for k in keys]
    stds = [arms[k]["std"] for k in keys]
    cols = [RED if k in ("full", "puremlp") else GREY for k in keys]
    ax.barh(ypos, means, xerr=stds, color=cols, capsize=5,
            alpha=0.9, height=0.60)
    for y, k, m, s, p in zip(ypos, keys, means, stds,
                             [arms[k]["params"] for k in keys]):
        ax.text(m + s + 0.16, y, "%.2f \u00b1 %.2f\n%s params" % (m, s, format(p, ",")),
                va="center", ha="left", fontsize=FS_ANNOT,
                color=GREY_TEXT, linespacing=1.25)
    ax.set_yticks(ypos)
    ax.set_yticklabels([CAT[k] for k in keys], fontsize=FS_CAT)
    ax.set_xlabel("Test MSE (20-seed mean \u00b1 s.d.; error bars = 1 s.d.)",
                  fontsize=FS_LABEL)
    ax.set_xlim(0, max(means) + max(stds) + 2.6)
    ax.invert_yaxis()
    ax.grid(axis="x", ls="--", alpha=0.30)
    ax.set_axisbelow(True)

    # Panel (b): contribution Delta MSE, ordered by magnitude (descending).
    ax = axes[1]
    by = np.arange(len(ab_keys))
    deltas = [arms[k]["delta"] for k in ab_keys]
    ax.barh(by, deltas, color=RED, alpha=0.85, height=0.60)
    for y, d in zip(by, deltas):
        ax.text(d + 0.03, y, "+%.2f" % d, va="center", ha="left",
                fontsize=FS_ANNOT, color=GREY_TEXT)
    ax.set_yticks(by)
    ax.set_yticklabels([SHORT[k] for k in ab_keys], fontsize=FS_CAT)
    ax.axvline(0, color=GREY_TEXT, lw=1)
    ax.set_xlabel("\u0394MSE (increase after component removal)",
                  fontsize=FS_LABEL)
    ax.set_xlim(0, max(deltas) + 0.45)
    ax.grid(axis="x", ls="--", alpha=0.30)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

    fig.patch.set_facecolor("white")
    fig.tight_layout(pad=1.5, w_pad=2.6)
    fig.subplots_adjust(bottom=0.13)   # keep the long right-panel xlabel inside
    png = os.path.join(OUT_DIR, "ablation_bar_en.png")
    pdf = os.path.join(OUT_DIR, "ablation_bar_en.pdf")
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    print("Saved -> %s  (300 dpi)" % png)
    print("Saved -> %s  (vector)" % pdf)


if __name__ == "__main__":
    main()
