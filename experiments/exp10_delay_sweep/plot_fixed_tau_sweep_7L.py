# -*- coding: utf-8 -*-
"""Fig. C3 for the SEVEN-window-length fixed-tau sweep (Sec. 4.6.3 update).

Reads a frozen CSV (default: lorenz_fixed_tau_sweep_7L.csv; --csv allows a
dry-run against the old 5L file) and produces THREE standalone single-axes
figures with NEW file names, never overwriting the 5L C3a/b/c outputs:

  lorenz_noisy10_c3a_nrmse_by_tau_7L.{png,pdf}
  lorenz_noisy10_c3b_gain_boxplot_7L.{png,pdf}
  lorenz_noisy10_c3c_bestgain_7L.{png,pdf}

C3b is a grouped box plot of paired per-seed gains
  Delta_i(L,tau) = NRMSE(L,tau=1,seed_i) - NRMSE(L,tau,seed_i)
with 10 boxes of n=10 per feasible (L,tau); tau=1 (baseline) is NOT plotted.
No error-bar curves, no violin plots (n=10 would give spurious modes).

Usage:
  # dry-run on the old frozen 5L CSV -- no files written
  python plot_fixed_tau_sweep_7L.py --csv .../lorenz_fixed_tau_sweep.csv --dry-run
  # formal run once the 7L CSV has all 290 rows
  python plot_fixed_tau_sweep_7L.py

Font policy: every font size (rcParams AND explicit labelsize/fontsize) is
scaled by FS=3.375 = 1.5 (paper spec vs original figures) x 1.5 (extra
enlargement because the three C3 panels are composed side-by-side into one
long figure in the manuscript) x 1.5 (2026-11-27 request: another 50% larger
so the composed panels remain legible at the final LaTeX size).

Canvas policy: all three panels share one FIG_W x FIG_H and are saved WITHOUT
bbox_inches='tight', so identical 0.33\textwidth placements in LaTeX give
exactly equal displayed sizes.
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "lorenz_fixed_tau_sweep_7L.csv")
DEFAULT_OUT = os.path.join(HERE, "figs")

OLD_FS = 1.5
# Factor 1: paper spec vs original figures (1.5x).
# Factor 2: the three C3 panels are composed SIDE-BY-SIDE in the manuscript
#           and shrink at final LaTeX width (1.5x).
# Factor 3: 2026-11-27 request, another 50% larger for legibility (1.5x).
FS = OLD_FS * 1.5 * 1.5

# One fixed canvas for a/b/c. bbox_inches='tight' is deliberately NOT used:
# it made the three outputs drift to 13.46x7.93 / 15.45x8.45 / 15.43x9.46 in
# at 300 dpi, so equal 0.33\textwidth placements produced unequal heights.
FIG_W, FIG_H = 16.0, 11.0
LS_STEPS = 1.0 / (0.9056 * 0.03)
TAUS_ALL = [1, 2, 3, 5, 8, 12]
TAUS_BOX = [2, 3, 5, 8, 12]
SEEDS_EXPECTED = list(range(2025, 2035))
LS_EXPECTED_7L = [24, 36, 60, 72, 96, 120, 144]

STEMS = {
    "a": "lorenz_noisy10_c3a_nrmse_by_tau_7L",
    "b": "lorenz_noisy10_c3b_gain_boxplot_7L",
    "c": "lorenz_noisy10_c3c_bestgain_7L",
}


def F(pt):
    """Explicit font-size helper -- all in-figure text goes through here."""
    return pt * FS


def setup_mpl():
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
        "hatch.linewidth": 1.2,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"L": int(r["L"]), "tau": int(r["tau"]),
                         "seed": int(r["seed"]), "nrmse": float(r["nrmse"])})
    return rows


def aggregate(rows, expect_7l):
    Ls = sorted({r["L"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    if expect_7l:
        assert Ls == LS_EXPECTED_7L, f"7L formal run expects {LS_EXPECTED_7L}, got {Ls}"
        assert seeds == SEEDS_EXPECTED, f"expect seeds {SEEDS_EXPECTED}, got {seeds}"
        assert len(rows) == 290, f"expect 290 rows, got {len(rows)}"
    assert seeds == SEEDS_EXPECTED, f"expect 10 seeds 2025-2034, got {seeds}"

    val = {(r["L"], r["tau"], r["seed"]): r["nrmse"] for r in rows}
    assert len(val) == len(rows), "duplicate (L,tau,seed) keys in CSV"
    feas = {L: sorted({t for (l, t, s) in val if l == L}) for L in Ls}

    nrmse_mu, nrmse_sd = {}, {}
    delta_i, delta_mu, delta_sd, delta_p = {}, {}, {}, {}
    for L in Ls:
        for t in feas[L]:
            v = np.array([val[(L, t, s)] for s in seeds])
            assert v.size == 10
            nrmse_mu[(L, t)], nrmse_sd[(L, t)] = v.mean(), v.std(ddof=1)
            if t != 1:
                a = np.array([val[(L, 1, s)] for s in seeds])
                d = a - v                      # paired, SAME seed
                delta_i[(L, t)] = d
                delta_mu[(L, t)] = d.mean()
                delta_sd[(L, t)] = d.std(ddof=1)
                delta_p[(L, t)] = stats.ttest_rel(a, v).pvalue
    # formal-quality gate: every (L,tau) cell must have all 10 seeds
    n_cells = sum(len([t for t in ts if t != 1]) for ts in feas.values())
    assert len(delta_i) == n_cells and all(len(v) == 10 for v in delta_i.values())
    return {"Ls": Ls, "seeds": seeds, "val": val, "feas": feas,
            "nrmse_mu": nrmse_mu, "nrmse_sd": nrmse_sd,
            "delta_i": delta_i, "delta_mu": delta_mu,
            "delta_sd": delta_sd, "delta_p": delta_p}


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "n.s."


NO_GAIN_LEGEND = "\u2014 no gain (untested)"


def gain_sig(D, L, t):
    """Audit semantics: non-positive best Delta => no paired test was done.
    Marked with an em dash, matching the frozen audit table's '-' column;
    'n.s.' is reserved for a genuinely performed test with p >= 0.05."""
    return "\u2014" if D["delta_mu"][(L, t)] <= 0 else stars(D["delta_p"][(L, t)])


def best_tau_per_L(D):
    return {L: max((t for t in D["feas"][L] if t != 1),
                   key=lambda t: D["delta_mu"][(L, t)]) for L in D["Ls"]}


def legend_inside(ax, handles=None, loc="lower right", ncol=1, fs_pt=8):
    """Legend inside the axes, lower-left or lower-right, semi-transparent.
    Slightly reduced font / multi-column layout keeps it off the data."""
    kw = dict(loc=loc, ncol=ncol, fontsize=F(fs_pt), framealpha=0.75,
              handlelength=2.3, borderpad=0.55, labelspacing=0.5,
              columnspacing=1.2)
    if handles is not None:
        kw["handles"] = handles
    ax.legend(**kw)


def build_c3a(D):
    """NRMSE vs tau; one line per window length, with tau feasibility cuts."""
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    # High-contrast, colour-blind-friendly discrete palette (Okabe-Ito).
    # A sequential colormap (viridis) made adjacent window lengths hard to
    # distinguish; colour + marker + linestyle now give three redundant cues.
    colors = ["#0072B2", "#E69F00", "#009E73", "#D55E00",
              "#CC79A7", "#56B4E9", "#000000"]
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    lstyles = ["-", "--", "-.", ":",
               (0, (3, 1, 1, 1)), (0, (5, 2, 1, 2)), (0, (1, 1))]
    xpos = {t: i for i, t in enumerate(TAUS_ALL)}
    for i, L in enumerate(D["Ls"]):
        ts = D["feas"][L]
        ax.errorbar([xpos[t] for t in ts], [D["nrmse_mu"][(L, t)] for t in ts],
                    yerr=[D["nrmse_sd"][(L, t)] for t in ts],
                    color=colors[i], marker=markers[i % len(markers)],
                    ls=lstyles[i % len(lstyles)], lw=2.0, ms=10.4,
                    capsize=4,
                    label=f"L={L}")
    ax.set_xticks(range(len(TAUS_ALL)))
    ax.set_xticklabels([str(t) for t in TAUS_ALL])
    ax.set_xlabel(r"delay $\tau$ (steps)")
    ax.set_ylabel("open-loop NRMSE")
    legend_inside(ax, loc="upper left", ncol=2, fs_pt=7.5)
    fig.tight_layout()
    return STEMS["a"], fig


def build_c3b(D):
    """Grouped box plot of paired per-seed gains; stars only at best-L box."""
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))  # 7 L x 5 tau groups + larger fonts
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    hatches = ["", "//", "\\\\", "..", "xx"]
    markers = ["o", "s", "^", "D", "v"]
    lstyles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    step = 0.17
    handles = []
    ax.axhline(0.0, color="k", lw=1.1, ls="--", zorder=1)
    for g, L in enumerate(D["Ls"]):
        best_t, best_x, best_y = None, None, -np.inf
        for i, t in enumerate(TAUS_BOX):
            if t not in D["feas"][L]:
                continue
            x = g + (i - 2) * step
            bp = ax.boxplot([D["delta_i"][(L, t)]], positions=[x],
                            widths=step * 0.72, patch_artist=True,
                            manage_ticks=False, showfliers=True, zorder=3)
            bp["boxes"][0].set(facecolor=colors[i], edgecolor=colors[i],
                               linewidth=1.5, linestyle=lstyles[i],
                               hatch=hatches[i], alpha=0.9)
            for key in ("whiskers", "caps"):
                for item in bp[key]:
                    item.set_color(colors[i])
                    item.set_linewidth(1.4)
                    item.set_linestyle(lstyles[i])
            med = bp["medians"][0]
            med.set_color("black")
            med.set_linewidth(2.0)
            med.set_linestyle(lstyles[i])
            med.set_marker(markers[i])
            med.set_markersize(5)
            for fl in bp["fliers"]:
                fl.set(marker="o", markerfacecolor="none",
                       markeredgecolor=colors[i], markersize=5)
            if D["delta_mu"][(L, t)] > (D["delta_mu"][(L, best_t)]
                                        if best_t is not None else -np.inf):
                best_t, best_x = t, x
            hi = max(D["delta_i"][(L, t)])
            best_y = max(best_y, hi)
        if best_t is not None:
            ax.annotate(gain_sig(D, L, best_t),
                        (best_x, best_y + 0.0015),
                        ha="center", va="bottom",
                        fontsize=F(9), color="black", zorder=5)
    for i, t in enumerate(TAUS_BOX):
        handles.append(Patch(facecolor=colors[i], edgecolor=colors[i],
                             hatch=hatches[i], linestyle=lstyles[i],
                             label=rf"$\tau={t}$"))
    handles.append(Line2D([0], [0], color="black", lw=1.6,
                          label=NO_GAIN_LEGEND))
    ax.set_xticks(range(len(D["Ls"])))
    ax.set_xticklabels([str(L) for L in D["Ls"]])
    ax.set_xlim(-0.5, len(D["Ls"]) + 0.6)  # room for the last-group annotation
    ax.set_xlabel("window length L (steps)")
    ax.set_ylabel(r"$\Delta$ = NRMSE($\tau$=1) $-$ NRMSE($\tau$)")
    ax.margins(y=0.16)
    legend_inside(ax, handles=handles, loc="lower left", ncol=2, fs_pt=7.5)
    fig.tight_layout()
    return STEMS["b"], fig


def build_c3c(D):
    """Best per-L gain bars + AMI-anchored tau=5 diamonds, no collisions."""
    best = best_tau_per_L(D)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))  # room for two-line labels + larger fonts
    # evenly spaced category axis: the seven L values are NOT uniformly spaced
    # (24,36,60,72,96,120,144), so a numeric axis crowds the low-L tick labels
    xp = np.arange(len(D["Ls"]), dtype=float)
    lls = np.array([L / LS_STEPS for L in D["Ls"]])
    x_of = {L: xp[i] for i, L in enumerate(D["Ls"])}
    width = 0.52
    mu_best = [D["delta_mu"][(L, best[L])] for L in D["Ls"]]
    sd_best = [D["delta_sd"][(L, best[L])] for L in D["Ls"]]
    span = max(mu_best) - min(mu_best)
    off = 0.010 * max(span, 1e-6) + 0.0006
    hatches = ["", "//", "\\\\", "..", "xx"]
    ax.axhline(0.0, color="k", lw=1.1, ls="--", zorder=1)
    y_lo, y_hi = [], []
    for i, L in enumerate(D["Ls"]):
        t = best[L]
        k = TAUS_BOX.index(t)
        m, s = D["delta_mu"][(L, t)], D["delta_sd"][(L, t)]
        ax.bar(x_of[L], m, width=width, yerr=s, capsize=4, color="#4c72b0",
               edgecolor="black", linewidth=0.8, hatch=hatches[k],
               alpha=0.88, zorder=2)
        lab = rf"$\tau^*$={t}" + "\n" + gain_sig(D, L, t)
        stagger = 0.030 if i % 2 else 0.0
        if m >= 0:
            y = m + s + off + stagger
            ax.annotate(lab, (x_of[L], y), ha="center", va="bottom",
                        fontsize=F(9))
            y_hi.append(y + 0.032)
        else:
            # negative bars are often adjacent (e.g. L=96,120,144); stagger
            # their two-line labels to clearly different heights
            y = m - s - off - (0.055 if i % 2 else 0.0)
            ax.annotate(lab, (x_of[L] - 0.05, y), ha="right", va="top",
                        fontsize=F(9))
            y_lo.append(y - 0.032)
    dodge = 0.42
    L5 = [L for L in D["Ls"] if 5 in D["feas"][L]]
    mu5 = [D["delta_mu"][(L, 5)] for L in L5]
    sd5 = [D["delta_sd"][(L, 5)] for L in L5]
    for L, m in zip(L5, mu5):
        ax.plot([x_of[L] + width / 2, x_of[L] + dodge - 0.06], [m, m],
                ls=":", lw=1.0, color="#c44e52", alpha=0.8, zorder=2)
    ax.errorbar([x_of[L] + dodge for L in L5], mu5, yerr=sd5, fmt="D",
                color="#c44e52", ms=9, capsize=4, lw=0, elinewidth=1.6,
                mew=1.3, label=r"$\tau$=5 (AMI first minimum)", zorder=4)
    for L, m, s in zip(L5, mu5, sd5):
        y = m - s - off
        ax.annotate(stars(D["delta_p"][(L, 5)]), (x_of[L] + dodge, y),
                    ha="center", va="top", fontsize=F(9), color="#c44e52")
        y_lo.append(y - 0.030)
        y_hi.append(m + s)
    handles = [Patch(facecolor="#4c72b0", edgecolor="black",
                     label="best $\\tau$ per L (post hoc)"),
               Line2D([0], [0], marker="D", color="none",
                      markerfacecolor="#c44e52", markeredgecolor="#c44e52",
                      markersize=8, label=r"$\tau$=5 (AMI first minimum)"),
               Line2D([0], [0], color="black", lw=1.6,
                      label=NO_GAIN_LEGEND)]
    ax.set_xlabel("window length L (steps)")
    ax.set_ylabel(r"$\Delta$ = NRMSE($\tau$=1) $-$ NRMSE($\tau^*$)")
    ax.set_xticks(xp)
    # seven L values at FS=1.5 need rotated labels on this width
    ax.set_xticklabels([str(L) for L in D["Ls"]], rotation=45,
                       ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.75, len(D["Ls"]) - 1 + dodge + 0.75)
    sec = ax.secondary_xaxis(
        "top", functions=(lambda x: np.interp(x, xp, lls),
                          lambda v: np.interp(v, lls, xp)))
    sec.set_xlabel("L / LS")
    sec.set_xticks(lls)  # secondary-axis ticks live in L/LS units, not category indices
    sec.set_xticklabels([f"{v:.2f}" for v in lls], rotation=90,
                        ha="center", va="bottom", rotation_mode="anchor")
    pad = max(0.08 * max(span, 1e-6), 0.002)
    ax.set_ylim(min(y_lo) - pad, max(y_hi) + pad)
    legend_inside(ax, handles=handles, loc="lower left", ncol=1, fs_pt=8)
    fig.tight_layout()
    return STEMS["c"], fig


def print_audit(D, dry_run):
    print(f"rows={len(D['val'])} L={D['Ls']} seeds={D['seeds']}")
    print("feasible tau per L:", {L: D["feas"][L] for L in D["Ls"]})
    print("=== paired Delta_i mean +/- sd (ddof=1), paired t (df=9) ===")
    for L in D["Ls"]:
        ts = [t for t in D["feas"][L] if t != 1]
        print(f"L={L:3d}: " + " | ".join(
            f"t={t}:{D['delta_mu'][(L, t)]:+.5f}+/-{D['delta_sd'][(L, t)]:.5f}"
            f"[{stars(D['delta_p'][(L, t)])}]" for t in ts))
    best = best_tau_per_L(D)
    print("=== best tau per L (starred in C3b and C3c) ===")
    for L in D["Ls"]:
        t = best[L]
        print(f"L={L:3d}: tau*={t:2d} Delta={D['delta_mu'][(L, t)]:+.5f} "
              f"{gain_sig(D, L, t)}")
    # explicit re-derivation of Delta_i from the raw dictionary (self-check)
    for L in D["Ls"]:
        for t in D["feas"][L]:
            if t == 1:
                continue
            recheck = np.array([D["val"][(L, 1, s)] - D["val"][(L, t, s)]
                                for s in D["seeds"]])
            assert np.array_equal(recheck, D["delta_i"][(L, t)])
    print("Delta_i paired-by-seed self-check: PASS "
          f"({sum(1 for L in D['Ls'] for t in D['feas'][L] if t != 1)} cells)")
    if dry_run:
        print("DRY-RUN: all three figures built in memory; NO files written.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV, help="frozen sweep CSV (read-only)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT, help="output directory")
    ap.add_argument("--dry-run", action="store_true",
                    help="build figures in memory, write nothing")
    ap.add_argument("--allow-legacy-csv", action="store_true",
                    help="TEMP layout verification only: render a legacy CSV "
                         "to --out-dir without the 290-row 7L gate")
    ap.add_argument("--only", choices=["a", "b", "c"], default="",
                    help="rebuild only one panel (a/b/c); default rebuilds all")
    args = ap.parse_args()

    setup_mpl()
    print(f"font scale: FS={FS} (x1.5 paper spec x1.5 side-by-side x1.5 legibility)")
    print(f"fixed canvas: {FIG_W} x {FIG_H} in; savefig WITHOUT bbox_inches='tight'")
    if args.allow_legacy_csv:
        print("WARNING: --allow-legacy-csv set; this is NOT a formal 7L run.")
    D = aggregate(load_rows(args.csv),
                  expect_7l=not (args.dry_run or args.allow_legacy_csv))
    print_audit(D, args.dry_run)
    builders = {"a": build_c3a, "b": build_c3b, "c": build_c3c}
    wanted = [args.only] if args.only else ["a", "b", "c"]
    figures = [builders[k](D) for k in wanted]   # each builder returns (stem, fig)
    for stem, fig in figures:
        fig.canvas.draw()          # catch layout / text errors before saving
        if args.dry_run:
            plt.close(fig)
            print(f"dry-run built: {stem} (not saved)")
        else:
            os.makedirs(args.out_dir, exist_ok=True)
            png = os.path.join(args.out_dir, stem + ".png")
            pdf = os.path.join(args.out_dir, stem + ".pdf")
            fig.savefig(png, dpi=300, facecolor="white")
            fig.savefig(pdf, facecolor="white")
            plt.close(fig)
            print("saved:", png)
            print("saved:", pdf)


if __name__ == "__main__":
    main()
