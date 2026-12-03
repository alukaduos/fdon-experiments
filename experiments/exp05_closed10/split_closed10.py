# -*- coding: utf-8 -*-
"""Re-render every panel of the two closed10 integrated figures as a standalone
figure (fonts x1.5, NO suptitle / subplot title / fig.text). Reuses load_all()
and drawing atoms from plot_closed10_integrated.py verbatim so numbers are
identical; only the layout is one axes -> one figure. No pixel cropping.

Outputs (figs/split/):
  mg_noisefree_closed10roll_3models_attractor.{png,pdf}   (C1-A)
  mg_noisefree_closed10roll_3models_nrmse.{png,pdf}       (C1-B)
  mg_noisefree_closed10roll_3models_vpt.{png,pdf}         (C1-C)
  mg_noisefree_closed10roll_3models_offsupport.{png,pdf}  (C1-D)
  mg3ls_closed10_trajectories_early.{png,pdf}             (C2-A)
  mg3ls_closed10_trajectories_late.{png,pdf}              (C2-B)
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_closed10_integrated as src  # noqa: E402
from split_common import setup_mpl, save_both, FS

OUT = os.path.join(HERE, "figs", "split")
os.makedirs(OUT, exist_ok=True)

# C1 four panels: force one identical canvas so the paper tiles them cleanly.
# Reference = original nrmse panel output 2372 x 1292 px at 300 dpi.
# With bbox_inches='tight' removed, figsize*dpi maps exactly to that pixel size.
FIG_W, FIG_H = 2372 / 300, 1292 / 300
PANEL_SPECS = [
    "mg_noisefree_closed10roll_3models_attractor",
    "mg_noisefree_closed10roll_3models_nrmse",
    "mg_noisefree_closed10roll_3models_vpt",
    "mg_noisefree_closed10roll_3models_offsupport",
]


def save_panel(fig, stem):
    """Fixed-size, no bbox_inches='tight'; PNG + PDF both at the same size."""
    png = os.path.join(OUT, stem + ".png")
    pdf = os.path.join(OUT, stem + ".pdf")
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    print("saved panel:", png, "|", pdf)


def main():
    plt = setup_mpl()
    d = src.load_all()
    clouds = {n: src.embed(*d["pred"][n]) for n in src.ORDER}
    seq_t = np.concatenate([d["z1"]["tail_main"][0, 0], d["z1"]["truth"][0, 0]])
    orbit = np.stack([seq_t[src.LAG:], seq_t[:-src.LAG]], axis=1)[:1500]

    std = float(d["cur"]["std_signal"])
    err = d["z1"]["pred_main"] - d["z1"]["truth"]
    late = np.sqrt(np.mean(err[..., -4 * src.HORIZON:] ** 2, axis=-1)) / std
    med = float(np.median(late))
    i0, j0 = np.unravel_index(int(np.argmin(np.abs(late - med))), late.shape)
    on = {n: d["metric_key"][n][0][d["metric_key"][n][1]]["global_"]["on_2d"]
          for n in src.ORDER}

    # ---- C1-A: attractor + three clouds ----
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    src.draw_density(ax, d["z1"]["density"])
    ax.plot(orbit[:, 0], orbit[:, 1], color=src.TRUTH_BLUE, lw=0.4, alpha=0.30,
            zorder=2, label="one true orbit (1500 steps)")
    rng = np.random.default_rng(2025)
    for zi, name in enumerate(src.ORDER):
        E = clouds[name]
        E = E[np.isfinite(E).all(axis=1)]
        sub = E[rng.choice(len(E), 900, replace=False)]
        ax.scatter(sub[:, 0], sub[:, 1], s=6.5 * FS, c=[src.COL[name]], alpha=0.72,
                   linewidths=0, marker=src.MARK[name], rasterized=True,
                   zorder=3 + zi)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], color="#777777", lw=5, alpha=0.5,
               label="true attractor (log density)"),
        Line2D([], [], color=src.TRUTH_BLUE, lw=1.2, label="true orbit"),
    ] + [Line2D([], [], color=src.COL[n], lw=0, marker=src.MARK[n], ms=4.5 * FS,
                 label=n) for n in src.ORDER]
    ax.legend(handles=handles, frameon=True, framealpha=0.90,
              loc="lower left", fontsize=8 * FS, borderpad=0.35,
              labelspacing=0.28, handlelength=1.5)
    txt = "2D on-support: " + " / ".join(f"{on[n] * 100:.2f}%" for n in src.ORDER)
    ax.text(0.97, 0.03, txt, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8 * FS, color="#222222",
            bbox=dict(fc="white", ec="none", alpha=0.88, pad=2.5))
    ax.set_xlabel("x(t)")
    ax.set_ylabel("x(t-30)")
    fig.tight_layout()
    save_panel(fig, "mg_noisefree_closed10roll_3models_attractor")
    plt.close(fig)

    # ---- C1-B: stepwise NRMSE, three models ----
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    tt = np.arange(1, src.TOTAL + 1) / src.LS
    for n in src.ORDER:
        ax.plot(tt, d["mean_nrmse"][n], color=src.COL[n], lw=1.75, label=n, zorder=3)
    for eps in src.THRESHOLDS:
        ax.axhline(eps, color="#999999", lw=0.9, ls=(0, (4, 3)), alpha=0.75, zorder=1)
        ax.text(0.988, eps + 0.012, f"$\\varepsilon$={eps:g}",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=8.5 * FS, color="#555555",
                bbox=dict(fc="white", ec="none", alpha=0.78, pad=0.8))
    ax.set_xlabel("prediction time t / LS")
    ax.set_ylabel("mean NRMSE (16 test trajectories)")
    ax.set_xlim(0, src.TOTAL / src.LS)
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save_panel(fig, "mg_noisefree_closed10roll_3models_nrmse")
    plt.close(fig)

    # ---- C1-C: per-trajectory VPT ----
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    xs = np.arange(len(src.THRESHOLDS))
    w = 0.25
    for k, n in enumerate(src.ORDER):
        v = d["vpt_per"][n]
        mu, sd = v.mean(axis=1), v.std(axis=1, ddof=1)
        bars = ax.bar(xs + (k - 1) * w, mu, w, color=src.COL[n], label=n,
                      yerr=sd, capsize=2.5,
                      error_kw=dict(lw=0.9, ecolor="#444444"), zorder=3)
        for bar, m, s in zip(bars, mu, sd):
            ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.16,
                    f"{m:.2f}", ha="center", va="bottom", rotation=90,
                    fontsize=8 * FS, color="#333333")
    ax.axhline(src.TOTAL / src.LS, color="#666666", lw=1.0, ls=(0, (3, 3)),
               label="horizon 9.8 LS", zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{e:g}" for e in src.THRESHOLDS])
    ax.set_xlabel("NRMSE threshold $\\varepsilon$")
    ax.set_ylabel("per-trajectory VPT (LS)")
    ax.set_ylim(0, 10.6)
    ax.set_xlim(-0.55, 3.55)
    ax.legend(frameon=False, loc="upper left", ncol=1)
    fig.tight_layout()
    save_panel(fig, "mg_noisefree_closed10roll_3models_vpt")
    plt.close(fig)

    # ---- C1-D: off-support fraction, log ----
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    xr = np.arange(1, src.N_ROLLS + 1)
    for n in src.ORDER:
        mm, key = d["metric_key"][n]
        off = [(1 - p["on_2d"]) * 100 for p in mm[key]["per_roll"]]
        ax.plot(xr, np.maximum(off, 0.02), color=src.COL[n], lw=1.8,
                marker=src.MARK[n], ms=4.2 * FS, label=n, zorder=4)
    ctrls = d["m1"]["negative_controls"]
    sh = (1 - ctrls["time_shuffled_prediction"]["on_2d"]) * 100
    ga = (1 - ctrls["iid_gaussian_same_mean_std"]["on_2d"]) * 100
    ax.axhline(sh, color="#b15928", lw=1.2, ls=(0, (5, 2)), zorder=2)
    ax.axhline(ga, color="#6a3d9a", lw=1.2, ls=(0, (2, 2)), zorder=2)
    ax.set_xlim(0.6, 12.4)
    # Keep control labels INSIDE the axes: right-align to x=12.2 (< xlim 12.4)
    # so the longer "iid-Gaussian" text cannot spill past the right spine.
    ax.annotate(f"shuffled {sh:.0f}% off", xy=(10.0, sh),
                xytext=(12.15, sh * 0.55), fontsize=8 * FS, color="#b15928",
                va="center", ha="right",
                arrowprops=dict(arrowstyle="-", color="#b15928", lw=0.8))
    ax.annotate(f"iid-Gaussian {ga:.0f}% off", xy=(10.0, ga),
                xytext=(12.15, ga * 1.50), fontsize=8 * FS, color="#6a3d9a",
                va="center", ha="right",
                arrowprops=dict(arrowstyle="-", color="#6a3d9a", lw=0.8))
    ax.plot([1], [0.02], marker="v", color="#888888", ms=6 * FS, linestyle="",
            label="true test cloud (0% off, drawn at floor)", zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(0.02, 90)
    ax.set_xticks(xr)
    ax.set_xlabel("closed-loop roll index (1 roll = 0.98 LS)")
    ax.set_ylabel("OFF the true 2D support (%)  [log]")
    ax.legend(frameon=True, framealpha=0.92, loc="upper left", fontsize=8.5 * FS)
    fig.tight_layout()
    save_panel(fig, "mg_noisefree_closed10roll_3models_offsupport")
    plt.close(fig)

    # ---- C2-A / C2-B: representative trajectory, early / late ----
    windows = [(0, 2 * src.LS, "early", "mg3ls_closed10_trajectories_early"),
               (src.TOTAL - int(2.2 * src.LS), src.TOTAL, "late",
                "mg3ls_closed10_trajectories_late")]
    for lo, hi, tag, stem in windows:
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        t = np.arange(lo, hi) / src.LS
        ax.plot(t, d["z1"]["truth"][i0, j0, lo:hi], color=src.TRUTH_BLUE,
                lw=1.9, alpha=0.95, label="ground truth", zorder=2)
        for n in src.ORDER:
            _, p = d["pred"][n]
            ax.plot(t, p[i0, j0, lo:hi], color=src.COL[n], lw=1.15,
                    ls=src.DASH[n], alpha=0.90, label=n, zorder=3)
        ax.set_xlabel("prediction time t / LS")
        ax.set_ylabel("x(t)")
        ax.set_xlim(lo / src.LS, hi / src.LS)
        ax.legend(frameon=True, framealpha=0.92, loc="upper right", ncol=2)
        fig.tight_layout()
        save_both(fig, OUT, stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
