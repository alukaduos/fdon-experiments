# -*- coding: utf-8 -*-
"""Re-render the TWO panels of B3 (per-window NRMSE over first 3 rolls) as
standalone figures. Frozen numbers identical to plot_rollout3_nrmse.py;
each axes -> own figure, fonts x1.5, NO suptitle / subplot title / fig.text.

Outputs (figs/split/):
  mg_noisefree_rollout3_nrmse_a.{png,pdf}  (first 3 rolls, linear)
  mg_noisefree_rollout3_nrmse_b.{png,pdf}  (continued rolls, log)
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs", "split")
os.makedirs(OUT, exist_ok=True)

from split_common import setup_mpl, save_both, FS, RED, GREY, BLUE

LS_STEPS = 200
HORIZON = 588
LS_PER_WINDOW = HORIZON / LS_STEPS
N_WIN = np.arange(1, 7)
CUM_LS = N_WIN * LS_PER_WINDOW
NRMSE = np.array([0.060, 0.377, 1.128, 1.194, 2.181, 4.851])
NRMSE_3, CUM_3 = NRMSE[:3], CUM_LS[:3]
DIVERGENCE_LS = 20.58
ORANGE, DARKRED = "#ff8c00", "#8b0000"
LABEL_BOX = dict(fc="white", ec="none", alpha=0.82, pad=0.8)


def draw_thresholds(ax):
    for v, c, s in [(0.3, BLUE, "0.3"), (0.5, ORANGE, "0.5"),
                    (1.0, DARKRED, "1.0")]:
        ax.axhline(v, color=c, ls=(0, (5, 3)), lw=1.2, alpha=0.9)
        ax.text(0.988, v, s, transform=ax.get_yaxis_transform(),
                color=c, va="center", ha="right", fontsize=9.5 * FS,
                fontweight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))


def main():
    plt = setup_mpl()

    # ---- (A) first 3 rolls, linear ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.axvspan(CUM_3[0] - 0.9, CUM_3[1] + 0.9, color="#fff3b0", alpha=0.35, lw=0,
               label="pointwise usable (NRMSE < 0.5)")
    ax.plot(CUM_3, NRMSE_3, "o-", color=RED, lw=2.6, ms=10, zorder=4,
            label="per-window NRMSE")
    draw_thresholds(ax)
    for x, y in zip(CUM_3, NRMSE_3):
        # Above-1 points carry their value BELOW the marker, clear of the
        # upper-right explanatory annotation.
        dy = -19 if y > 1.0 else 14
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=11 * FS,
                    fontweight="bold", color=RED, bbox=LABEL_BOX)
    ax.annotate("x6.3", xy=((CUM_3[0] + CUM_3[1]) / 2, 0.22), fontsize=10 * FS,
                color="#444444", ha="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.6))
    ax.annotate("x3.0", xy=((CUM_3[1] + CUM_3[2]) / 2, 0.76), fontsize=10 * FS,
                color="#444444", ha="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.6))
    # Two short right-aligned lines: stay inside the right spine AND stay
    # clear of the upper-left legend and the 1.128 point label.
    ax.annotate("NRMSE > 1:\nworse than the mean",
                xy=(CUM_3[2], NRMSE_3[2]), xytext=(10.25, 1.40),
                fontsize=9.5 * FS, color=DARKRED, ha="right", va="top",
                bbox=LABEL_BOX,
                arrowprops=dict(arrowstyle="->", color=DARKRED, lw=1.0))
    ax.set_xlim(1.7, 10.4)
    ax.set_ylim(-0.06, 1.42)
    ax.set_xticks(CUM_3)
    ax.set_xticklabels([f"roll {i}\n{v:.2f} LS" for i, v in zip([1, 2, 3], CUM_3)])
    ax.set_ylabel("per-window NRMSE")
    ax.legend(loc="upper left", framealpha=0.92)
    fig.tight_layout()
    save_both(fig, OUT, "mg_noisefree_rollout3_nrmse_a")
    plt.close(fig)

    # ---- (B) continued rolls, log ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.axvspan(CUM_LS[0] - 0.9, CUM_LS[1] + 0.9, color="#fff3b0", alpha=0.35, lw=0)
    ax.axvspan(CUM_LS[0] - 0.9, CUM_LS[2] + 0.9, color="#FCEBEB", alpha=0.30, lw=0)
    ax.plot(CUM_LS[:3], NRMSE[:3], "o-", color=RED, lw=2.6, ms=9, zorder=4,
            label="first 3 rolls")
    ax.plot(CUM_LS[2:], NRMSE[2:], "o--", color=GREY, lw=1.9, ms=6, zorder=3,
            label="later rolls")
    draw_thresholds(ax)
    ax.set_yscale("log")
    for x, y in zip(CUM_LS[:3], NRMSE[:3]):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=10.5 * FS,
                    fontweight="bold", color=RED, bbox=LABEL_BOX)
    for x, y in zip(CUM_LS[3:], NRMSE[3:]):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9.5 * FS,
                    color="#666666", bbox=LABEL_BOX)
    ax.text(10.4, 6.4, f"divergence to NaN\nat {DIVERGENCE_LS:.1f} LS",
            fontsize=9.5 * FS, color="#555555", ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb", lw=0.7))
    ax.set_xlim(1.5, 19.4)
    ax.set_ylim(0.035, 9.0)
    ax.set_yticks([0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0])
    ax.set_yticklabels(["0.05", "0.1", "0.3", "0.5", "1", "2", "5"])
    ax.set_ylabel("per-window NRMSE (log)")
    ax.set_xlabel("cumulative Lyapunov scale (LS)")
    ax.legend(loc="lower right", framealpha=0.92)
    fig.tight_layout()
    save_both(fig, OUT, "mg_noisefree_rollout3_nrmse_b")
    plt.close(fig)


if __name__ == "__main__":
    main()
