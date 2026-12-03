"""
Visualize how the per-window NRMSE changes over the first three closed-loop
rollout windows of the MG 3-LS FDON model.

NO retraining and NO re-evaluation here. All numbers are the FINAL results
already obtained in this project:

  run        : mg3ls_full, seed 20261101
  sample     : zero-shot trajectory 44 (unseen IC), origin = 3000
  window     : lookback = horizon = 588 steps = 2.94 LS  (LS = 200 steps)
  metric     : per-window RMSE / global std of the test trajectory

Sources of the frozen numbers:
  plot_one_sample.py                         -> per-window rollout NRMSE
  explain_rollout.py                         -> nrmse_iter (identical values)
  results/eval_mg3ls_full_20261101.json     -> open-loop NRMSE, divergence LS
  results/fair_embed_contrib.json           -> pooled 3-window NRMSE

All figure text is English (Latin glyphs only) so it renders everywhere.
Outputs: figs/mg_noisefree_rollout3_nrmse.png / .pdf
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figs")
os.makedirs(FIGDIR, exist_ok=True)

# ---------------- frozen results (no computation against the model) ----------------
LS_STEPS = 200
HORIZON = 588
LS_PER_WINDOW = HORIZON / LS_STEPS                    # 2.94
N_WIN = np.arange(1, 7)
CUM_LS = N_WIN * LS_PER_WINDOW                        # 2.94 ... 17.64
NRMSE = np.array([0.060, 0.377, 1.128, 1.194, 2.181, 4.851])
NRMSE_3 = NRMSE[:3]
CUM_3 = CUM_LS[:3]

OPEN_LOOP_NRMSE = 0.0774                              # test-set mean, teacher forced
POOLED_3WIN_NRMSE = 0.6928                            # 1764 steps pooled, same run
POOLED_3WIN_NOEMBED = 0.3631
DIVERGENCE_LS = 20.58

RED = "#d62728"
GREY = "#999999"
BLUE = "#1e90ff"
ORANGE = "#ff8c00"
DARKRED = "#8b0000"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.unicode_minus": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linewidth": 0.7,
    "figure.dpi": 130,
    "savefig.dpi": 300,
})

LABEL_BOX = dict(fc="white", ec="none", alpha=0.82, pad=0.8)


def draw_thresholds(ax):
    """Threshold lines, with labels INSIDE the axes (no clipping at the edge)."""
    for v, c, s in [(0.3, BLUE, "0.3"), (0.5, ORANGE, "0.5"),
                    (1.0, DARKRED, "1.0")]:
        ax.axhline(v, color=c, ls=(0, (5, 3)), lw=1.2, alpha=0.9)
        ax.text(0.988, v, s, transform=ax.get_yaxis_transform(),
                color=c, va="center", ha="right", fontsize=9.5,
                fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.85,
                                             pad=1.0))


fig = plt.figure(figsize=(13.4, 6.4))
gs = GridSpec(1, 2, width_ratios=[1.0, 1.12], wspace=0.30,
              left=0.075, right=0.955, top=0.845, bottom=0.265)

fig.suptitle("MG 3-LS FDON: closed-loop rollout, per-window NRMSE over the first 3 rolls",
             fontsize=14, fontweight="bold", x=0.5, y=0.965)

# ------------------------------------------------------------------ (A) linear
axA = fig.add_subplot(gs[0, 0])
axA.set_title("(A) First 3 rolls, linear scale", fontsize=12, fontweight="bold")

axA.axvspan(CUM_3[0] - 0.9, CUM_3[1] + 0.9, color="#fff3b0", alpha=0.35, lw=0,
            label="pointwise usable (NRMSE < 0.5)")
axA.plot(CUM_3, NRMSE_3, "o-", color=RED, lw=2.6, ms=10, zorder=4,
         label="per-window NRMSE")
draw_thresholds(axA)

for x, y in zip(CUM_3, NRMSE_3):
    axA.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                 xytext=(0, 14), ha="center", fontsize=11,
                 fontweight="bold", color=RED, bbox=LABEL_BOX)

axA.annotate("x6.3", xy=((CUM_3[0] + CUM_3[1]) / 2, 0.22), fontsize=10,
             color="#444444", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.6))
axA.annotate("x3.0", xy=((CUM_3[1] + CUM_3[2]) / 2, 0.76), fontsize=10,
             color="#444444", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.6))

axA.annotate("NRMSE > 1: worse than the mean",
             xy=(CUM_3[2], NRMSE_3[2]), xytext=(CUM_3[2] - 0.1, 1.27),
             fontsize=9.5, color=DARKRED, ha="center", bbox=LABEL_BOX,
             arrowprops=dict(arrowstyle="->", color=DARKRED, lw=1.0))

axA.set_xlim(1.7, 10.4)
axA.set_ylim(-0.06, 1.42)
axA.set_xticks(CUM_3)
axA.set_xticklabels([f"roll {i}\n{v:.2f} LS" for i, v in zip([1, 2, 3], CUM_3)])
axA.set_ylabel("per-window NRMSE")
axA.legend(fontsize=9, loc="upper left", framealpha=0.92)

# ------------------------------------------------------------------ (B) log
axB = fig.add_subplot(gs[0, 1])
axB.set_title("(B) Continued rolls, log scale", fontsize=12, fontweight="bold")

axB.axvspan(CUM_LS[0] - 0.9, CUM_LS[1] + 0.9, color="#fff3b0", alpha=0.35, lw=0)
axB.axvspan(CUM_LS[0] - 0.9, CUM_LS[2] + 0.9, color="#FCEBEB", alpha=0.30, lw=0)
axB.plot(CUM_LS[:3], NRMSE[:3], "o-", color=RED, lw=2.6, ms=9, zorder=4,
         label="first 3 rolls")
axB.plot(CUM_LS[2:], NRMSE[2:], "o--", color=GREY, lw=1.9, ms=6, zorder=3,
         label="later rolls")
draw_thresholds(axB)
axB.set_yscale("log")

for x, y in zip(CUM_LS[:3], NRMSE[:3]):
    axB.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                 xytext=(0, 10), ha="center", fontsize=10.5,
                 fontweight="bold", color=RED, bbox=LABEL_BOX)
for x, y in zip(CUM_LS[3:], NRMSE[3:]):
    axB.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                 xytext=(0, 9), ha="center", fontsize=9.5,
                 color="#666666", bbox=LABEL_BOX)

axB.text(10.4, 6.4, f"divergence to NaN\nat {DIVERGENCE_LS:.1f} LS",
         fontsize=9.5, color="#555555", ha="left", va="top",
         bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb", lw=0.7))

axB.set_xlim(1.5, 19.4)
axB.set_ylim(0.035, 9.0)
axB.set_yticks([0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0])
axB.set_yticklabels(["0.05", "0.1", "0.3", "0.5", "1", "2", "5"])
axB.set_ylabel("per-window NRMSE (log)")
axB.set_xlabel("cumulative Lyapunov scale (LS)")
axB.legend(fontsize=9, loc="lower right", framealpha=0.92)

fig.text(0.5, 0.145,
         "1 roll = 588 steps = 2.94 LS   |   "
         "NRMSE = RMSE / global std of the test trajectory   |   "
         "single seed 20261101, zero-shot traj 44, origin 3000",
         ha="center", fontsize=10, color="#333333")
fig.text(0.5, 0.095,
         f"Open-loop (teacher-forced) NRMSE = {OPEN_LOOP_NRMSE:.4f}   |   "
         f"3-window pooled NRMSE = {POOLED_3WIN_NRMSE:.4f} "
         f"(no-embed {POOLED_3WIN_NOEMBED:.4f})",
         ha="center", fontsize=10, color="#555555")
fig.text(0.5, 0.052,
         "Roll 1 uses the true input window; rolls 2-3 feed predictions back "
         "(only 2 genuine feedback steps within the first 3 rolls).",
         ha="center", fontsize=10, color="#555555")

png = os.path.join(FIGDIR, "mg_noisefree_rollout3_nrmse.png")
pdf = os.path.join(FIGDIR, "mg_noisefree_rollout3_nrmse.pdf")
fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("saved:", png)
print("saved:", pdf)
print("first 3 rolls:", list(zip(np.round(CUM_3, 2), NRMSE_3)))
print("growth: x%.1f, x%.1f, total x%.1f" %
      (NRMSE_3[1] / NRMSE_3[0], NRMSE_3[2] / NRMSE_3[1],
       NRMSE_3[2] / NRMSE_3[0]))
