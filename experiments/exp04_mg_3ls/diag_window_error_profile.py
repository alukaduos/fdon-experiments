"""
Diagnostic only: split the reported first-roll NRMSE (0.060) into a
within-window error profile.

NO retraining, NO new experiment. We load the FINAL mg3ls_full checkpoint,
run ONE forward pass on the SAME zero-shot sample used everywhere else
(traj 44, origin 3000), and decompose the existing number in time.

Outputs: figs/mg_noisefree_w1_error_profile.png / .pdf  (all English)
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# artefacts archived under old2/old (copy of case4_ablation/mg-abla)
sys.path.insert(0, os.path.join(HERE, "old2", "old"))
from mg_model import FDONMG  # noqa: E402

DATA = os.path.join(HERE, "old2", "old", "data", "mg_data.npz")
RESULTS = os.path.join(HERE, "old2", "old", "results")
FIGDIR = os.path.join(HERE, "figs")
os.makedirs(FIGDIR, exist_ok=True)

NAME, SEED = "mg3ls_full", 20261101
ORIGIN = 3000
LS_STEPS = 200
LAMBDA = 0.005

d = np.load(DATA, allow_pickle=True)
meta = json.loads(str(d["meta"]))
trajs = d["trajs"]
n_train, n_val = int(meta["n_train"]), int(meta["n_val"])
LS = int(meta["LS"])
k0 = n_train + n_val

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ck = torch.load(os.path.join(RESULTS, f"{NAME}_seed{SEED}.pt"),
                map_location=device, weights_only=False)
cfg = ck["cfg"]
model = FDONMG(lookback=cfg["lookback"], horizon=int(cfg["horizon"]), m=cfg["d"],
               n_token=cfg["n_token"], tau_init=cfg["tau_init"],
               learn_tau=cfg["learn_tau"], branch_hidden=cfg["branch_hidden"],
               trunk_hidden=cfg["trunk_hidden"], fast_opt=True,
               no_embed=cfg["no_embed"], no_fastformer=cfg["no_fastformer"],
               trunk_norm=True).to(device)
model.load_state_dict(ck["state"])
model.eval()
horizon, lookback = int(cfg["horizon"]), int(cfg["lookback"])
x_loc = torch.arange(horizon, dtype=torch.float32, device=device).unsqueeze(1)

std = float(np.std(trajs[k0]))
inp = trajs[k0, ORIGIN:ORIGIN + lookback]
truth = trajs[k0, ORIGIN + lookback: ORIGIN + lookback + horizon]
X = torch.from_numpy(inp).float().to(device).unsqueeze(0)
with torch.no_grad():
    pred = model(X, x_loc)[0].cpu().numpy()

err = (pred - truth) / std                     # normalized pointwise error
abs_err = np.abs(err)
nrmse_full = float(np.sqrt(np.mean(err ** 2)))
cum_nrmse = np.sqrt(np.cumsum(err ** 2) / np.arange(1, horizon + 1))

# rolling RMSE (20-step window) to show the local error level
W = 20
roll_rmse = np.array([np.sqrt(np.mean(err[max(0, i - W + 1):i + 1] ** 2))
                      for i in range(horizon)])

# 6 equal segments
NSEG = 6
seg_edges = np.linspace(0, horizon, NSEG + 1).astype(int)
seg_rmse = np.array([np.sqrt(np.mean(err[a:b] ** 2))
                     for a, b in zip(seg_edges[:-1], seg_edges[1:])])

last1 = abs_err[-1]
last10 = float(np.sqrt(np.mean(err[-10:] ** 2)))
last50 = float(np.sqrt(np.mean(err[-50:] ** 2)))
first50 = float(np.sqrt(np.mean(err[:50] ** 2)))

print("=" * 70)
print(f"sample: traj {k0} (zero-shot), origin {ORIGIN}, horizon {horizon} steps = {horizon/LS:.2f} LS")
print(f"global std of test trajectory      = {std:.5f}")
print(f"full-window NRMSE (the 0.060)     = {nrmse_full:.4f}")
print("-" * 70)
print("cumulative NRMSE(h) (RMSE over the first h steps):")
for h in [50, 100, 196, 294, 400, 500, 588]:
    print(f"   h={h:>3} ({h/LS:.2f} LS): {cum_nrmse[h-1]:.4f}")
print("-" * 70)
print("per-segment RMSE (6 equal segments of 98 steps each):")
for i, v in enumerate(seg_rmse):
    print(f"   seg {i+1}: steps {seg_edges[i]:>3}-{seg_edges[i+1]:>3} "
          f"({seg_edges[i]/LS:.2f}-{seg_edges[i+1]/LS:.2f} LS): {v:.4f}")
print(f"   last/first segment ratio = {seg_rmse[-1]/seg_rmse[0]:.2f}x")
print("-" * 70)
print(f"first-50-step RMSE  = {first50:.4f}")
print(f"last-50-step  RMSE  = {last50:.4f}   (ratio {last50/first50:.2f}x)")
print(f"last-10-step  RMSE  = {last10:.4f}")
print(f"|error| at final step = {last1:.4f}")
print(f"max |error| in window = {abs_err.max():.4f}  at step {int(abs_err.argmax())}")
print(f"final-step / full-window = {last1/nrmse_full:.2f}x")
print(f"last-50 / full-window    = {last50/nrmse_full:.2f}x")
print("-" * 70)
print(f"ideal Lyapunov envelope e^(lambda*H) = {np.exp(LAMBDA*horizon):.1f}x "
      f"(lambda={LAMBDA}/step, H={horizon})")
print("=" * 70)

RED = "#d62728"
BLUE = "#1e90ff"
GREY = "#888888"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.unicode_minus": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "figure.dpi": 130,
    "savefig.dpi": 300,
})

fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.4, 6.6))
fig.subplots_adjust(left=0.075, right=0.965, top=0.79, bottom=0.30, wspace=0.28)
fig.suptitle("Where does the 0.060 come from? Within-window error profile of roll 1",
             fontsize=14, fontweight="bold", y=0.965)

t_ls = np.arange(1, horizon + 1) / LS

# ---- (A) pointwise error + rolling RMSE + ideal exponential shape ----
axA.set_title("(A) Normalized pointwise error across the 588-step window",
              fontsize=11.5, fontweight="bold")
axA.plot(t_ls, abs_err, color="#F0A0A0", lw=0.7, alpha=0.85,
         label="|error| per step")
axA.plot(t_ls, roll_rmse, color=RED, lw=2.0,
         label="20-step rolling NRMSE")

# ideal exponential shape, arbitrary scale: aligned to the measured rolling RMSE
# at 1 LS, purely a reference shape (NOT a fit)
ref_anchor = roll_rmse[LS - 1]
t_steps = np.arange(1, horizon + 1)
ref = ref_anchor * np.exp(LAMBDA * (t_steps - LS))
axA.plot(t_ls, ref, color=GREY, lw=1.4, ls=(0, (5, 4)),
         label="ideal e^(lambda*t) shape (not a fit)")

axA.axhline(nrmse_full, color=BLUE, lw=1.5, ls=(0, (6, 3)),
            label=f"full-window NRMSE = {nrmse_full:.3f}")
axA.annotate(f"final step |e| = {last1:.3f}\n"
             f"({last1/nrmse_full:.2f}x the full-window value)",
             xy=(t_ls[-1], last1), xytext=(1.95, 0.185),
             fontsize=9.5, color=RED, ha="left",
             arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
             bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.5))
axA.set_xlim(0, horizon / LS)
axA.set_ylim(0, max(0.22, abs_err.max() * 1.15))
axA.set_xlabel("time inside the predicted window (LS)")
axA.set_ylabel("normalized error  |pred - true| / std")
axA.legend(fontsize=8.5, loc="upper left", framealpha=0.93)

# ---- (B) segment RMSE bars + cumulative NRMSE(h) ----
axB.set_title("(B) Six equal segments and cumulative NRMSE(h)",
              fontsize=11.5, fontweight="bold")
centers = (seg_edges[:-1] + seg_edges[1:]) / 2 / LS
width = (seg_edges[1] - seg_edges[0]) / LS * 0.62
bars = axB.bar(centers, seg_rmse, width=width, color="#9ecae1",
               edgecolor="#2171b5", lw=0.8, label="RMSE of each segment")
for c, v in zip(centers, seg_rmse):
    axB.text(c, v + 0.004, f"{v:.3f}", ha="center", va="bottom",
             fontsize=9.5, color="#08306b")
axB.plot(t_ls, cum_nrmse, color=RED, lw=2.2,
         label="cumulative NRMSE(h)")
axB.axhline(nrmse_full, color=BLUE, lw=1.5, ls=(0, (6, 3)),
            label=f"full-window NRMSE = {nrmse_full:.3f}")
axB.annotate(f"last/first = {seg_rmse[-1]/seg_rmse[0]:.1f}x",
             xy=(centers[-1], seg_rmse[-1]),
             xytext=(1.55, max(seg_rmse) * 1.28),
             fontsize=9.5, color="#08306b",
             bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.5))
axB.set_xlim(0, horizon / LS)
axB.set_ylim(0, max(seg_rmse.max(), cum_nrmse.max()) * 1.48)
axB.set_xlabel("time inside the predicted window (LS)")
axB.set_ylabel("normalized RMSE")
axB.legend(fontsize=8.5, loc="upper left", framealpha=0.93)

fig.text(0.5, 0.185,
         f"The 0.060 = sqrt(mean of (pred - true)^2 over ALL {horizon} steps) / global std"
         f"   |   last-50-step RMSE = {last50:.3f} ({last50/nrmse_full:.1f}x)",
         ha="center", fontsize=10, color="#333333")
fig.text(0.5, 0.135,
         f"Direct multi-step mapping (trunk position encoding), NOT step-by-step "
         f"autoregression: an ideal e^(lambda*t) growth would be "
         f"{np.exp(LAMBDA*horizon):.1f}x by 2.94 LS (grey line runs off scale).",
         ha="center", fontsize=10, color="#555555")
fig.text(0.5, 0.090,
         f"mg3ls_full, seed {SEED}, zero-shot traj {k0}, origin {ORIGIN}, "
         f"LS = {LS} steps, lambda = {LAMBDA}/step",
         ha="center", fontsize=10, color="#555555")

png = os.path.join(FIGDIR, "mg_noisefree_w1_error_profile.png")
pdf = os.path.join(FIGDIR, "mg_noisefree_w1_error_profile.pdf")
fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved:", png)
print("saved:", pdf)
