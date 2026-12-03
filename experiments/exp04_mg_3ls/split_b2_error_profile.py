# -*- coding: utf-8 -*-
"""Re-render the TWO panels of B2 (within-window error profile) as standalone
figures. Same numbers as diag_window_error_profile.py (recomputed from the FINAL
mg3ls_full checkpoint on the same zero-shot sample), but each axes -> own figure,
fonts x1.5, NO suptitle / subplot title / fig.text (all explanation lives in the
paper caption). No pixel cropping.

Outputs (figs/split/):
  mg_noisefree_w1_error_profile_a.{png,pdf}   (pointwise error + rolling RMSE)
  mg_noisefree_w1_error_profile_b.{png,pdf}   (segment RMSE bars + cumulative)
"""
import os
import sys
import json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "old2", "old"))
from mg_model import FDONMG  # noqa: E402
from split_common import setup_mpl, save_both, FS, RED, BLUE, GREY

DATA = os.path.join(HERE, "old2", "old", "data", "mg_data.npz")
RESULTS = os.path.join(HERE, "old2", "old", "results")
OUT = os.path.join(HERE, "figs", "split")
os.makedirs(OUT, exist_ok=True)

NAME, SEED, ORIGIN = "mg3ls_full", 20261101, 3000
LS, LAMBDA = 200, 0.005


def compute():
    d = np.load(DATA, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    trajs = d["trajs"]
    k0 = int(meta["n_train"]) + int(meta["n_val"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(RESULTS, f"{NAME}_seed{SEED}.pt"),
                    map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = FDONMG(lookback=cfg["lookback"], horizon=int(cfg["horizon"]), m=cfg["d"],
                   n_token=cfg["n_token"], tau_init=cfg["tau_init"],
                   learn_tau=cfg["learn_tau"], branch_hidden=tuple(cfg["branch_hidden"]),
                   trunk_hidden=tuple(cfg["trunk_hidden"]), fast_opt=True,
                   no_embed=cfg["no_embed"], no_fastformer=cfg["no_fastformer"],
                   trunk_norm=True).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    horizon, lookback = int(cfg["horizon"]), int(cfg["lookback"])
    x_loc = torch.arange(horizon, dtype=torch.float32, device=device).unsqueeze(1)
    std = float(np.std(trajs[k0]))
    inp = trajs[k0, ORIGIN:ORIGIN + lookback]
    truth = trajs[k0, ORIGIN + lookback:ORIGIN + lookback + horizon]
    X = torch.from_numpy(inp).float().to(device).unsqueeze(0)
    with torch.no_grad():
        pred = model(X, x_loc)[0].cpu().numpy()
    err = (pred - truth) / std
    abs_err = np.abs(err)
    nrmse_full = float(np.sqrt(np.mean(err ** 2)))
    cum_nrmse = np.sqrt(np.cumsum(err ** 2) / np.arange(1, horizon + 1))
    W = 20
    roll_rmse = np.array([np.sqrt(np.mean(err[max(0, i - W + 1):i + 1] ** 2))
                          for i in range(horizon)])
    NSEG = 6
    seg_edges = np.linspace(0, horizon, NSEG + 1).astype(int)
    seg_rmse = np.array([np.sqrt(np.mean(err[a:b] ** 2))
                         for a, b in zip(seg_edges[:-1], seg_edges[1:])])
    last1 = abs_err[-1]
    return dict(err=err, abs_err=abs_err, nrmse_full=nrmse_full,
                cum_nrmse=cum_nrmse, roll_rmse=roll_rmse, seg_edges=seg_edges,
                seg_rmse=seg_rmse, last1=last1, horizon=horizon)


def main():
    plt = setup_mpl()
    r = compute()
    horizon = r["horizon"]
    t_ls = np.arange(1, horizon + 1) / LS

    # ---- (A) normalized error + rolling RMSE + ideal reference ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(t_ls, r["abs_err"], color="#F0A0A0", lw=0.7, alpha=0.85,
            label="|error| per step")
    ax.plot(t_ls, r["roll_rmse"], color=RED, lw=2.0, label="20-step rolling NRMSE")
    ref_anchor = r["roll_rmse"][LS - 1]
    ref = ref_anchor * np.exp(LAMBDA * (np.arange(1, horizon + 1) - LS))
    ax.plot(t_ls, ref, color=GREY, lw=1.4, ls=(0, (5, 4)),
            label="ideal e^(lambda t) shape (not a fit)")
    ax.axhline(r["nrmse_full"], color=BLUE, lw=1.5, ls=(0, (6, 3)),
               label=f"full-window NRMSE = {r['nrmse_full']:.3f}")
    ax.annotate(f"final step |e| = {r['last1']:.3f}",
                xy=(t_ls[-1], r["last1"]), xytext=(1.95, 0.19),
                fontsize=9.5 * FS, color=RED, ha="left",
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
                bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.5))
    ax.set_xlim(0, horizon / LS)
    ax.set_ylim(0, max(0.22, r["abs_err"].max() * 1.15))
    ax.set_xlabel("time inside the predicted window (LS)")
    ax.set_ylabel("normalized error  |pred - true| / std")
    ax.legend(loc="upper left", framealpha=0.93)
    fig.tight_layout()
    save_both(fig, OUT, "mg_noisefree_w1_error_profile_a")
    plt.close(fig)

    # ---- (B) segment RMSE bars + cumulative NRMSE ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    centers = (r["seg_edges"][:-1] + r["seg_edges"][1:]) / 2 / LS
    width = (r["seg_edges"][1] - r["seg_edges"][0]) / LS * 0.62
    ax.bar(centers, r["seg_rmse"], width=width, color="#9ecae1",
           edgecolor="#2171b5", lw=0.8, label="RMSE of each segment")
    for c, v in zip(centers, r["seg_rmse"]):
        ax.text(c, v + 0.004, f"{v:.3f}", ha="center", va="bottom",
                fontsize=9.5 * FS, color="#08306b")
    ax.plot(t_ls, r["cum_nrmse"], color=RED, lw=2.2, label="cumulative NRMSE(h)")
    ax.axhline(r["nrmse_full"], color=BLUE, lw=1.5, ls=(0, (6, 3)),
               label=f"full-window NRMSE = {r['nrmse_full']:.3f}")
    ax.annotate(f"last/first = {r['seg_rmse'][-1]/r['seg_rmse'][0]:.1f}x",
                xy=(centers[-1], r["seg_rmse"][-1]),
                xytext=(1.55, max(r["seg_rmse"]) * 1.28),
                fontsize=9.5 * FS, color="#08306b",
                bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.5))
    ax.set_xlim(0, horizon / LS)
    ax.set_ylim(0, max(r["seg_rmse"].max(), r["cum_nrmse"].max()) * 1.48)
    ax.set_xlabel("time inside the predicted window (LS)")
    ax.set_ylabel("normalized RMSE")
    ax.legend(loc="upper left", framealpha=0.93)
    fig.tight_layout()
    save_both(fig, OUT, "mg_noisefree_w1_error_profile_b")
    plt.close(fig)


if __name__ == "__main__":
    main()
