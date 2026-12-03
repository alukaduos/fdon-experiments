# -*- coding: utf-8 -*-
"""Figures A1-A3 for MG short-term forecasting.

A1  open-loop direct multi-step rollout (forecast vs truth, non-overlap blocks).
A2  per-step error distribution fan chart: median + 4 quantile bands
    (40-60/25-75/10-90/5-95%) + spaghetti sample lines.
A3  (noisy only) prediction-error vs injected-noise histogram overlay.

Usage:
  python -m fdon.fig_a --pred-dir results --ckpt model.pt --noise 0.2 \
         --seed 2025 --out-prefix figs/a
"""
import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fdon.data import load_data, add_noise, system_config  # noqa: E402
from fdon.model import FDON  # noqa: E402
from fdon.plot_utils import (fan_band_colors, MEDIAN_COLOR,  # noqa: E402
                                  PRED_COLOR, TRUTH_COLOR, save)


def load_preds(pred_dir, name, seeds):
    preds, trues = [], []
    for s in seeds:
        p = os.path.join(pred_dir, f"pred_{name}_seed{s}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        preds.append(z["pred"])
        trues.append(z["true"])
    return (np.concatenate(preds) if preds else None,
            np.concatenate(trues) if trues else None)


def a1_rollout(model, test_traj, clean_traj, device, x_loc, out_path, n_blocks=3):
    lookback = model.lookback
    horizon = model.horizon
    span = lookback + horizon
    starts = np.arange(0, len(test_traj) - span, horizon)[:n_blocks]  # non-overlap
    fig, axes = plt.subplots(n_blocks, 1, figsize=(7, 1.6 * n_blocks), sharex=True)
    if n_blocks == 1:
        axes = [axes]
    for ax, s in zip(axes, starts):
        lb = test_traj[s:s + lookback]
        with torch.no_grad():
            pred = model(torch.from_numpy(lb.astype(np.float32))[None].to(device),
                         x_loc).cpu().numpy()[0]
        truth = clean_traj[s + lookback:s + span]
        xx = np.arange(lookback, span)
        ax.plot(np.arange(lookback), lb, color="#888888", lw=0.8)
        ax.fill_between(xx, pred, truth, color="#d62728", alpha=0.15, lw=0,
                        label="error band")
        ax.plot(xx, truth, color=TRUTH_COLOR, lw=1.4, ls="-", label="truth")
        ax.plot(xx, pred, color=PRED_COLOR, lw=1.8, ls="--", alpha=0.75,
                label="forecast")
        ax.axvline(lookback, color="#cccccc", lw=0.8, ls=":")
        ax.legend(loc="upper right", frameon=False)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("time step")
    fig.tight_layout()
    save(fig, out_path)


def a2_fanchart(pred, true, out_path, n_spaghetti=200, ylim=None):
    err = pred - true
    horizon = err.shape[1]
    xs = np.arange(horizon)
    median = np.median(err, axis=0)
    # Draw outer -> inner so the deep, narrow inner band sits on top.
    bands = [("5-95%", 5, 95), ("10-90%", 10, 90),
             ("25-75%", 25, 75), ("40-60%", 40, 60)]
    colors = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]  # light -> deep
    alphas = [0.55, 0.65, 0.80, 0.92]

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for (lab, lo, hi), c, a in zip(bands, colors, alphas):
        qlo = np.percentile(err, lo, axis=0)
        qhi = np.percentile(err, hi, axis=0)
        ax.fill_between(xs, qlo, qhi, color=c, alpha=a, label=lab, lw=0)
    if n_spaghetti and err.shape[0] > n_spaghetti:
        idx = np.linspace(0, err.shape[0] - 1, n_spaghetti).astype(int)
        ax.plot(xs, err[idx].T, color="#999999", alpha=0.06, lw=0.5)
    ax.plot(xs, median, color="#d62728", lw=1.6, label="median")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("prediction step")
    ax.set_ylabel("error")
    if ylim is not None:
        ax.set_ylim(-ylim, ylim)
    # Reorder legend inner -> outer for readability.
    handles, labels = ax.get_legend_handles_labels()
    order = [4, 3, 2, 1, 0]  # median, 40-60%, 25-75%, 10-90%, 5-95%
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper left", frameon=False, ncol=5, fontsize=7)
    fig.tight_layout()
    save(fig, out_path)


def a3_noisehist(pred, true, trajs, noise_str, seed, out_path, xlim=None, n_bins=101):
    err = (pred - true).ravel()
    noise = (add_noise(trajs, noise_str, seed) - trajs).ravel()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    if xlim is None:
        lim = max(np.abs(err).max(), np.abs(noise).max())
        bins = np.linspace(-lim, lim, n_bins)
    else:
        # Clip the x-axis to +/-xlim; values beyond it accumulate into the edge bins.
        lim = xlim
        bins = np.linspace(-lim, lim, n_bins)
        ax.set_xlim(-lim, lim)
    ax.hist(noise, bins=bins, density=True, alpha=0.55, color="#ff7f0e",
            label="injected noise")
    ax.hist(err, bins=bins, density=True, alpha=0.6, color="#1f77b4",
            label="prediction error")
    ax.set_xlabel("value")
    ax.set_ylabel("density")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out_path)


# Per-system axis limits: (a2 fan ylim noisy, a2 fan ylim noise-free, a3 hist xlim).
# Lorenz values are large (std ~ 7.9) so outliers compress the resolution; clip
# them to readable ranges. MG values are tiny, so keep automatic scaling (None).
FIG_LIMITS = {
    "mg": (None, None, None),
    "lorenz": (10.0, 2.0, 10.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--name", default="mg_noisefree")
    ap.add_argument("--system", type=str, default="mg", choices=["mg", "lorenz"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--seeds", type=str, default="",
                    help="comma list of seeds for fan chart; empty = single --seed")
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    sc = system_config(args.system)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    trajs, meta = load_data(args.system)
    n_train = int(meta["n_train"])
    n_val = int(meta["n_val"])
    clean_traj = trajs[n_train + n_val]
    test_traj = (add_noise(trajs, args.noise, args.seed)[n_train + n_val]
                 if args.noise > 0 else clean_traj)

    ck = torch.load(args.ckpt, map_location=device)
    model = FDON(lookback=sc["lookback"], horizon=sc["horizon"], tau=sc["tau"], m=sc["d"],
                 branch_hidden=sc["branch_hidden"], trunk_hidden=sc["trunk_hidden"],
                 in_fnn=sc["in_fnn"], out_fnn=sc["out_fnn"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    x_loc = torch.arange(sc["horizon"], dtype=torch.float32, device=device).unsqueeze(1)

    seeds = ([int(s) for s in args.seeds.split(",") if s.strip()]
             if args.seeds else [args.seed])
    pred, true = load_preds(args.pred_dir, args.name, seeds)

    a1_rollout(model, test_traj, clean_traj, device, x_loc,
               f"{args.out_prefix}_a1_rollout.png")
    if pred is not None:
        ylim_noisy, ylim_nf, a3_xlim = FIG_LIMITS.get(args.system, (None, None, None))
        ylim = ylim_noisy if args.noise > 0 else ylim_nf
        a2_fanchart(pred, true, f"{args.out_prefix}_a2_fan.png", ylim=ylim)
        if args.noise > 0:
            a3_noisehist(pred, true, trajs, args.noise, args.seed,
                         f"{args.out_prefix}_a3_noise_hist.png", xlim=a3_xlim)


if __name__ == "__main__":
    main()
