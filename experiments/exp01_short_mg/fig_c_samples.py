# -*- coding: utf-8 -*-
"""Figure C: 7-sample visualization for MG (clean / noisy).

Layout (3x3 grid): 7 test samples occupy the left and upper cells, and one
delay-embedding panel sits on the right occupying 2 rows (vertically stretched).
Each sample = look-back (round markers coloured by embedding-vector group, no
connecting line) -> forecast (red x dashed) -> clean truth (blue solid).
The embedding panel draws the tau embedding vectors (each d-dimensional) of the
last sample, with enlarged markers joined by a semi-transparent dotted line of
the same colour.

Usage:
  python -m fdon.fig_c_samples --ckpt PATH_TO_.pt --noise 0.2 --out FILE.png
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fdon.data import load_data, add_noise, system_config  # noqa: E402
from fdon.model import FDON  # noqa: E402
from fdon.plot_utils import embed_colors, save  # noqa: E402


def load_model(ckpt_path, device, sc):
    ck = torch.load(ckpt_path, map_location=device)
    model = FDON(lookback=sc["lookback"], horizon=sc["horizon"], tau=sc["tau"], m=sc["d"],
                 branch_hidden=sc["branch_hidden"], trunk_hidden=sc["trunk_hidden"],
                 in_fnn=sc["in_fnn"], out_fnn=sc["out_fnn"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="trained FDON checkpoint (.pt)")
    ap.add_argument("--system", type=str, default="mg", choices=["mg", "lorenz"])
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--out", required=True, help="output png path")
    ap.add_argument("--seed", type=int, default=2025, help="noise seed")
    args = ap.parse_args()

    sc = system_config(args.system)
    LOOKBACK = sc["lookback"]
    HORIZON = sc["horizon"]
    TAU = sc["tau"]
    M_EMB = sc["d"]
    N_TOKEN = LOOKBACK - (M_EMB - 1) * TAU

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    trajs, meta = load_data(args.system)
    n_train = int(meta["n_train"])
    n_val = int(meta["n_val"])
    test_traj = trajs[n_train + n_val]                      # first test trajectory
    if args.noise > 0:
        test_traj = add_noise(trajs, args.noise, args.seed)[n_train + n_val]

    L = test_traj.shape[0]
    span = LOOKBACK + HORIZON
    n_samples = 7
    starts = np.linspace(0, L - span, n_samples, dtype=int)  # equally spaced

    model = load_model(args.ckpt, device, sc)
    x_loc = torch.arange(HORIZON, dtype=torch.float32, device=device).unsqueeze(1)

    @torch.no_grad()
    def predict(x):
        return model(torch.from_numpy(x.astype(np.float32))[None].to(device),
                     x_loc).cpu().numpy()[0]

    # ---- gather lookback / forecast / truth for the 7 samples ----
    lookbacks, preds, truths = [], [], []
    for s in starts:
        lb = test_traj[s:s + LOOKBACK]
        truth = trajs[n_train + n_val][s + LOOKBACK:s + span]
        pred = predict(lb)
        lookbacks.append(lb)
        truths.append(truth)
        preds.append(pred)

    cols = embed_colors(TAU)

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 3, wspace=0.12, hspace=0.22)

    # ---- 7 samples (cells 0..6); embedding panel on the right (rows 1-2) ----
    sample_pos = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 1)]
    for k, (r, c) in enumerate(sample_pos):
        ax = fig.add_subplot(gs[r, c])
        lb = lookbacks[k]
        for g in range(TAU):
            idx = np.arange(g, LOOKBACK, TAU)
            ax.plot(idx, lb[idx], color=cols[g], linestyle="none", marker="o",
                    ms=2.5, alpha=0.9)
        xx = np.arange(LOOKBACK, span)
        ax.fill_between(xx, preds[k], truths[k], color="#d62728", alpha=0.28,
                        lw=0, label="error band" if k == 0 else None)
        ax.plot(xx, truths[k], color="#1f77b4", lw=1.0, ls="-",
                label="truth" if k == 0 else None)
        ax.plot(xx, preds[k], color="#d62728", lw=1.0, ls="--",
                label="forecast" if k == 0 else None)
        ax.set_xlim(0, span)
        ax.tick_params(labelsize=7)
        if k == 0:
            ax.legend(loc="upper right", frameon=False, fontsize=6)

    # ---- embedding vectors of the last sample (2 rows tall, single y-axis) ----
    axc = fig.add_subplot(gs[1:3, 2])
    lb = lookbacks[-1]
    for i in range(N_TOKEN):
        vec = lb[i + np.arange(M_EMB) * TAU]
        c = cols[i % len(cols)]
        x = np.arange(1, M_EMB + 1)
        axc.plot(x, vec, color=c, linestyle=":", lw=0.8, alpha=0.5)
        axc.plot(x, vec, color=c, linestyle="none", marker="o", ms=5, alpha=0.95)
    axc.set_xlabel("embedding vectors")
    axc.tick_params(labelsize=7)

    fig.tight_layout()
    save(fig, args.out)


if __name__ == "__main__":
    main()
