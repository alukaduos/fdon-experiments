# -*- coding: utf-8 -*-
"""Figure A4: valid prediction time (VPT) vs noise level (predictability limit).

Split into two panels by noise regime, because a single ~1-LS open-loop window
cannot resolve the VPT of the low-noise levels (the error has not yet crossed
the threshold when the window ends):

  --panel low  : low noise levels, VPT measured by CLOSED-LOOP rolling over
                 n_rolls (MG: 4 rolls ~4 LS; Lorenz: 3 rolls ~3 LS), so the
                 low-noise VPT (>1 LS) becomes resolvable.
  --panel high : mid-high noise levels, VPT measured OPEN-LOOP over one LS.

Per-system config (noise levels, NRMSE thresholds eps, roll count, axes) lives
in A4_CFG; thresholds were chosen from the measured per-step NRMSE profiles.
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
from fdon.metrics import stepwise_nrmse  # noqa: E402
from fdon.rollout import rollout_stepwise_nrmse, vpt_from_nrmse  # noqa: E402
from fdon.plot_utils import save  # noqa: E402

SKIP = 10                      # ignore initial warm-up transient
COLORS = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]

A4_CFG = {
    "mg": dict(
        LS=200, n_rolls=4, delta=0.0172,
        low_levels=[0.01, 0.03, 0.05, 0.10],
        high_levels=[0.05, 0.10, 0.15, 0.20],
        low_eps=[0.06, 0.08, 0.10, 0.12],
        high_eps=[0.07, 0.08, 0.09, 0.10],
        low_xlim=(0.008, 0.105), low_ylim=(0, 2.6),
        high_xlim=(0.045, 0.205), high_ylim=(0, 1.25),
        low_sig=(0.01, 0.10), high_sig=(0.05, 0.20),
        low_title="low noise (closed-loop, 4 LS)",
        high_title="mid-high noise (open-loop, 1 LS)",
    ),
    "lorenz": dict(
        LS=37, n_rolls=3, delta=0.0780,
        low_levels=[0.01, 0.03, 0.05, 0.10],
        high_levels=[0.05, 0.10, 0.15, 0.20],
        low_eps=[0.15, 0.22, 0.30, 0.40],
        high_eps=[0.20, 0.25, 0.30, 0.35],
        low_xlim=(0.008, 0.105), low_ylim=(0, 1.6),
        high_xlim=(0.045, 0.205), high_ylim=(0, 1.05),
        low_sig=(0.01, 0.10), high_sig=(0.05, 0.20),
        low_title="low noise (closed-loop, 3 LS)",
        high_title="mid-high noise (open-loop, 1 LS)",
    ),
}


def load_pred(pred_dir, name, seed):
    p = os.path.join(pred_dir, f"pred_{name}_seed{seed}.npz")
    if not os.path.exists(p):
        return None, None
    z = np.load(p)
    return z["pred"], z["true"]


def _build_model(system, sc, ck_path, device):
    ck = torch.load(ck_path, map_location=device)
    model = FDON(lookback=sc["lookback"], horizon=sc["horizon"], tau=sc["tau"], m=sc["d"],
                 branch_hidden=sc["branch_hidden"], trunk_hidden=sc["trunk_hidden"],
                 in_fnn=sc["in_fnn"], out_fnn=sc["out_fnn"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model


def panel_low(pred_dir, seed, out_path, system, sc, cfg):
    trajs, meta = load_data(system)
    std = float(np.std(trajs))
    n_train = int(meta["n_train"])
    n_val = int(meta["n_val"])
    clean_traj = trajs[n_train + n_val]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x_loc = torch.arange(sc["horizon"], dtype=torch.float32, device=device).unsqueeze(1)
    LOOKBACK, HORIZON = sc["lookback"], sc["horizon"]
    n_rolls, LS = cfg["n_rolls"], cfg["LS"]

    curves = {ep: [] for ep in cfg["low_eps"]}
    for nl in cfg["low_levels"]:
        ck_path = os.path.join(pred_dir, f"{system}_scan_{nl}_seed{seed}.pt")
        model = _build_model(system, sc, ck_path, device)
        noisy = add_noise(trajs, nl, seed)[n_train + n_val]
        span = LOOKBACK + n_rolls * HORIZON
        starts = np.linspace(0, len(clean_traj) - span, 9).astype(int)
        nr = rollout_stepwise_nrmse(model, noisy, clean_traj, starts, LOOKBACK,
                                    HORIZON, n_rolls, device, x_loc, std)
        if nr is None:
            for ep in cfg["low_eps"]:
                curves[ep].append(np.nan)
            continue
        for ep in cfg["low_eps"]:
            curves[ep].append(vpt_from_nrmse(nr, ep, LS, SKIP)[1])

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for ep, c in zip(cfg["low_eps"], COLORS):
        ax.plot(cfg["low_levels"], curves[ep], marker="o", ms=5, color=c,
                label=f"$\\varepsilon={ep}$")
    sig = np.linspace(cfg["low_sig"][0], cfg["low_sig"][1], 200)
    for ep, c in zip(cfg["low_eps"], COLORS):
        v = np.log(ep / sig)
        v[v < 0] = np.nan
        ax.plot(sig, v, ls="--", lw=0.8, color=c, alpha=0.55)
    for ep in cfg["low_eps"]:                    # floor-corrected reference
        vc = np.log(ep / np.hypot(sig, cfg["delta"]))
        vc[vc < 0] = np.nan
        ax.plot(sig, vc, ls=":", lw=0.8, color="#888888", alpha=0.7)
    ax.text(0.97, 0.03, r"gray dotted: $\ln(\varepsilon/\sqrt{\sigma^2+\delta^2})$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="#666666")

    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("noise strength $\\sigma$")
    ax.set_ylabel("VPT / LS")
    ax.set_xlim(*cfg["low_xlim"])
    ax.set_ylim(*cfg["low_ylim"])
    ax.set_title(cfg["low_title"])
    ax.legend(fontsize=7, frameon=False, title="$\\varepsilon$ (NRMSE)")
    fig.tight_layout()
    save(fig, out_path)


def panel_high(pred_dir, seed, out_path, system, sc, cfg):
    trajs, meta = load_data(system)
    std = float(np.std(trajs))
    LS = cfg["LS"]

    curves = {ep: [] for ep in cfg["high_eps"]}
    for nl in cfg["high_levels"]:
        pred, true = load_pred(pred_dir, f"{system}_scan_{nl}", seed)
        if pred is None:
            for ep in cfg["high_eps"]:
                curves[ep].append(np.nan)
            continue
        nr = stepwise_nrmse(pred, true, std)
        for ep in cfg["high_eps"]:
            curves[ep].append(vpt_from_nrmse(nr, ep, LS, SKIP)[1])

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for ep, c in zip(cfg["high_eps"], COLORS):
        ax.plot(cfg["high_levels"], curves[ep], marker="o", ms=5, color=c,
                label=f"$\\varepsilon={ep}$")
    sig = np.linspace(cfg["high_sig"][0], cfg["high_sig"][1], 200)
    for ep, c in zip(cfg["high_eps"], COLORS):
        v = np.log(ep / sig)
        v[v < 0] = np.nan
        ax.plot(sig, v, ls="--", lw=0.8, color=c, alpha=0.55)
    for ep in cfg["high_eps"]:                   # floor-corrected reference
        vc = np.log(ep / np.hypot(sig, cfg["delta"]))
        vc[vc < 0] = np.nan
        ax.plot(sig, vc, ls=":", lw=0.8, color="#888888", alpha=0.7)
    ax.text(0.97, 0.03, r"gray dotted: $\ln(\varepsilon/\sqrt{\sigma^2+\delta^2})$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="#666666")

    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("noise strength $\\sigma$")
    ax.set_ylabel("VPT / LS")
    ax.set_xlim(*cfg["high_xlim"])
    ax.set_ylim(*cfg["high_ylim"])
    ax.set_title(cfg["high_title"])
    ax.legend(fontsize=7, frameon=False, title="$\\varepsilon$ (NRMSE)")
    fig.tight_layout()
    save(fig, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--system", type=str, default="mg", choices=["mg", "lorenz"])
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    sc = system_config(args.system)
    cfg = A4_CFG[args.system]
    panel_low(args.pred_dir, args.seed, f"{args.out_prefix}_low.png", args.system, sc, cfg)
    panel_high(args.pred_dir, args.seed, f"{args.out_prefix}_high.png", args.system, sc, cfg)


if __name__ == "__main__":
    main()
