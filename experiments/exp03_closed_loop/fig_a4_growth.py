# -*- coding: utf-8 -*-
"""Figure A4 (growth-curve version): closed-loop stepwise NRMSE vs t/LS.

This replaces the derived VPT-vs-noise plot as the primary predictability
figure. It shows the raw error-growth curves directly, avoids the skip-clamp
and finite-window ceiling artifacts of VPT extraction, and uses the ideal
Lyapunov slope exp(t/LS) only as a reference -- not as a curve the model is
expected to follow.

Protocol: all four held-out test trajectories, sixteen equally spaced start
windows per trajectory (64 windows total), closed-loop rollout (forecast fed
back without re-injecting noise). Each plotted value is the RMSE over all 64
windows at that step, normalised by the global clean-signal std. No warm-up
steps are removed and no smoothing is applied.
"""
import argparse
import json
import os
import sys

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import FuncFormatter, LogLocator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fdon.data import load_data, add_noise, system_config  # noqa: E402
from fdon.rollout import rollout_stepwise_nrmse  # noqa: E402
from fdon.fig_a4_vpt import _build_model  # noqa: E402

CFG = {
    "mg": dict(
        LS=200, n_rolls=4, eps=0.10,
        noisefree_ckpt="case0_noisefree/results/mg_noisefree_w256_seed2025.pt",
        title="Mackey-Glass: closed-loop error growth",
    ),
    "lorenz": dict(
        LS=37, n_rolls=3, eps=0.30,
        noisefree_ckpt="case0_noisefree/results/lorenz_noisefree_seed2025.pt",
        title="Lorenz-63: closed-loop error growth",
    ),
}
LEVELS = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20]
N_STARTS_PER_TRAJ = 16


def fit_r_before_saturation(nr, ls, saturation=0.5):
    """Fit d log(NRMSE) / d(t/LS) before the first saturation crossing.

    Since t/LS = lambda_max * t, this slope is lambda_eff/lambda_max. The fit
    is descriptive (single seed, nine starts), not a precise Lyapunov estimate.
    """
    nr = np.asarray(nr, dtype=np.float64)
    t = (np.arange(len(nr)) + 1.0) / ls
    cross = np.where(nr >= saturation)[0]
    end = int(cross[0]) if len(cross) else len(nr)
    end = max(end, min(4, len(nr)))
    tt, yy = t[:end], nr[:end]
    valid = yy > 1e-12
    if valid.sum() < 3:
        return np.nan, int(valid.sum())
    slope = np.polyfit(tt[valid], np.log(yy[valid]), 1)[0]
    return float(slope), int(valid.sum())


def growth_curves(system, sc, cfg, seed, scan_dir):
    trajs, meta = load_data(system)
    std = float(np.std(trajs))
    n_train, n_val = int(meta["n_train"]), int(meta["n_val"])
    n_test = int(meta["n_test"])
    test_ids = np.arange(n_train + n_val, n_train + n_val + n_test)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x_loc = torch.arange(sc["horizon"], dtype=torch.float32, device=device).unsqueeze(1)
    lookback, horizon = sc["lookback"], sc["horizon"]
    n_rolls = cfg["n_rolls"]
    span = lookback + n_rolls * horizon
    starts = np.stack([
        np.linspace(0, trajs.shape[1] - span, N_STARTS_PER_TRAJ).astype(int)
        for _ in test_ids
    ])

    def ensemble_curve(model, noisy_trajs):
        # Average squared errors, not NRMSE values, so the result is the exact
        # RMSE over all trajectories and start windows (equal window counts).
        per_traj = []
        for k, tid in enumerate(test_ids):
            nr = rollout_stepwise_nrmse(model, noisy_trajs[tid], trajs[tid],
                                        starts[k], lookback, horizon, n_rolls,
                                        device, x_loc, std)
            if nr is not None:
                per_traj.append(nr)
        if not per_traj:
            raise RuntimeError("No valid rollout for ensemble growth curve")
        length = min(len(v) for v in per_traj)
        return np.sqrt(np.mean(np.stack([v[:length] ** 2 for v in per_traj]), axis=0))

    curves = {}
    # Noise-free model and clean initial windows.
    model = _build_model(system, sc, cfg["noisefree_ckpt"], device)
    curves[0.0] = ensemble_curve(model, trajs)
    # Noisy models: noise enters only the initial lookback in closed loop.
    for nl in LEVELS:
        ck = os.path.join(scan_dir, f"{system}_scan_{nl}_seed{seed}.pt")
        model = _build_model(system, sc, ck, device)
        noisy = add_noise(trajs, nl, seed)
        curves[nl] = ensemble_curve(model, noisy)
    return curves, std, starts


def save_frozen(curves, cfg, system, seed, std, starts, out_npz):
    ls = cfg["LS"]
    payload = {"levels": np.array(sorted(curves)), "seed": np.array(seed),
               "std": np.array(std), "starts": starts,
               "n_rolls": np.array(cfg["n_rolls"]), "ls_steps": np.array(ls)}
    for nl, nr in curves.items():
        key = "nr_noise_free" if nl == 0.0 else f"nr_sigma_{nl:.2f}".replace(".", "_")
        payload[key] = nr
        payload["t_ls_noise_free" if nl == 0.0 else f"t_ls_sigma_{nl:.2f}".replace(".", "_")] = \
            (np.arange(len(nr)) + 1.0) / ls
    r0, nfit = fit_r_before_saturation(curves[0.0], ls)
    payload["r_noise_free"] = np.array(r0)
    payload["r_fit_points"] = np.array(nfit)
    payload["protocol"] = np.array(json.dumps({
        "system": system, "test_trajectories": "all held-out test trajectories",
        "n_test_trajectories": starts.shape[0],
        "n_start_windows_per_trajectory": starts.shape[1],
        "n_start_windows_total": int(starts.size), "closed_loop": True,
        "noise_reinjected": False, "warmup_removed": False, "smoothing": False,
        "aggregation": "RMSE over all test trajectories and start windows",
        "r_fit_regime": "before first NRMSE>=0.5 crossing",
        "note": "single-seed descriptive growth-rate fit, not a precise Lyapunov estimate",
    }))
    np.savez_compressed(out_npz, **payload)
    print(f"[saved] {out_npz}")


def plot_growth(curves, cfg, out_path):
    ls = cfg["LS"]
    clean = curves[0.0]
    t0 = (np.arange(len(clean)) + 1.0) / ls
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    ax.plot(t0, clean, color="black", lw=2.2, label="noise-free")
    noisy_levels = [nl for nl in sorted(curves) if nl > 0]
    colors = cm.viridis(np.linspace(0.05, 0.88, len(noisy_levels)))
    for nl, color in zip(noisy_levels, colors):
        nr = curves[nl]
        t = (np.arange(len(nr)) + 1.0) / ls
        ax.plot(t, nr, color=color, lw=1.55,
                label=f"$\\sigma={int(round(nl * 100))}\\%$")

    # Ideal Lyapunov slope, anchored to the same initial error as noise-free.
    ti = np.linspace(t0[0], t0[-1], 300)
    ax.plot(ti, clean[0] * np.exp(ti - t0[0]), ls="--", lw=1.25,
            color="#666666", label=r"ideal slope $\propto e^{t/\mathrm{LS}}$")

    # One representative NRMSE threshold: its intersections are VPT values.
    ax.axhline(cfg["eps"], color="#999999", lw=0.9, ls=":")
    ax.text(0.99, cfg["eps"] * 1.04, f"$\\varepsilon={cfg['eps']:.2f}$",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=8, color="#666666")

    ax.text(0.025, 0.965,
            "4 held-out trajectories × 16 starts; closed loop; no smoothing",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            color="#333333", bbox=dict(facecolor="white", edgecolor="none", alpha=0.82))

    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.set_xlim(0, t0[-1])
    all_vals = np.concatenate([np.asarray(v) for v in curves.values()])
    ax.set_ylim(max(1e-3, all_vals.min() * 0.72), max(1.25, all_vals.max() * 1.25))
    ax.set_xlabel(r"prediction time $t/\mathrm{LS}$")
    ax.set_ylabel("stepwise NRMSE (log scale)")
    ax.set_title(cfg["title"])
    ax.grid(axis="y", which="major", color="#dddddd", lw=0.5, alpha=0.65)
    ax.legend(fontsize=7.4, frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    fig.savefig(os.path.splitext(out_path)[0] + ".pdf")
    plt.close(fig)
    print(f"[saved] {out_path}")
    print(f"[saved] {os.path.splitext(out_path)[0] + '.pdf'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["mg", "lorenz"], required=True)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--scan-dir", default="case1_noisy/results")
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()
    sc = system_config(args.system)
    cfg = CFG[args.system]
    curves, std, starts = growth_curves(args.system, sc, cfg, args.seed, args.scan_dir)
    out_npz = os.path.join(args.scan_dir, f"{args.system}_a4_growth_curves.npz")
    save_frozen(curves, cfg, args.system, args.seed, std, starts, out_npz)
    plot_growth(curves, cfg, args.out_prefix + ".png")
    for nl in sorted(curves):
        nr = curves[nl]
        r, nfit = fit_r_before_saturation(nr, cfg["LS"])
        print(f"sigma={nl:>4.2f}: e0={nr[0]:.4f}, end={nr[-1]:.4f}, "
              f"r_fit={r:.3f} ({nfit} steps)")


if __name__ == "__main__":
    main()
