# -*- coding: utf-8 -*-
"""
Task 3: single zero-shot 3-LS "look-back -> predict" sample for the MG system.

Core figure: one example of the 3-LS look-back / 3-LS prediction with four
visual elements - the look-back window, the forecast, the ground-truth future,
and the pale-red error band between forecast and truth.

Left  panel (A): full window. x in [-588, 0] is the look-back (grey); x in
                 [0, 588] is the forecast (red dashed) vs truth (blue solid)
                 with the error band between them.
Right panel (B): zoom of the LAST 100 forecast steps, where the accumulated
                 forecast error is visible at full scale.

NO retraining. Loads the FINAL mg3ls_full checkpoint and runs ONE forward pass
on the same zero-shot sample used throughout this project (traj 44, origin
3000, lookback = horizon = 588 steps = 2.94 LS, LS = 200).

Outputs: figs/mg3ls_noisefree_lookback_predict.png / .pdf  (all English)
"""
import os
import sys
import json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# Task-3 MG-3LS artefacts are archived under old2/ (a copy of the original
# case4_ablation/mg-abla experiment: mg_model.py, mg_data.npz, checkpoints).
sys.path.insert(0, os.path.join(HERE, "old2", "old"))
from mg_model import FDONMG  # noqa: E402

DATA = os.path.join(HERE, "old2", "old", "data", "mg_data.npz")
RESULTS = os.path.join(HERE, "old2", "old", "results")
FIGDIR = os.path.join(HERE, "figs")
os.makedirs(FIGDIR, exist_ok=True)

NAME, SEED = "mg3ls_full", 20261101
ORIGIN = 3000
ZOOM = 100  # last N forecast steps shown in the right zoom panel
RED = "#d62728"
BLUE = "#1e90ff"
GREY = "#999999"


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d = np.load(DATA, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    trajs = d["trajs"]
    n_train, n_val = int(meta["n_train"]), int(meta["n_val"])
    LS = int(meta["LS"])
    k0 = n_train + n_val                       # first zero-shot test trajectory (44)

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
    nrmse = float(np.sqrt(np.mean((pred - truth) ** 2)) / std)

    print("=" * 66)
    print(f"sample: traj {k0} (zero-shot), origin {ORIGIN}, "
          f"lookback {lookback} = horizon {horizon} steps = {horizon/LS:.2f} LS")
    print(f"single-sample teacher-forced NRMSE = {nrmse:.4f} "
          f"(std of traj = {std:.5f})")
    print(f"|err|/std at final step = {abs(pred[-1]-truth[-1])/std:.4f}")
    print("=" * 66)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 130,
        "savefig.dpi": 300,
    })

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.6, 5.0),
                                   gridspec_kw={"width_ratios": [1.0, 1.0],
                                                "wspace": 0.22})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.30)

    xi = np.arange(-lookback, 0)
    xf = np.arange(0, horizon)

    # ---- (A) full window: look-back -> forecast vs truth + error band ----
    axA.axvspan(-lookback, 0, color="tab:blue", alpha=0.06, lw=0)
    axA.plot(xi, inp, "-", color=GREY, lw=1.0, alpha=0.9,
             label=f"look-back (input, {lookback} = {lookback/LS:.1f} LS)")
    axA.fill_between(xf, pred, truth, color=RED, alpha=0.15, lw=0,
                     label="error band (|forecast - truth|)")
    axA.plot(xf, truth, "-", color=BLUE, lw=1.7, alpha=0.85,
             label="truth (ground-truth future)")
    axA.plot(xf, pred, "--", color=RED, lw=1.4, alpha=0.95,
             label="forecast (model)")
    axA.axvline(0, color="grey", ls=":", lw=1.0)
    axA.set_xlabel("time step (0 = forecast origin)")
    axA.set_ylabel("x(t)")
    axA.legend(fontsize=8.5, loc="upper left", framealpha=0.93)

    # ---- (B) zoom of the LAST ZOOM forecast steps (error most visible) ----
    z = ZOOM
    s0 = horizon - z                       # start index of the final window
    axB.fill_between(xf[s0:], pred[s0:], truth[s0:], color=RED, alpha=0.22, lw=0,
                     label="error band")
    axB.plot(xf[s0:], truth[s0:], "-", color=BLUE, lw=2.0, alpha=0.85, label="truth")
    axB.plot(xf[s0:], pred[s0:], "--", color=RED, lw=1.5, alpha=0.95, label="forecast")
    axB.set_xlim(s0, horizon - 1)
    axB.set_xlabel("step (last 100 forecast steps)")
    axB.set_ylabel("x(t)")
    axB.legend(fontsize=8.5, loc="upper left", framealpha=0.93)

    # No text outside the plotting area: subplot titles and whole-figure notes
    # are carried by the caption (Fig. B1) instead.

    png = os.path.join(FIGDIR, "mg3ls_noisefree_lookback_predict.png")
    pdf = os.path.join(FIGDIR, "mg3ls_noisefree_lookback_predict.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved:", png)
    print("saved:", pdf)


if __name__ == "__main__":
    main()
