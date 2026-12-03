# -*- coding: utf-8 -*-
"""Re-render each panel of B1 (look-back -> predict) as a STANDALONE figure.

No pixel cropping: reloads the checkpoint, recomputes the prediction, and draws
each axes into its own figure.  Output (PNG 300 dpi + vector PDF):
  figs/split/mg3ls_noisefree_lookback_predict_full.{png,pdf}
  figs/split/mg3ls_noisefree_lookback_predict_zoom.{png,pdf}
"""
import os
import sys
import json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "old2", "old"))
from mg_model import FDONMG  # noqa: E402

DATA = os.path.join(HERE, "old2", "old", "data", "mg_data.npz")
RESULTS = os.path.join(HERE, "old2", "old", "results")
OUT = os.path.join(HERE, "figs", "split")
os.makedirs(OUT, exist_ok=True)

NAME, SEED = "mg3ls_full", 20261101
ORIGIN = 3000
ZOOM = 100
RED, BLUE, GREY = "#d62728", "#1e90ff", "#999999"


def load_prediction():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d = np.load(DATA, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    trajs = d["trajs"]
    k0 = int(meta["n_train"]) + int(meta["n_val"])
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
    inp = trajs[k0, ORIGIN:ORIGIN + lookback]
    truth = trajs[k0, ORIGIN + lookback: ORIGIN + lookback + horizon]
    X = torch.from_numpy(inp).float().to(device).unsqueeze(0)
    with torch.no_grad():
        pred = model(X, x_loc)[0].cpu().numpy()
    return inp, pred, truth, lookback, horizon


FS = 1.5  # global font scale: panels get shrunk when the paper tiles them


def style(ax):
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=9 * FS)


def save_both(fig, stem):
    png = os.path.join(OUT, stem + ".png")
    pdf = os.path.join(OUT, stem + ".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    print("saved:", png)
    print("saved:", pdf)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11 * FS,
                         "axes.unicode_minus": False})

    inp, pred, truth, lookback, horizon = load_prediction()
    xi = np.arange(-lookback, 0)
    xf = np.arange(0, horizon)

    # ---- panel 1: full window ----
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.axvspan(-lookback, 0, color="tab:blue", alpha=0.06, lw=0)
    ax.plot(xi, inp, "-", color=GREY, lw=1.0, alpha=0.9,
            label=f"look-back (input, {lookback} = 2.9 LS)")
    ax.fill_between(xf, pred, truth, color=RED, alpha=0.15, lw=0,
                    label="error band (|forecast - truth|)")
    ax.plot(xf, truth, "-", color=BLUE, lw=1.7, alpha=0.85,
            label="truth (ground-truth future)")
    ax.plot(xf, pred, "--", color=RED, lw=1.4, alpha=0.95, label="forecast (model)")
    ax.axvline(0, color="grey", ls=":", lw=1.0)
    ax.set_xlabel("time step (0 = forecast origin)")
    ax.set_ylabel("x(t)")
    ax.legend(fontsize=8.5 * FS, loc="upper left", framealpha=0.93)
    style(ax)
    fig.tight_layout()
    save_both(fig, "mg3ls_noisefree_lookback_predict_full")
    plt.close(fig)

    # ---- panel 2: zoom of last ZOOM forecast steps ----
    s0 = horizon - ZOOM
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.fill_between(xf[s0:], pred[s0:], truth[s0:], color=RED, alpha=0.22, lw=0,
                    label="error band")
    ax.plot(xf[s0:], truth[s0:], "-", color=BLUE, lw=2.0, alpha=0.85, label="truth")
    ax.plot(xf[s0:], pred[s0:], "--", color=RED, lw=1.5, alpha=0.95, label="forecast")
    ax.set_xlim(s0, horizon - 1)
    ax.set_xlabel("step (last 100 forecast steps)")
    ax.set_ylabel("x(t)")
    ax.legend(fontsize=8.5 * FS, loc="upper left", framealpha=0.93)
    style(ax)
    fig.tight_layout()
    save_both(fig, "mg3ls_noisefree_lookback_predict_zoom")
    plt.close(fig)


if __name__ == "__main__":
    main()
