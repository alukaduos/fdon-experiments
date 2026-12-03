"""Integrated three-model figures for the noise-free MG 10-roll closed-loop study.

READ-ONLY redraw from frozen artefacts. No model is loaded, no inference and no
training is performed. The two archived runs are merged into single axes so that
the ground truth and all three models can be compared without switching figures.

Sources (all under results/):
  closed10_nrmse_curves.npz          Task-1 FDON (main) + Deepened FDON (alt)
  closed10_nrmse_curves_nowrap.npz   Task-1 FDON (main) + Deepened FDON-nowrap (alt)
  closed10_attractor_rollouts.npz    frozen 10-roll predictions, current pair
  closed10_attractor_rollouts_nowrap.npz  frozen predictions, archived pair
  closed10_attractor_metrics*.json   per-roll geometry / amplitude metrics

Outputs (under figs/):
  mg_noisefree_closed10roll_3models.png / .pdf                (Fig. C1, 2x2)
  mg_noisefree_closed10roll_3models_trajectories.png / .pdf   (Fig. C2, 1x2)
  results/closed10_3models_summary.json                      (merged numbers)
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)

LS = 200
HORIZON = 196
N_ROLLS = 10
TOTAL = 1960
LAG = 30
BOX_LO, BOX_HI = -0.5, 2.5
FRAME_LO, FRAME_HI = 0.30, 1.50
THRESHOLDS = [0.1, 0.3, 0.5, 1.0]

TRUTH_BLUE = "#1e90ff"
COL = {
    "Task-1 FDON": "#d62728",
    "Deepened FDON": "#9467bd",
    "Deepened FDON-nowrap": "#2ca02c",
}
ORDER = list(COL)
MARK = {"Task-1 FDON": "o", "Deepened FDON": "s", "Deepened FDON-nowrap": "^"}
DASH = {"Task-1 FDON": "-", "Deepened FDON": "--", "Deepened FDON-nowrap": ":"}
PARAMS = {"Task-1 FDON": "360K", "Deepened FDON": "886K",
          "Deepened FDON-nowrap": "619K"}

FIG1 = os.path.join(FIG, "mg_noisefree_closed10roll_3models")
FIG2 = os.path.join(FIG, "mg_noisefree_closed10roll_3models_trajectories")
OUT_JSON = os.path.join(RES, "closed10_3models_summary.json")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.6,
    "figure.dpi": 110,
    "pdf.fonttype": 42,
})


def load_all():
    cur = np.load(os.path.join(RES, "closed10_nrmse_curves.npz"),
                  allow_pickle=True)
    arc = np.load(os.path.join(RES, "closed10_nrmse_curves_nowrap.npz"),
                  allow_pickle=True)
    z1 = np.load(os.path.join(RES, "closed10_attractor_rollouts.npz"),
                 allow_pickle=True)
    z2 = np.load(os.path.join(RES, "closed10_attractor_rollouts_nowrap.npz"),
                 allow_pickle=True)
    with open(os.path.join(RES, "closed10_attractor_metrics.json"),
              encoding="utf-8") as f:
        m1 = json.load(f)
    with open(os.path.join(RES, "closed10_attractor_metrics_nowrap.json"),
              encoding="utf-8") as f:
        m2 = json.load(f)

    # The two runs must share everything except the second (contrast) model.
    for k in ("starts", "edges", "occupancy", "density", "ref_cloud",
              "truth", "pred_main", "tail_main"):
        assert np.array_equal(z1[k], z2[k]), f"frozen mismatch: {k}"
    assert np.array_equal(cur["mean_main"], arc["mean_main"])
    assert np.array_equal(cur["vpt_main_per"], arc["vpt_main_per"])
    print("[check] reference cloud, truth, Task-1 curves: identical in both runs")

    d = dict(cur=cur, arc=arc, z1=z1, z2=z2, m1=m1, m2=m2)
    d["mean_nrmse"] = {
        "Task-1 FDON": cur["mean_main"],
        "Deepened FDON": cur["mean_alt"],
        "Deepened FDON-nowrap": arc["mean_alt"],
    }
    # vpt_*_agg is already in LS; vpt_*_per is stored in steps.
    d["vpt_per"] = {
        "Task-1 FDON": cur["vpt_main_per"] / LS,
        "Deepened FDON": cur["vpt_alt_per"] / LS,
        "Deepened FDON-nowrap": arc["vpt_alt_per"] / LS,
    }
    d["vpt_agg"] = {
        "Task-1 FDON": cur["vpt_main_agg"],
        "Deepened FDON": cur["vpt_alt_agg"],
        "Deepened FDON-nowrap": arc["vpt_alt_agg"],
    }
    d["pred"] = {
        "Task-1 FDON": (z1["tail_main"], z1["pred_main"]),
        "Deepened FDON": (z1["tail_alt"], z1["pred_alt"]),
        "Deepened FDON-nowrap": (z2["tail_alt"], z2["pred_alt"]),
    }
    d["metric_key"] = {
        "Task-1 FDON": (m1, "task1_FDON"),
        "Deepened FDON": (m1, "deepened_FDON_wrap"),
        "Deepened FDON-nowrap": (m2, "deepened_FDON_nowrap"),
    }
    return d


def embed(tail, pred):
    """tail (...,30) + pred (...,1960) -> (N,2) lag-30 delay point cloud."""
    seq = np.concatenate([tail, pred], axis=-1)
    return np.stack([seq[..., LAG:], seq[..., :-LAG]], axis=-1).reshape(-1, 2)


def panel_style(ax, title):
    ax.set_title(title, fontweight="bold", pad=7)
    ax.grid(alpha=0.22, lw=0.6)


def draw_density(ax, density):
    Hm = np.ma.masked_where(density < 1, density)
    ax.imshow(Hm.T, origin="lower",
              extent=[BOX_LO, BOX_HI, BOX_LO, BOX_HI],
              cmap="Greys", norm=LogNorm(vmin=1, vmax=float(density.max())),
              interpolation="nearest", aspect="auto", zorder=0, alpha=0.40)
    ax.set_xlim(FRAME_LO, FRAME_HI)
    ax.set_ylim(FRAME_LO, FRAME_HI)
    ax.set_xlabel("x(t)")
    ax.set_ylabel("x(t-30)")


def make_figure1(d, clouds, orbit, summary):
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.8))
    A, B, C, D = axes.ravel()

    # (A) ground truth attractor + all three model clouds in ONE frame -------
    draw_density(A, d["z1"]["density"])
    A.plot(orbit[:, 0], orbit[:, 1], color=TRUTH_BLUE, lw=0.4, alpha=0.30,
           zorder=2, label="one true orbit (1500 steps)")
    # The three clouds are almost geometrically identical, so density
    # contours would simply overplot each other. Three translucent coloured
    # subsamples on the true density are the honest, readable representation.
    rng = np.random.default_rng(2025)
    for zi, name in enumerate(ORDER):
        E = clouds[name]
        E = E[np.isfinite(E).all(axis=1)]
        sub = E[rng.choice(len(E), 900, replace=False)]
        A.scatter(sub[:, 0], sub[:, 1], s=6.5, c=[COL[name]], alpha=0.72,
                  linewidths=0, marker=MARK[name], rasterized=True,
                  zorder=3 + zi)
    handles = [
        Line2D([], [], color="#777777", lw=5, alpha=0.5,
               label="true attractor (log density)"),
        Line2D([], [], color=TRUTH_BLUE, lw=1.2, label="true orbit"),
    ] + [Line2D([], [], color=COL[n], lw=0, marker=MARK[n], ms=4.5,
                 label=n) for n in ORDER]
    A.legend(handles=handles, frameon=True, framealpha=0.90,
             loc="upper left", fontsize=6.8, borderpad=0.35,
             labelspacing=0.28, handlelength=1.5)
    txt = "2D on-support (red / purple / green): " + " / ".join(
        f"{summary['models'][n]['on_2d'] * 100:.2f}%" for n in ORDER)
    A.text(0.97, 0.03, txt, transform=A.transAxes, ha="right", va="bottom",
           fontsize=7.0, color="#222222",
           bbox=dict(fc="white", ec="none", alpha=0.88, pad=2.5))
    panel_style(A, "(A) Ground truth attractor and all three 10-roll clouds")

    # (B) stepwise NRMSE, three models on one axis --------------------------
    tt = np.arange(1, TOTAL + 1) / LS
    for n in ORDER:
        B.plot(tt, d["mean_nrmse"][n], color=COL[n], lw=1.75, label=n,
               zorder=3)
    for eps in THRESHOLDS:
        B.axhline(eps, color="#999999", lw=0.9, ls=(0, (4, 3)), alpha=0.75,
                  zorder=1)
        B.text(0.988, eps + 0.012, f"$\\varepsilon$={eps:g}",
               transform=B.get_yaxis_transform(), ha="right", va="bottom",
               fontsize=7.2, color="#555555",
               bbox=dict(fc="white", ec="none", alpha=0.78, pad=0.8))
    B.set_xlabel("prediction time t / LS")
    B.set_ylabel("mean NRMSE (16 test trajectories)")
    B.set_xlim(0, TOTAL / LS)
    B.set_ylim(0, 1.12)
    B.legend(frameon=False, loc="upper left", fontsize=7.6)
    panel_style(B, "(B) Pointwise error growth: three models, one axis")

    # (C) per-trajectory VPT, three models x four thresholds ----------------
    xs = np.arange(len(THRESHOLDS))
    w = 0.25
    for k, n in enumerate(ORDER):
        v = d["vpt_per"][n]
        mu, sd = v.mean(axis=1), v.std(axis=1, ddof=1)
        bars = C.bar(xs + (k - 1) * w, mu, w, color=COL[n], label=n,
                     yerr=sd, capsize=2.5,
                     error_kw=dict(lw=0.9, ecolor="#444444"), zorder=3)
        for bar, m, s in zip(bars, mu, sd):
            C.text(bar.get_x() + bar.get_width() / 2, m + s + 0.16,
                   f"{m:.2f}", ha="center", va="bottom", rotation=90,
                   fontsize=6.6, color="#333333")
    C.axhline(TOTAL / LS, color="#666666", lw=1.0, ls=(0, (3, 3)),
              label="horizon 9.8 LS", zorder=2)
    C.set_xticks(xs)
    C.set_xticklabels([f"{e:g}" for e in THRESHOLDS])
    C.set_xlabel("NRMSE threshold $\\varepsilon$")
    C.set_ylabel("per-trajectory VPT (LS)")
    C.set_ylim(0, 10.6)
    C.set_xlim(-0.55, 3.55)
    C.legend(frameon=False, loc="upper left", fontsize=7.4, ncol=1)
    panel_style(C, "(C) Valid prediction time: three models, four thresholds")

    # (D) geometry stays lawful, roll by roll (log axis) --------------------
    xr = np.arange(1, N_ROLLS + 1)
    for n in ORDER:
        mm, key = d["metric_key"][n]
        off = [(1 - p["on_2d"]) * 100 for p in mm[key]["per_roll"]]
        D.plot(xr, np.maximum(off, 0.02), color=COL[n], lw=1.8,
               marker=MARK[n], ms=4.2, label=n, zorder=4)
    ctrls = d["m1"]["negative_controls"]
    sh = (1 - ctrls["time_shuffled_prediction"]["on_2d"]) * 100
    ga = (1 - ctrls["iid_gaussian_same_mean_std"]["on_2d"]) * 100
    D.axhline(sh, color="#b15928", lw=1.2, ls=(0, (5, 2)), zorder=2)
    D.axhline(ga, color="#6a3d9a", lw=1.2, ls=(0, (2, 2)), zorder=2)
    D.set_xlim(0.6, 12.4)
    D.annotate(f"shuffled {sh:.0f}% off", xy=(10.0, sh),
               xytext=(10.35, sh * 0.55), fontsize=7.0, color="#b15928",
               va="center",
               arrowprops=dict(arrowstyle="-", color="#b15928", lw=0.8))
    D.annotate(f"iid-Gaussian {ga:.0f}% off", xy=(10.0, ga),
               xytext=(10.35, ga * 1.50), fontsize=7.0, color="#6a3d9a",
               va="center",
               arrowprops=dict(arrowstyle="-", color="#6a3d9a", lw=0.8))
    D.plot([1], [0.02], marker="v", color="#888888", ms=6, linestyle="",
           label="true test cloud (0% off, drawn at floor)", zorder=5)
    D.set_yscale("log")
    D.set_ylim(0.02, 90)
    D.set_xticks(xr)
    D.set_xlabel("closed-loop roll index (1 roll = 0.98 LS)")
    D.set_ylabel("OFF the true 2D support (%)  [log]")
    D.legend(frameon=True, framealpha=0.92, loc="upper left", fontsize=7.0)
    panel_style(D, "(D) Off-support fraction: no late drift for any model")

    fig.subplots_adjust(left=0.070, right=0.978, top=0.905, bottom=0.185,
                        wspace=0.26, hspace=0.38)
    fig.suptitle(
        "Noise-free MG | ground truth and three FDON variants in one comparison "
        "(10 closed-loop rolls = 9.8 LS)",
        fontsize=12.3, fontweight="bold", y=0.972)
    fig.text(0.5, 0.128,
             "Protocol: 16 fresh zero-shot test trajectories x 10 origins x 10 "
             "closed-loop rolls (1960 steps = 9.8 LS), no clamping, no "
             "ground-truth re-injection.",
             ha="center", fontsize=7.8, color="#444444")
    fig.text(0.5, 0.093,
             "A: grey = true attractor log-density in (x(t), x(t-30)); coloured "
             "dots = random subsamples of each model cloud, all on the same "
             "axes. B/C: mean over 16 trajectories, VPT error bars = sample "
             "s.d., 100% of rollouts finite.",
             ha="center", fontsize=7.8, color="#444444")
    fig.text(0.5, 0.058,
             "D: on-support = a 160x160 cell with >= 3 true points; dashed "
             "lines = marginal-preserving negative controls. Parameter counts: "
             "Task-1 FDON 360K, Deepened FDON 886K, Deepened FDON-nowrap 619K.",
             ha="center", fontsize=7.8, color="#444444")
    fig.text(0.5, 0.026,
             "Every panel puts the ground truth and all three models on the "
             "same axes; the two archived runs share the same reference cloud, "
             "test set and Task-1 FDON predictions.",
             ha="center", fontsize=7.8, color="#444444")
    return fig


def make_figure2(d, i0, j0, late_val):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    windows = [(0, 2 * LS, "(A) Early window: 0-2 LS (tracks the truth)"),
               (TOTAL - int(2.2 * LS), TOTAL,
                "(B) Late window: 7.6-9.8 LS (phase decorrelated)")]
    for ax, (lo, hi, title) in zip(axes, windows):
        t = np.arange(lo, hi) / LS
        ax.plot(t, d["z1"]["truth"][i0, j0, lo:hi], color=TRUTH_BLUE,
                lw=1.9, alpha=0.95, label="ground truth", zorder=2)
        for n in ORDER:
            _, p = d["pred"][n]
            ax.plot(t, p[i0, j0, lo:hi], color=COL[n], lw=1.15,
                    ls=DASH[n], alpha=0.90, label=n, zorder=3)
        ax.set_xlabel("prediction time t / LS")
        ax.set_ylabel("x(t)")
        ax.set_xlim(lo / LS, hi / LS)
        ax.legend(frameon=True, framealpha=0.92, loc="upper right",
                  fontsize=7.5, ncol=2)
        panel_style(ax, title)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.855, bottom=0.235,
                        wspace=0.20)
    fig.suptitle(
        "Noise-free MG | one representative 10-roll trajectory: "
        "ground truth versus all three FDON variants",
        fontsize=12.0, fontweight="bold", y=0.965)
    fig.text(0.5, 0.135,
             f"The trajectory is the MEDIAN of the 160 rollouts by late-horizon "
             f"NRMSE (trajectory {i0}, origin {j0}, late NRMSE {late_val:.2f}); "
             "it is not cherry-picked. Both panels show the same three model "
             "predictions at different times.",
             ha="center", fontsize=8.3, color="#444444")
    fig.text(0.5, 0.090,
             "The forecasts keep the correct amplitude and oscillation "
             "frequency but lose pointwise phase, while remaining on the true "
             "attractor (see Fig. C1).",
             ha="center", fontsize=8.3, color="#444444")
    return fig


def main():
    d = load_all()
    clouds = {n: embed(*d["pred"][n]) for n in ORDER}
    seq_t = np.concatenate([d["z1"]["tail_main"][0, 0],
                            d["z1"]["truth"][0, 0]])
    orbit = np.stack([seq_t[LAG:], seq_t[:-LAG]], axis=1)[:1500]

    std = float(d["cur"]["std_signal"])
    err = d["z1"]["pred_main"] - d["z1"]["truth"]
    late = np.sqrt(np.mean(err[..., -4 * HORIZON:] ** 2, axis=-1)) / std
    med = float(np.median(late))
    i0, j0 = np.unravel_index(int(np.argmin(np.abs(late - med))), late.shape)
    print(f"[representative] traj {i0}, origin {j0}: "
          f"late NRMSE {late[i0, j0]:.3f} (median {med:.3f})")

    # merged numeric summary -------------------------------------------------
    summary = {
        "protocol": {
            "system": "noise-free Mackey-Glass", "LS_steps": LS,
            "rolls": N_ROLLS, "roll_len": HORIZON, "total_steps": TOTAL,
            "n_test_trajs": 16, "n_origins": 10, "n_rollouts": 160,
            "embedding": "(x(t), x(t-30))", "lag": LAG,
            "support": "160x160 bins over [-0.5,2.5], >= 3 true points",
            "vpt_thresholds": THRESHOLDS,
            "vpt_convention": "per-trajectory first crossing; mean/s.d. over "
                              "16 test trajectories; censored at horizon",
        },
        "models": {},
        "negative_controls": d["m1"]["negative_controls"],
        "representative": {"traj": int(i0), "origin": int(j0),
                           "late_nrmse": float(late[i0, j0]),
                           "median_late_nrmse": med},
        "source_files": [
            "results/closed10_nrmse_curves.npz",
            "results/closed10_nrmse_curves_nowrap.npz",
            "results/closed10_attractor_rollouts.npz",
            "results/closed10_attractor_rollouts_nowrap.npz",
            "results/closed10_attractor_metrics.json",
            "results/closed10_attractor_metrics_nowrap.json",
        ],
    }
    for n in ORDER:
        mm, key = d["metric_key"][n]
        g = mm[key]["global_"]
        v = d["vpt_per"][n]
        summary["models"][n] = {
            "n_params_label": PARAMS[n],
            "on_2d": float(g["on_2d"]),
            "nn_norm": float(g["nn_norm"]),
            "ks": float(g["ks"]),
            "std_ratio": float(g["std_ratio"]),
            "range_1d": float(g["range_1d"]),
            "per_roll_off_support_pct": [
                float((1 - p["on_2d"]) * 100) for p in mm[key]["per_roll"]],
            "per_roll_mean_nrmse": [
                float(x) for x in mm["per_roll_mean_nrmse"][key]],
            "per_roll_pred_truth_corr": [
                float(x) for x in mm["per_roll_pred_truth_corr"][key]],
            "vpt_mean_ls": [float(x) for x in v.mean(axis=1)],
            "vpt_sd_ls": [float(x) for x in v.std(axis=1, ddof=1)],
            "vpt_agg_ls": [float(x) for x in d["vpt_agg"][n]],
        }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    f1 = make_figure1(d, clouds, orbit, summary)
    f2 = make_figure2(d, i0, j0, float(late[i0, j0]))
    for base, fig in ((FIG1, f1), (FIG2, f2)):
        fig.savefig(base + ".png", dpi=300)
        fig.savefig(base + ".pdf")
        plt.close(fig)
        print("[saved]", base + ".png / .pdf")
    print("[saved]", OUT_JSON)

    print("\n=== merged numbers ===")
    for n in ORDER:
        s = summary["models"][n]
        print(f"  {n:24s} on_2d={s['on_2d'] * 100:.2f}%  "
              f"nn/sigma={s['nn_norm']:.4f}  "
              f"VPT(0.5)={s['vpt_mean_ls'][2]:.2f}+-{s['vpt_sd_ls'][2]:.2f} LS  "
              f"roll10 NRMSE={s['per_roll_mean_nrmse'][-1]:.3f}")


if __name__ == "__main__":
    main()
