# -*- coding: utf-8 -*-
"""True MG attractor vs. 10-roll closed-loop clouds of two 1-LS models.

Question: do the autoregressive 10-roll predictions stay ON the true
Mackey-Glass attractor, or do they drift off / collapse / blow up?

Protocol is deliberately IDENTICAL to eval_closed10.py (same weights, same
fresh zero-shot test set, same 10 origins, same 196-step rolls, no clamping,
no re-injection of ground truth). Only the inference is replayed in order to
keep the predicted trajectories, which the frozen NRMSE file does not contain.
The replayed stepwise NRMSE is checked against the frozen curves.

Models
  main : Task-1 FDON (fdon.model.FDON, w256, 360,149 params, seed 2025)
         -- the paper's primary model.
  alt  : Deepened FDON (mg_model_wrap.FDONMGWrap, 886,486 params,
         seed 20261101), shown as a same-scale contrast only. It is the
         archived no-wrap FDONMG ("Deepened FDON-nowrap", 619,086 params)
         with the Task-1 in_fnn(256,256) / out_fnn(256) WRAPPERS attached and
         NOTHING else changed: same data, seed and training schedule
         (CUDA Graph accelerated), same 5x256 branch/trunk FNN and the same
         learnable Takens -> Fastformer -> zero-initialised residual proj
         (z = proj(att)+x) front end. It is NOT simply Task-1 FDON "with more
         layers": Task-1 FDON has single LINEAR branch/trunk, fixed tau=7,
         and a different training set / seed.
         (Display names follow the paper convention: FDON only, no
         wrapped / opt / mg1ls_full suffixes.)

Attractor geometry
  2D delay embedding E(t) = ( x(t), x(t-30) ), lag 30 as in eval_mg.py.
  Reference cloud  = all 16 x 20000 test steps (fresh trajectories).
  Support grid     = 160x160 bins over [-0.5, 2.5]; a cell is "on-attractor"
                     if it holds >= 3 reference points. This is much stricter
                     than a 1D amplitude check: points in the hole of the
                     loop, or with the wrong (x, x-30) geometry, are off.

Outputs
  figs/mg_noisefree_closed10roll_attractor.png / .pdf
  figs/mg_noisefree_closed10roll_attractor_timeseries.png / .pdf
  results/closed10_attractor_rollouts.npz   (frozen predicted trajectories)
  results/closed10_attractor_metrics.json   (global + per-roll metrics)
"""
import json
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_closed10 import (  # noqa: E402
    build_main, build_alt, closed_rolls,
    DATA, FIG, RES, LS, LOOKBACK, HORIZON, N_ROLLS, TOTAL,
    RED, BLUE, GREY,
)

LAG = 30                       # 2D attractor embedding delay (eval_mg.py)
BOX_LO, BOX_HI = -0.5, 2.5    # occupancy grid, wide enough for excursions
NB = 160
FRAME_LO, FRAME_HI = 0.30, 1.50   # plotting frame = physical MG band
OCC_THR = 3                    # >= 3 reference points define the support

MAIN_TAG = "task1_FDON"
ALT_TAG = "deepened_FDON_wrap"
FROZEN = os.path.join(RES, "closed10_nrmse_curves.npz")
OUT_NPZ = os.path.join(RES, "closed10_attractor_rollouts.npz")
OUT_JSON = os.path.join(RES, "closed10_attractor_metrics.json")
FIG1 = os.path.join(FIG, "mg_noisefree_closed10roll_attractor")
FIG2 = os.path.join(FIG, "mg_noisefree_closed10roll_attractor_timeseries")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 110,
})


# --------------------------------------------------------------------------
# data / geometry helpers
# --------------------------------------------------------------------------
def ref_cloud(trajs):
    """(x(t), x(t-30)) for every test step -> ground-truth attractor."""
    return np.concatenate([
        np.stack([t[LAG:], t[:-LAG]], axis=1) for t in trajs
    ], axis=0).astype(np.float32)


def embed_with_tail(tail, pred):
    """tail (N,30) + pred (N,TOTAL) -> (N*TOTAL, 2) delay point cloud."""
    seq = np.concatenate([tail, pred], axis=-1)      # (N_traj, N_origin, 30+T)
    return np.stack([seq[..., LAG:], seq[..., :-LAG]], axis=-1).reshape(-1, 2)


def build_support(ref):
    edges = np.linspace(BOX_LO, BOX_HI, NB + 1)
    H, _, _ = np.histogram2d(ref[:, 0], ref[:, 1], bins=[edges, edges])
    return edges, H, (H >= OCC_THR)


def finite2(E):
    return E[np.isfinite(E).all(axis=1)]


def support_mask(E, edges, occ):
    """Boolean: is each (x(t), x(t-30)) point inside the true support?"""
    ix = np.digitize(E[:, 0], edges) - 1
    iy = np.digitize(E[:, 1], edges) - 1
    ok = (ix >= 0) & (ix < NB) & (iy >= 0) & (iy < NB)
    out = np.zeros(len(E), dtype=bool)
    out[ok] = occ[ix[ok], iy[ok]]
    return out


def cloud_metrics(E, edges, occ, tree, ref_std, ref_vals, ref_lo, ref_hi):
    """How much of a predicted cloud lies on the true attractor support."""
    E = finite2(E)
    if E.size == 0:
        return dict(on_2d=0.0, nn_norm=np.inf, ks=1.0, range_1d=0.0,
                    std_ratio=0.0, mean_shift=np.inf, coverage=0.0,
                    off_frame=1.0, outside_grid=1.0, n=0)
    ix = np.digitize(E[:, 0], edges) - 1
    iy = np.digitize(E[:, 1], edges) - 1
    ok = (ix >= 0) & (ix < NB) & (iy >= 0) & (iy < NB)
    on = np.zeros(len(E), dtype=bool)
    on[ok] = occ[ix[ok], iy[ok]]
    hit = np.zeros_like(occ)
    hit[ix[ok], iy[ok]] = True
    q = E[::8]
    try:
        dd, _ = tree.query(q, k=1, workers=-1)
    except TypeError:
        dd, _ = tree.query(q, k=1)
    return dict(
        on_2d=float(on.mean()),
        nn_norm=float(np.mean(dd) / ref_std),
        ks=float(ks_2samp(E[::16, 0], ref_vals).statistic),
        range_1d=float(np.mean((E[:, 0] >= ref_lo) & (E[:, 0] <= ref_hi))),
        std_ratio=float(np.std(E[:, 0]) / ref_std),
        mean_shift=float(abs(np.mean(E[:, 0]) - np.mean(ref_vals)) / ref_std),
        coverage=float((hit & occ).sum() / max(occ.sum(), 1)),
        off_frame=float(np.mean((E[:, 0] < FRAME_LO) | (E[:, 0] > FRAME_HI) |
                                (E[:, 1] < FRAME_LO) | (E[:, 1] > FRAME_HI))),
        outside_grid=float(1.0 - ok.mean()),
        n=int(len(E)),
    )


# --------------------------------------------------------------------------
# replay the exact eval_closed10.py protocol, but keep the trajectories
# --------------------------------------------------------------------------
@torch.no_grad()
def generate(model, x_loc, trajs, starts, device):
    n_t, n_s = len(trajs), len(starts)
    P = np.empty((n_t, n_s, TOTAL), np.float32)
    T = np.empty_like(P)
    TAIL = np.empty((n_t, n_s, LAG), np.float32)
    for i, t in enumerate(trajs):
        for j, s in enumerate(starts):
            s = int(s)
            P[i, j] = closed_rolls(model, x_loc, t, s, device)
            T[i, j] = t[s:s + TOTAL]
            TAIL[i, j] = t[s - LAG:s]
    return P, T, TAIL


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d = np.load(DATA, allow_pickle=True)
    trajs = d["trajs"].astype(np.float32)
    meta = json.loads(str(d["meta"]))
    std = float(np.std(trajs))
    Z = np.load(FROZEN)
    starts = Z["starts"].astype(int)
    x_loc = torch.arange(HORIZON, dtype=torch.float32, device=device).unsqueeze(1)
    print(f"[test] {trajs.shape} std={std:.5f} seed={meta['seed']}")
    print(f"[protocol] {N_ROLLS} rolls x {HORIZON} = {TOTAL} steps "
          f"({TOTAL/LS:.2f} LS), {len(starts)} origins x {len(trajs)} trajs")
    print(f"[starts] {starts}")

    info = {
        MAIN_TAG: dict(n_params=360149,
                       ckpt="mg_noisefree_w256_seed2025.pt",
                       tau="fixed (tau=7, no learnable delay)",
                       deeponet_head="WRAPPED DeepONet: in_fnn=(256,256), "
                                     "out_fnn=(256,), branch/trunk single "
                                     "linear layer p=256",
                       wrapped_front_end="Takens(fixed tau=7) -> Fastformer -> "
                                         "zero-init residual proj: YES"),
        ALT_TAG: dict(n_params=886486,
                      ckpt="deepened_FDON_wrap_seed20261101.pt",
                      tau="learnable (final value read from checkpoint)",
                      deeponet_head="WRAPPED classic deep DeepONet: "
                                    "in_fnn=(256,256), out_fnn=(256,) on top "
                                    "of branch/trunk 5x256 FNN",
                      wrapped_front_end="Takens(learnable tau) -> Fastformer -> "
                                        "zero-init residual proj (z = proj+x): YES",
                      note="Identical to the archived 'Deepened FDON-nowrap' "
                           "(619,086 params) in data, seed and schedule; the "
                           "ONLY difference is the added in/out FNN wrap. "
                           "Trained with CUDA Graph capture. NOT simply the "
                           "Task-1 FDON with more layers"),
    }
    # Read the final learnable tau from the new checkpoint (also when the
    # rollouts are served from cache and no model is built).
    _alt_ck = os.path.join(RES, info[ALT_TAG]["ckpt"])
    if os.path.exists(_alt_ck):
        _c = torch.load(_alt_ck, map_location="cpu", weights_only=False)
        if _c.get("tau") is not None:
            info[ALT_TAG]["tau"] = float(_c["tau"])
        del _c
    # Reuse the frozen rollouts whenever they already match this protocol,
    # so figure-only iterations never repeat the inference.
    shape = (len(trajs), len(starts), TOTAL)
    cached = None
    if os.path.exists(OUT_NPZ):
        try:
            z = np.load(OUT_NPZ)
            if (z["pred_main"].shape == shape and
                    np.array_equal(z["starts"], starts)):
                cached = z
        except (KeyError, ValueError, OSError):
            cached = None
    if cached is not None:
        print("[cache] reusing frozen 10-roll predictions (no inference)")
        pred = {MAIN_TAG: cached["pred_main"], ALT_TAG: cached["pred_alt"]}
        truth = {MAIN_TAG: cached["truth"], ALT_TAG: cached["truth"]}
        tail = {MAIN_TAG: cached["tail_main"], ALT_TAG: cached["tail_alt"]}
    else:
        pred, truth, tail = {}, {}, {}
        for tag, builder in ((MAIN_TAG, build_main), (ALT_TAG, build_alt)):
            m, npar, ck = builder(device)
            info[tag]["n_params"] = int(npar)
            print(f"[model] {tag}: params={npar:,}, tau={info[tag]['tau']}")
            P, T, TL = generate(m, x_loc, trajs, starts, device)
            pred[tag], truth[tag], tail[tag] = P, T, TL
            del m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---- consistency check against the frozen NRMSE curves -----------------
    print("\n[check] replayed stepwise NRMSE vs frozen eval_closed10 curves")
    for tag, key in ((MAIN_TAG, "mean_main"), (ALT_TAG, "mean_alt")):
        e = pred[tag] - truth[tag]
        e = np.where(np.isfinite(e), e, np.nan)
        rmse = np.sqrt(np.nanmean(e ** 2, axis=1)) / std      # (16, TOTAL)
        replay = np.nanmean(rmse, axis=0)
        diff = float(np.nanmax(np.abs(replay - Z[key])))
        print(f"  {tag:26s} max|diff| = {diff:.3e}  (expect ~0)")
        if diff > 1e-4:
            print("  WARNING: protocol mismatch, do not compare with VPT table")

    # ---- reference attractor ---------------------------------------------
    ref = ref_cloud(trajs)
    edges, H, occ = build_support(ref)
    ref_std = float(np.std(ref))
    ref_vals = ref[::16, 0].astype(np.float64)
    ref_lo, ref_hi = float(np.min(trajs)), float(np.max(trajs))
    print(f"\n[attractor] ref points={len(ref):,} std={ref_std:.5f} "
          f"x range=[{ref_lo:.4f},{ref_hi:.4f}] "
          f"occupied cells={occ.sum():,} / {NB*NB:,} "
          f"({100*occ.mean():.1f}% of grid)")
    tree = cKDTree(ref[::4])

    # ---- negative controls: is the 2D support test discriminative? --------
    # Shuffling each predicted series in time preserves the 1D marginal
    # exactly but destroys the (x(t), x(t-30)) geometry. An iid Gaussian
    # with the same mean/std is a second, distribution-only control.
    rng = np.random.default_rng(0)
    sh = pred[MAIN_TAG].reshape(-1, TOTAL).copy()
    for row in sh:
        rng.shuffle(row)
    sh = sh.reshape(trajs.shape[0], len(starts), TOTAL)
    gauss = rng.normal(float(np.mean(trajs)), std,
                       size=(trajs.shape[0], len(starts), TOTAL)).astype(np.float32)
    controls = {}
    for lab, seq in (("time_shuffled_prediction", sh),
                     ("iid_gaussian_same_mean_std", gauss)):
        Ec = embed_with_tail(tail[MAIN_TAG], seq)
        controls[lab] = cloud_metrics(Ec, edges, occ, tree, ref_std,
                                      ref_vals, ref_lo, ref_hi)
        print(f"[control] {lab:28s} on-2D = "
              f"{controls[lab]['on_2d']*100:5.1f}%   "
              f"1D in-range = {controls[lab]['range_1d']*100:5.1f}%   "
              f"nn/std = {controls[lab]['nn_norm']:.4f}")

    # ---- global + per-roll metrics ---------------------------------------
    per_roll_nrmse, per_roll_corr = {}, {}
    for tag in (MAIN_TAG, ALT_TAG):
        per_roll_nrmse[tag] = [float(v) for v in
                               Z["mean_" + ("main" if tag == MAIN_TAG else "alt")]
                               .reshape(N_ROLLS, HORIZON).mean(axis=1)]
        per_roll_corr[tag] = []
        for r in range(N_ROLLS):
            a = pred[tag][:, :, r * HORIZON:(r + 1) * HORIZON].ravel()
            b = truth[tag][:, :, r * HORIZON:(r + 1) * HORIZON].ravel()
            per_roll_corr[tag].append(float(np.corrcoef(a, b)[0, 1]))
    print("\n[decoupling] per-roll mean NRMSE (Task-1 FDON / Deepened FDON):")
    print("  " + "  ".join(
        f"{a:.2f}/{b:.2f}" for a, b in
        zip(per_roll_nrmse[MAIN_TAG], per_roll_nrmse[ALT_TAG])))
    print("[decoupling] per-roll pred-truth correlation (Task-1 / Deepened):")
    print("  " + "  ".join(
        f"{a:+.2f}/{b:+.2f}" for a, b in
        zip(per_roll_corr[MAIN_TAG], per_roll_corr[ALT_TAG])))

    metrics = dict(negative_controls=controls,
                   per_roll_mean_nrmse=per_roll_nrmse,
                   per_roll_pred_truth_corr=per_roll_corr,
                   protocol=dict(
        test_set=f"fresh zero-shot {trajs.shape[0]} trajs x {trajs.shape[1]} "
                 f"(seed {meta['seed']})",
        n_rolls=N_ROLLS, roll_len=HORIZON, total_steps=TOTAL,
        n_origins=len(starts), LS=LS, lag=LAG,
        embedding="(x(t), x(t-30))",
        support=f"{NB}x{NB} bins over [{BOX_LO},{BOX_HI}], cell counted "
                f"on-attractor if >= {OCC_THR} reference points",
        models=info,
    ))
    clouds = {}
    metrics["ground_truth_reference"] = {}
    E_true = embed_with_tail(tail[MAIN_TAG], truth[MAIN_TAG])
    metrics["ground_truth_reference"]["global"] = cloud_metrics(
        E_true, edges, occ, tree, ref_std, ref_vals, ref_lo, ref_hi)
    for tag in (MAIN_TAG, ALT_TAG):
        E = embed_with_tail(tail[tag], pred[tag])
        clouds[tag] = E
        g = cloud_metrics(E, edges, occ, tree, ref_std, ref_vals, ref_lo, ref_hi)
        Ecube = E.reshape(trajs.shape[0], len(starts), TOTAL, 2)
        per = []
        for r in range(N_ROLLS):
            Er = Ecube[:, :, r * HORIZON:(r + 1) * HORIZON, :].reshape(-1, 2)
            per.append(cloud_metrics(Er, edges, occ, tree, ref_std,
                                     ref_vals, ref_lo, ref_hi))
        metrics[tag] = dict(global_=g, per_roll=per)
        print(f"\n[{tag}]")
        print(f"  on-attractor(2D support) = {g['on_2d']*100:6.2f}%   "
              f"nn_dist/std = {g['nn_norm']:.4f}   KS = {g['ks']:.4f}")
        print(f"  1D amplitude in range    = {g['range_1d']*100:6.2f}%   "
              f"std ratio = {g['std_ratio']:.4f}   "
              f"mean shift = {g['mean_shift']:.4f}")
        print(f"  support coverage         = {g['coverage']*100:6.2f}%   "
              f"off-frame = {g['off_frame']*100:5.2f}%   "
              f"outside grid = {g['outside_grid']*100:5.2f}%")
        print("  per-roll on-2D  " + " ".join(
            f"{p['on_2d']*100:5.1f}" for p in per))
        print("  per-roll nn/std " + " ".join(
            f"{p['nn_norm']:5.3f}" for p in per))
        print("  per-roll stdrat " + " ".join(
            f"{p['std_ratio']:5.3f}" for p in per))

    print(f"\n[truth sanity] on-2D = "
          f"{metrics['ground_truth_reference']['global']['on_2d']*100:.2f}%  "
          f"nn/std = {metrics['ground_truth_reference']['global']['nn_norm']:.4f}"
          f"  std_ratio = "
          f"{metrics['ground_truth_reference']['global']['std_ratio']:.4f}")

    # ---- freeze -----------------------------------------------------------
    np.savez_compressed(
        OUT_NPZ,
        starts=starts, LS=LS, lag=LAG, edges=edges, occupancy=occ,
        density=H, ref_cloud=ref[::8],
        pred_main=pred[MAIN_TAG], pred_alt=pred[ALT_TAG],
        truth=truth[MAIN_TAG], tail_main=tail[MAIN_TAG], tail_alt=tail[ALT_TAG],
    )
    with open(OUT_JSON, "w") as f:
        json.dump(metrics, f, indent=1, default=float)
    print(f"\nsaved: {OUT_NPZ}\nsaved: {OUT_JSON}")

    mean_curves = {MAIN_TAG: Z["mean_main"], ALT_TAG: Z["mean_alt"]}
    make_figure1(ref, edges, H, occ, clouds, metrics, ref_lo, ref_hi,
                 controls, mean_curves)
    make_figure2(tail, pred, truth, starts, edges, H, occ, clouds, metrics,
                 ref_lo, ref_hi, mean_curves, std)


# --------------------------------------------------------------------------
# Figure 1: attractor density, model clouds, quantitative panels
# --------------------------------------------------------------------------
def bg_attractor(ax, H, alpha=0.85):
    Hm = np.ma.masked_where(H < 1, H)
    ax.imshow(Hm.T, origin="lower", extent=[BOX_LO, BOX_HI, BOX_LO, BOX_HI],
              cmap="Greys", norm=LogNorm(vmin=1, vmax=float(H.max())),
              interpolation="nearest", zorder=0, aspect="auto", alpha=alpha)


def panel_style(ax, title):
    ax.set_xlim(FRAME_LO, FRAME_HI)
    ax.set_ylim(FRAME_LO, FRAME_HI)
    ax.set_xlabel("x(t)")
    ax.set_ylabel("x(t-30)")
    ax.set_title(title, fontweight="bold", pad=7)
    ax.set_xticks([0.4, 0.7, 1.0, 1.3])
    ax.set_yticks([0.4, 0.7, 1.0, 1.3])
    ax.set_aspect("equal", adjustable="box")
    for s in ax.spines.values():
        s.set_linewidth(0.7)


def make_figure1(ref, edges, H, occ, clouds, M, ref_lo, ref_hi,
                 controls, mean_curves):
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 10.0))
    A, B, C = axes[0]
    D, E, F = axes[1]

    # (A) ground truth attractor ------------------------------------------
    bg_attractor(A, H, alpha=0.9)
    k = ref[:1200]
    A.plot(k[:, 0], k[:, 1], color="#1e90ff", lw=0.5, alpha=0.40,
           zorder=2, label="one true orbit (1200 steps)")
    panel_style(A, "(A) True MG attractor (reference)")
    A.text(0.03, 0.03,
           f"16 x 20000 test steps\nsupport = [{ref_lo:.3f}, {ref_hi:.3f}]\n"
           f"lag = {LAG} steps, dt = 1",
           transform=A.transAxes, va="bottom", fontsize=7.6, color="#333333",
           bbox=dict(fc="white", ec="none", alpha=0.82, pad=2))
    A.legend(frameon=False, loc="upper left", fontsize=7.5)

    # (B) / (C) model clouds ----------------------------------------------
    for ax, tag, col, lab in (
            (B, MAIN_TAG, RED, "(B) Task-1 FDON (360K)"),
            (C, ALT_TAG, BLUE, "(C) Deepened FDON (886K)")):
        bg_attractor(ax, H, alpha=0.38)
        Ec = finite2(clouds[tag])[::2]
        ax.scatter(Ec[:, 0], Ec[:, 1], s=0.22, c=[col], alpha=0.070,
                   linewidths=0, marker=".", rasterized=True, zorder=2)
        # Highlight the rare points that actually leave the true support.
        off = ~support_mask(Ec, edges, occ)
        ax.scatter(Ec[off, 0], Ec[off, 1], s=1.8, c=["#111111"],
                   alpha=0.45, linewidths=0, marker="o", rasterized=True,
                   zorder=3)
        g = M[tag]["global_"]
        panel_style(ax, lab + f"\n2D on-attractor {g['on_2d']*100:.1f}%  |  "
                    f"nn/std {g['nn_norm']:.3f}  |  KS {g['ks']:.3f}")
        ax.text(0.03, 0.03,
                f"off-support {(1-g['on_2d'])*100:.2f}%\n"
                f"off-frame {g['off_frame']*100:.1f}%\n"
                f"support coverage {g['coverage']*100:.1f}%",
                transform=ax.transAxes, va="bottom", fontsize=7.6,
                color="#222222",
                bbox=dict(fc="white", ec="none", alpha=0.82, pad=2))
        ax.legend(handles=[Line2D([], [], marker=".", ls="", color=col,
                                  ms=6, alpha=0.45,
                                  label="10-roll cloud (160 rollouts)"),
                           Line2D([], [], marker="o", ls="", color="#111111",
                                  ms=3.5, label="off-support points"),
                           Line2D([], [], color="#777777", lw=5, alpha=0.45,
                                  label="true attractor density")],
                  frameon=True, framealpha=0.88, loc="upper left", fontsize=7.2)

    # (D) per-roll OFF-support fraction, log axis -------------------------
    # The on-attractor rates of both models sit at 99-100 %, so on a linear
    # axis the two curves and the 100 % reference are indistinguishable.
    # Plotting the COMPLEMENT (fraction of points that leave the true 2D
    # support) on a log axis spreads them over three decades and also keeps
    # the negative controls in the same panel. Exact zeros (a roll with
    # 100 % on-support points) are clipped to the axis floor.
    xs = np.arange(1, N_ROLLS + 1)
    FLOOR = 0.02                       # % ; plotting floor for exact zeros
    truth_off = (1.0 - M["ground_truth_reference"]["global"]["on_2d"]) * 100
    for tag, col, lab, mk in ((MAIN_TAG, RED, "Task-1 FDON", "o"),
                              (ALT_TAG, BLUE, "Deepened FDON", "s")):
        raw = [(1 - p["on_2d"]) * 100 for p in M[tag]["per_roll"]]
        y = [max(v, FLOOR) for v in raw]
        D.plot(xs, y, color=col, lw=1.9, marker=mk, ms=4.5, label=lab,
               zorder=4)
    sh_off = (1 - controls["time_shuffled_prediction"]["on_2d"]) * 100
    g_off = (1 - controls["iid_gaussian_same_mean_std"]["on_2d"]) * 100
    D.axhline(sh_off, color="#b15928", lw=1.1, ls=(0, (5, 2)),
              label=f"shuffled control ({sh_off:.0f}% off)")
    D.axhline(g_off, color="#6a3d9a", lw=1.1, ls=(0, (2, 2)),
              label=f"iid-Gaussian control ({g_off:.0f}% off)")
    D.scatter([0.55], [FLOOR * 1.06], marker="v", color="#888888", s=30,
              clip_on=False, zorder=5,
              label=f"true test cloud ({truth_off:.2f}% off, at floor)")
    D.set_title("(D) Fraction OFF the true 2D support (log scale)",
                fontweight="bold", pad=7)
    D.set_xlabel("closed-loop roll index")
    D.set_ylabel("OFF-support fraction (%)  [log scale]")
    D.set_xticks(xs)
    D.set_xlim(0.4, 10.6)
    D.set_yscale("log")
    D.set_ylim(FLOOR * 0.85, 130)
    D.set_yticks([0.02, 0.1, 1, 10, 100])
    D.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    D.grid(alpha=0.25, lw=0.6, which="both")
    D.legend(frameon=True, framealpha=0.92, loc="lower left",
             fontsize=7.0, ncol=1)

    # (E) per-roll nearest-neighbour distance -------------------------------
    for tag, col, lab, mk in ((MAIN_TAG, RED, "Task-1 FDON", "o"),
                              (ALT_TAG, BLUE, "Deepened FDON", "s")):
        y = [p["nn_norm"] for p in M[tag]["per_roll"]]
        E.plot(xs, y, color=col, lw=1.9, marker=mk, ms=4.5, label=lab)
    E.axhline(M["ground_truth_reference"]["global"]["nn_norm"],
              color="#888888", lw=1.0, ls=":", label="true test cloud")
    E.set_title("(E) Distance to nearest true attractor point",
                fontweight="bold", pad=7)
    E.set_xlabel("closed-loop roll index")
    E.set_ylabel("mean NN distance / std(reference)")
    E.set_xticks(xs)
    E.set_ylim(0.0020, 0.0076)
    E.grid(alpha=0.25, lw=0.6)
    E.legend(frameon=True, framealpha=0.9, loc="upper left", fontsize=7.5)

    # (F) marginal distribution of x ---------------------------------------
    bins = np.linspace(0.20, 1.60, 90)
    F.hist(ref[::8, 0], bins=bins, density=True, histtype="stepfilled",
           color="#bbbbbb", alpha=0.65, label="true attractor")
    for tag, col, lab in ((MAIN_TAG, RED, "Task-1 FDON"),
                          (ALT_TAG, BLUE, "Deepened FDON")):
        v = finite2(clouds[tag])[::4, 0]
        F.hist(v, bins=bins, density=True, histtype="step", color=col,
               lw=1.6, label=lab)
    F.axvspan(ref_lo, ref_hi, color="#1e90ff", alpha=0.055, lw=0)
    F.set_title("(F) Marginal distribution of x(t)",
                fontweight="bold", pad=7)
    F.set_xlabel("x(t)  [shaded band = true support]")
    F.set_ylabel("density")
    F.set_xlim(0.20, 1.60)
    F.legend(frameon=False, loc="upper right", fontsize=7.8)
    F.grid(alpha=0.2, lw=0.6)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.900, bottom=0.235,
                        wspace=0.28, hspace=0.42)
    fig.suptitle(
        "MG noise-free | true attractor vs. 10-roll closed-loop predictions "
        "(1960 steps = 9.8 LS)", fontsize=12.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.178,
             "Phase plane: ( x(t), x(t-30) ). Grey = log-density of the true "
             "attractor from 16 fresh zero-shot test trajectories; "
             "coloured haze = 16 trajs x 10 origins x 10 rolls, no clamping, "
             "no ground-truth re-injection. Black dots = points off the support.",
             ha="center", fontsize=8.0, color="#444444")
    fig.text(0.5, 0.135,
             "'On-attractor' is a 2D criterion: a point counts only if its "
             f"(x(t), x(t-30)) cell contains >= {OCC_THR} true points. "
             "Panel (D) shows its COMPLEMENT (OFF-support %) on a LOG axis, "
             "which separates the two ~99-100% model curves.",
             ha="center", fontsize=8.0, color="#444444")
    fig.text(0.5, 0.092,
             "Dashed lines in (D) are negative controls (1D marginal preserved, "
             "2D geometry destroyed); the grey triangle marks the true cloud "
             "at 0% off-support (axis floor). 1 roll = 196 steps = 0.98 LS.",
             ha="center", fontsize=8.0, color="#444444")
    fig.text(0.5, 0.049,
             "Deepened FDON = Deepened FDON-nowrap + in/out FNN wrap; being on "
             "the attractor does not imply pointwise fidelity (see Fig. 2D).",
             ha="center", fontsize=8.0, color="#444444")
    fig.savefig(FIG1 + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG1 + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {FIG1}.png / .pdf")


# --------------------------------------------------------------------------
# Figure 2: roll-coloured drift + representative time series
# --------------------------------------------------------------------------
def make_figure2(tail, pred, truth, starts, edges, H, occ, clouds, M,
                 ref_lo, ref_hi, mean_curves, std):
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 10.2))
    A, B, C, D = axes.ravel()
    cmap = plt.get_cmap("viridis")
    norm = Normalize(1, N_ROLLS)

    for ax, tag, lab in ((A, MAIN_TAG,
                          "(A) Task-1 FDON: drift over rolls"),
                         (B, ALT_TAG,
                          "(B) Deepened FDON: drift over rolls")):
        bg_attractor(ax, H, alpha=0.26)
        Ecube = clouds[tag].reshape(tail[tag].shape[0], tail[tag].shape[1],
                                    TOTAL, 2)
        for r in range(N_ROLLS):
            Er = finite2(Ecube[:, :, r * HORIZON:(r + 1) * HORIZON, :]
                         .reshape(-1, 2))[::8]
            ax.scatter(Er[:, 0], Er[:, 1], s=1.3, c=[cmap(norm(r + 1))],
                       alpha=0.55, linewidths=0, marker=".", rasterized=True,
                       zorder=2 + r * 0.01)
        panel_style(ax, lab)
        ax.legend(handles=[Line2D([], [], color="#777777", lw=5, alpha=0.35,
                                  label="true attractor density")],
                  frameon=False, loc="upper left", fontsize=7.8)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.30, 0.535, 0.42, 0.013])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("closed-loop roll index  (1 = first 196 steps, "
                 "10 = last 196 steps)", fontsize=8)
    cb.set_ticks(range(1, N_ROLLS + 1))
    cb.ax.tick_params(labelsize=7.5)

    # (C) a MEDIAN, not cherry-picked, 10-roll trajectory -------------------
    err = pred[MAIN_TAG] - truth[MAIN_TAG]
    late = np.sqrt(np.mean(err[..., -4 * HORIZON:] ** 2, axis=-1)) / std
    med = float(np.median(late))
    i0, j0 = np.unravel_index(int(np.argmin(np.abs(late - med))), late.shape)
    print(f"[representative] traj {i0}, origin {j0}: late-horizon "
          f"NRMSE={late[i0, j0]:.3f} (median {med:.3f})")
    tt = np.arange(1, TOTAL + 1) / LS
    C.axhspan(ref_lo, ref_hi, color="#1e90ff", alpha=0.07, lw=0,
              label=f"true support [{ref_lo:.2f}, {ref_hi:.2f}]")
    C.plot(tt, truth[MAIN_TAG][i0, j0], color="#333333", lw=0.9, alpha=0.85,
           label="ground truth", zorder=3)
    C.plot(tt, pred[MAIN_TAG][i0, j0], color=RED, lw=0.75, alpha=0.75,
           label="Task-1 FDON", zorder=2)
    C.plot(tt, pred[ALT_TAG][i0, j0], color=BLUE, lw=0.7, alpha=0.60,
           ls="--", label="Deepened FDON", zorder=1)
    for r in range(1, N_ROLLS):
        C.axvline(r * HORIZON / LS, color="#bbbbbb", lw=0.7, ls=":", alpha=0.7)
    C.set_title(f"(C) A median 10-roll trajectory (traj {i0}, origin {j0}, "
                f"late NRMSE {late[i0, j0]:.2f})",
                fontweight="bold", pad=7)
    C.set_xlabel("prediction time t / LS")
    C.set_ylabel("x(t)")
    C.set_xlim(0, TOTAL / LS)
    C.legend(frameon=True, framealpha=0.88, loc="upper right",
             fontsize=7.4, ncol=2)
    C.grid(alpha=0.2, lw=0.6)

    # (D) amplitude stays, pointwise accuracy does not ----------------------
    xs = np.arange(1, N_ROLLS + 1)
    D2 = D.twinx()
    for tag, col, lab, mk in ((MAIN_TAG, RED, "Task-1", "o"),
                              (ALT_TAG, BLUE, "Deepened", "s")):
        y = [p["std_ratio"] for p in M[tag]["per_roll"]]
        D.plot(xs, y, color=col, lw=1.9, marker=mk, ms=4.2,
               label=f"{lab}: amplitude std ratio")
        nr = mean_curves[tag].reshape(N_ROLLS, HORIZON).mean(axis=1)
        D2.plot(xs, nr, color=col, lw=1.4, ls=":", marker="x", ms=4,
                alpha=0.85, label=f"{lab}: mean stepwise NRMSE")
    D.axhline(1.0, color="#666666", lw=0.9, ls="--", alpha=0.8)
    D.set_title("(D) On-attractor geometry vs. pointwise accuracy",
                fontweight="bold", pad=7)
    D.set_xlabel("closed-loop roll index")
    D.set_ylabel("amplitude std ratio (solid, = 1 is exact)")
    D2.set_ylabel("mean stepwise NRMSE (dotted)", color="#555555")
    D2.tick_params(axis="y", labelsize=8, colors="#555555")
    D.set_ylim(0.94, 1.06)
    D2.set_ylim(0, 1.15)
    D.set_xticks(xs)
    D.grid(alpha=0.25, lw=0.6)
    h1, l1 = D.get_legend_handles_labels()
    h2, l2 = D2.get_legend_handles_labels()
    D.legend(h1 + h2, l1 + l2, frameon=True, framealpha=0.9,
             loc="lower right", fontsize=7.2, ncol=2)

    fig.subplots_adjust(left=0.065, right=0.950, top=0.900, bottom=0.190,
                        wspace=0.26, hspace=0.50)
    fig.suptitle(
        "MG noise-free | where the 10-roll trajectories go, roll by roll",
        fontsize=12.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.128,
             "Panels A/B: each of the 10 rolls coloured separately over the "
             "true attractor density; points outside the grey band are off the "
             "true 2D support. Panel C: dotted verticals mark roll boundaries; "
             "no clamping was applied.",
             ha="center", fontsize=8.0, color="#444444")
    fig.text(0.5, 0.088,
             "Panel D: the amplitude (and hence the attractor geometry) stays "
             "correct through all 10 rolls, while the pointwise NRMSE grows "
             "towards 1 -- the rollout becomes a valid-looking but "
             "phase-decorrelated orbit.",
             ha="center", fontsize=8.0, color="#444444")
    fig.text(0.5, 0.048,
             "'On the attractor' therefore means statistically / geometrically "
             "confined to the invariant set, NOT pointwise faithful. "
             "This is exactly why VPT must be judged with an error threshold.",
             ha="center", fontsize=8.0, color="#444444")
    fig.savefig(FIG2 + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG2 + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {FIG2}.png / .pdf")


if __name__ == "__main__":
    main()
