# -*- coding: utf-8 -*-
"""Closed-loop 10-roll VPT evaluation of the 1-LS MG models.

Primary model: Task-1 FDON (fdon.model.FDON, w256, 360,149 params,
seed 2025). This is the model used by the redefined task 3.
Reference model: Deepened FDON (mg_model_wrap.FDONMGWrap, 5x256 branch/trunk
PLUS the Task-1 in_fnn(256,256) / out_fnn(256) wrappers, 886,486 params,
seed 20261101). It is the archived no-wrap FDONMG ("Deepened FDON-nowrap",
619,086 params) with ONLY the wrap attached, retrained on identical data /
seed / schedule (CUDA Graph accelerated). Both models share the learnable
Takens -> Fastformer -> zero-initialised residual proj front end. It is shown
only as a same-scale contrast, never mixed into the primary result.

Protocol (identical to eval_closed6.py, extended from 6 to 10 rolls):
  test set   : old2/data/mg_test_closed.npz
               (16 fresh zero-shot trajs x 20000, seed 20261105)
  origins    : 10 equally spaced, non-overlapping starts per trajectory
  rollout    : real 196-step lookback, then 10 autoregressive rolls of 196
               steps = 1960 steps = 9.8 LS, no ground truth after the start
  metric     : stepwise NRMSE = per-step RMSE over the 10 origins divided by
               the global clean-signal std; mean +- std across 16 trajectories
  VPT        : thresholds 0.1 / 0.3 / 0.5 / 1.0, reported both on the
               aggregated mean curve (backwards-compatible with 6-roll) and
               per trajectory (mean +- std). A censored value means the curve
               never crossed the threshold within 9.8 LS.
  divergence : non-finite predictions are excluded from the RMSE mean and
               counted separately (finite fraction curve); for the VPT search
               a NaN step is treated as already beyond every threshold.

Outputs:
  figs/mg_noisefree_closed10roll_nrmse.png / .pdf
  figs/mg_noisefree_closed10roll_vpt.png   / .pdf
  results/closed10_nrmse_curves.npz
"""
import json
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)                       # mg_model_wrap (this folder)
sys.path.insert(0, ROOT)                       # fdon
sys.path.insert(0, os.path.join(HERE, "old2", "old"))   # archived mg_model

from fdon.model import FDON  # noqa: E402
from mg_model_wrap import FDONMGWrap  # noqa: E402

LS = 200
LOOKBACK = 196
HORIZON = 196
N_ROLLS = 10
TOTAL = N_ROLLS * HORIZON        # 1960 steps = 9.8 LS
M_STARTS = 10
THRESHOLDS = (0.1, 0.3, 0.5, 1.0)

DATA = os.path.join(HERE, "old2", "data", "mg_test_closed.npz")
CKPT_MAIN = os.path.join(ROOT, "case0_noisefree", "results",
                         "mg_noisefree_w256_seed2025.pt")
CKPT_ALT = os.path.join(HERE, "results",
                        "deepened_FDON_wrap_seed20261101.pt")
CKPT_6ROLL = os.path.join(HERE, "old2", "results",
                          "closed6_nrmse_curves.npz")
FIG = os.path.join(HERE, "figs")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

RED = "#d62728"
BLUE = "#1e90ff"
GREY = "#999999"
TH_COLORS = {0.1: "#9ecae1", 0.3: "#6baed6", 0.5: "#2171b5", 1.0: "#08306b"}


def build_main(device):
    ck = torch.load(CKPT_MAIN, map_location="cpu", weights_only=False)
    m = FDON()                     # defaults == w256 config
    m.load_state_dict(ck["state"])
    m.to(device).eval()
    return m, sum(p.numel() for p in m.parameters()), ck


def build_alt(device):
    """Deepened FDON: FDONMG (5x256, learnable tau) + Task-1 in/out FNN wrap."""
    ck = torch.load(CKPT_ALT, map_location="cpu", weights_only=False)
    c = ck["cfg"]
    m = FDONMGWrap(lookback=c["lookback"], horizon=c["horizon"], m=c["d"],
                   n_token=c["n_token"], tau_init=c["tau_init"],
                   learn_tau=c.get("learn_tau", True),
                   branch_hidden=tuple(c["branch_hidden"]),
                   trunk_hidden=tuple(c["trunk_hidden"]),
                   fast_opt=True, no_embed=c.get("no_embed", False),
                   no_fastformer=c.get("no_fastformer", False),
                   trunk_norm=True,
                   in_fnn=tuple(c.get("in_fnn", (256, 256))),
                   out_fnn=tuple(c.get("out_fnn", (256,))))
    m.load_state_dict(ck["state"])
    m.to(device).eval()
    return m, sum(p.numel() for p in m.parameters()), ck


@torch.no_grad()
def closed_rolls(model, x_loc, traj, start, device, n_rolls=N_ROLLS):
    """n_rolls autoregressive rolls from one real lookback window."""
    cur = np.ascontiguousarray(traj[start - LOOKBACK:start])
    preds = []
    for _ in range(n_rolls):
        xt = torch.from_numpy(cur)[None].to(device)
        pred = model(xt, x_loc).cpu().numpy()[0]
        preds.append(pred)
        cur = np.ascontiguousarray(pred.astype(np.float32))
    return np.concatenate(preds)


def finite_rmse(err, axis=0):
    """RMSE over finite entries only; also return the finite count."""
    ok = np.isfinite(err)
    e2 = np.where(ok, err ** 2, 0.0)
    cnt = np.sum(ok, axis=axis)
    out = np.sqrt(np.sum(e2, axis=axis) / np.maximum(cnt, 1))
    out = np.where(cnt > 0, out, np.nan)
    return out, cnt


def evaluate(model, x_loc, trajs, starts, std, device,
             n_rolls=N_ROLLS, total=TOTAL):
    """Return per-trajectory stepwise NRMSE curves + finite fractions."""
    curves, fracs = [], []
    for t in trajs:
        errs, cnts = [], []
        for s in starts:
            p = closed_rolls(model, x_loc, t, s, device, n_rolls=n_rolls)
            errs.append(p - t[s:s + total])
            cnts.append(np.isfinite(p))
        E = np.stack(errs, axis=0)              # (M_STARTS, TOTAL)
        C = np.stack(cnts, axis=0).astype(np.float64)
        rmse, cnt = finite_rmse(E, axis=0)
        curves.append(rmse / std)
        fracs.append(C.mean(axis=0))
    return np.stack(curves), np.stack(fracs)


def vpt_from_curve(curve, th):
    """First step whose NRMSE exceeds th; NaN counts as exceeded (diverged)."""
    c = np.where(np.isfinite(curve), curve, np.inf)
    idx = np.where(c > th)[0]
    return (int(idx[0]) + 1) if len(idx) else TOTAL


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d = np.load(DATA, allow_pickle=True)
    trajs = d["trajs"].astype(np.float32)
    meta = json.loads(str(d["meta"]))
    std = float(np.std(trajs))
    starts = np.linspace(LOOKBACK, trajs.shape[1] - TOTAL, M_STARTS).astype(int)
    x_loc = torch.arange(HORIZON, dtype=torch.float32, device=device).unsqueeze(1)
    print(f"[test set] {trajs.shape} std={std:.5f} seed={meta['seed']}")
    print(f"[protocol] {N_ROLLS} rolls x {HORIZON} = {TOTAL} steps "
          f"({TOTAL/LS:.2f} LS), {M_STARTS} origins x {len(trajs)} trajs")
    print(f"[starts] {starts}")

    models = {}
    for tag, builder in (("task1_FDON", build_main),
                         ("deepened_FDON_wrap", build_alt)):
        m, npar, ck = builder(device)
        print(f"[model] {tag}: params={npar:,} tau_final="
              f"{ck.get('tau', ck.get('cfg', {}).get('tau_init', 'n/a'))}")
        curves, fracs = evaluate(m, x_loc, trajs, starts, std, device)
        models[tag] = dict(curves=curves, fracs=fracs, n_params=npar)
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    main_tag = "task1_FDON"
    alt_tag = "deepened_FDON_wrap"
    c_main = models[main_tag]["curves"]
    c_alt = models[alt_tag]["curves"]
    mean_main = np.nanmean(c_main, axis=0)
    sd_main = np.nanstd(c_main, axis=0, ddof=1)
    mean_alt = np.nanmean(c_alt, axis=0)
    sd_alt = np.nanstd(c_alt, axis=0, ddof=1)
    frac_main = models[main_tag]["fracs"].mean(axis=0)

    # ---- consistency check: reproduce the frozen 6-roll result exactly ----
    # NOTE: the 10-roll run must use different origins (the last origin has to
    # leave 1960 steps of future), so its curve is NOT expected to equal the
    # frozen 6-roll curve. The valid check is to replay the ORIGINAL 6-roll
    # protocol (same origins, same 6 rolls) with the same weights.
    if os.path.exists(CKPT_6ROLL):
        z = np.load(CKPT_6ROLL)
        old_mean, old_starts = z["mean"], z["starts"]
        m_chk, _, _ = build_main(device)
        c6, _ = evaluate(m_chk, x_loc, trajs, old_starts, std, device,
                         n_rolls=6, total=6 * HORIZON)
        chk = np.nanmean(c6, axis=0)
        diff = float(np.nanmax(np.abs(old_mean - chk)))
        print(f"\n[check] replay frozen 6-roll protocol with same weights: "
              f"max |diff| = {diff:.6g}  (should be ~0)")
        print(f"[check] 6-roll origins  {old_starts}")
        print(f"[check] 10-roll origins {starts}  <- different by design, "
              f"curves are not a prefix match")
        del m_chk
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- report -----------------------------------------------------------
    print(f"\n=== {main_tag} (PRIMARY, Task-1 FDON) ===")
    for h in [100, 196, 392, 588, 784, 980, 1176, 1372, 1568, 1764, 1960]:
        print(f"  step {h:5d} ({h/LS:5.2f} LS): {mean_main[h-1]:.4f} "
              f"+- {sd_main[h-1]:.4f}   finite={frac_main[h-1]*100:.0f}%")
    print(f"  window NRMSE (per traj, mean+-std): "
          f"{np.nanmean(np.sqrt(np.nanmean(c_main**2, axis=1))):.4f} +- "
          f"{np.nanstd(np.sqrt(np.nanmean(c_main**2, axis=1)), ddof=1):.4f}")

    vpt = {}
    for tag, curves, mean in ((main_tag, c_main, mean_main),
                              (alt_tag, c_alt, mean_alt)):
        vpt[tag] = {}
        print(f"\n=== VPT [{tag}] ===")
        for th in THRESHOLDS:
            per = np.array([vpt_from_curve(c, th) for c in curves], dtype=float)
            agg = vpt_from_curve(mean, th)
            n_cen = int((per >= TOTAL).sum())
            censored = bool((per >= TOTAL).all())
            vpt[tag][th] = dict(per_traj=per, agg_step=agg,
                                agg_LS=agg / LS, per_mean_LS=per.mean() / LS,
                                per_std_LS=per.std(ddof=1) / LS,
                                censored=censored, n_censored=n_cen)
            print(f"  th={th:.1f}: aggregate {agg/LS:5.2f} LS | "
                  f"per-traj {per.mean()/LS:5.2f} +- {per.std(ddof=1)/LS:.2f} LS"
                  f" | censored {n_cen}/{len(per)}"
                  f"{'  (ALL CENSORED at 9.8 LS)' if censored else ''}")

    # ---- figure 1: stepwise NRMSE ----------------------------------------
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.6, 5.4),
                                   gridspec_kw=dict(wspace=0.26))
    xs = np.arange(1, TOTAL + 1)

    axA.set_title("(A) Task-1 FDON (360K): closed-loop 10 rolls",
                  fontsize=10, fontweight="bold", pad=8)
    for k in range(c_main.shape[0]):
        axA.plot(xs, c_main[k], lw=0.4, alpha=0.14, color=GREY)
    axA.fill_between(xs, mean_main - sd_main, mean_main + sd_main,
                     color=RED, alpha=0.20, label=r"$\pm 1$ std (16 test trajs)")
    axA.plot(xs, mean_main, lw=1.8, color=RED, label="mean stepwise NRMSE")
    for th in THRESHOLDS:
        c = TH_COLORS[th]
        axA.axhline(th, color=c, lw=1.0, ls="--", alpha=0.9)
        s = vpt[main_tag][th]["agg_step"]
        axA.plot([s], [th], marker="o", ms=5, color=c, zorder=6)
        # All four labels right-aligned at the end of their own threshold
        # line, so they can never collide with each other.
        axA.text(0.985, th + 0.022, f"{th:.1f} @ {s/LS:.2f} LS",
                 transform=axA.get_yaxis_transform(), ha="right", va="bottom",
                 fontsize=8.5, color=c, fontweight="bold",
                 path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    for r in range(1, N_ROLLS):
        axA.axvline(r * HORIZON, color="#cccccc", lw=0.7, ls=":", alpha=0.6)
    axA.set_ylabel("stepwise NRMSE")
    axA.set_xlim(0, TOTAL + 20)
    axA.set_ylim(0, 1.25)
    if frac_main.min() < 0.999:
        axA2 = axA.twinx()
        axA2.plot(xs, frac_main, lw=1.0, color="#7a7a7a", alpha=0.8,
                  ls=(0, (3, 2)))
        axA2.set_ylim(0, 1.05)
        axA2.set_ylabel("fraction of finite rollouts", color="#7a7a7a",
                        fontsize=9)
        axA2.tick_params(axis="y", labelsize=8, colors="#7a7a7a")
        div_note = "Grey dashed line (right axis): fraction of finite rollouts."
    else:
        div_note = "No numerical divergence: 100% of rollouts stayed finite."
    axA.legend(frameon=False, loc="upper left", fontsize=8)

    axB.set_title("(B) Same-scale contrast: Task-1 FDON vs Deepened FDON",
                  fontsize=10, fontweight="bold", pad=8)
    axB.plot(xs, mean_main, lw=1.9, color=RED, label="Task-1 FDON (360K)")
    axB.fill_between(xs, mean_main - sd_main, mean_main + sd_main,
                     color=RED, alpha=0.15)
    axB.plot(xs, mean_alt, lw=1.6, color=BLUE, ls="--",
             label="Deepened FDON (886K)")
    axB.fill_between(xs, mean_alt - sd_alt, mean_alt + sd_alt,
                     color=BLUE, alpha=0.12)
    for th in THRESHOLDS:
        axB.axhline(th, color=TH_COLORS[th], lw=0.9, ls="--", alpha=0.8)
    for r in range(1, N_ROLLS):
        axB.axvline(r * HORIZON, color="#cccccc", lw=0.7, ls=":", alpha=0.55)
    axB.set_ylabel("stepwise NRMSE (mean +- std)")
    axB.set_xlim(0, TOTAL + 20)
    axB.set_ylim(0, 1.25)
    axB.legend(frameon=False, loc="upper left", fontsize=8)

    for ax in (axA, axB):
        ax.set_xlabel("prediction step   [top axis: t / LS]")
        sec = ax.secondary_xaxis("top", functions=(lambda s: s / LS,
                                                   lambda t: t * LS))
        sec.tick_params(labelsize=8)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.76, bottom=0.20,
                        wspace=0.28)
    fig.suptitle("MG 1-LS closed-loop 10 rolls (1960 steps = 9.8 LS) | "
                 "fresh zero-shot test set, 10 origins x 16 trajectories",
                 fontsize=12, fontweight="bold", y=0.965)
    fig.text(0.5, 0.085,
             "NRMSE = per-step RMSE over origins / global clean std; "
             "1 LS = 200 steps. " + div_note
             + " Thresholds 0.1 / 0.3 / 0.5 / 1.0.",
             ha="center", fontsize=8.5, color="#555555")
    fig.text(0.5, 0.035,
             "Panel A: thin grey = individual test trajectories, red = mean "
             "+- 1 std. Dotted verticals mark the 10 roll boundaries.",
             ha="center", fontsize=8.5, color="#555555")
    fig.savefig(os.path.join(FIG, "mg_noisefree_closed10roll_nrmse.png"),
                dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "mg_noisefree_closed10roll_nrmse.pdf"),
                bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: VPT bar chart ------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    w = 0.34
    xpos = np.arange(len(THRESHOLDS))
    for j, (tag, col, lab) in enumerate((
            (main_tag, RED, "Task-1 FDON (360K) - primary"),
            (alt_tag, BLUE, "Deepened FDON (886K) - contrast"))):
        vals = [vpt[tag][th]["per_mean_LS"] for th in THRESHOLDS]
        errs = [vpt[tag][th]["per_std_LS"] for th in THRESHOLDS]
        bars = ax.bar(xpos + (j - 0.5) * w, vals, width=w, yerr=errs,
                      color=col, alpha=0.85, capsize=3, label=lab,
                      error_kw=dict(lw=1.0, ecolor="#444444"))
        for b, th, v, e in zip(bars, THRESHOLDS, vals, errs):
            cen = vpt[tag][th]["censored"]
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.16,
                    f"{v:.2f}{'^' if cen else ''}", ha="center", va="bottom",
                    fontsize=8.5, color="#222222")
    ax.axhline(TOTAL / LS, color="#666666", lw=1.0, ls=":", alpha=0.8)
    ax.text(len(THRESHOLDS) - 0.5, TOTAL / LS - 0.35, "horizon limit 9.8 LS",
            fontsize=8, color="#666666", ha="right")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"NRMSE < {th:.1f}" for th in THRESHOLDS])
    ax.set_ylabel("VPT (LS)")
    ax.set_ylim(0, 11.8)
    ax.set_title("Closed-loop 10-roll VPT: first threshold crossing",
                 fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.20)
    fig.text(0.5, 0.105,
             "Per-trajectory VPT (16 test trajs), mean +- std; censored runs "
             "are set to the 9.8 LS horizon limit; '^' = all censored.",
             ha="center", fontsize=8.5, color="#555555")
    fig.text(0.5, 0.055,
             "First-crossing VPT is noise-sensitive near NRMSE = 1.0: the mean "
             "curve oscillates between 0.88 and 0.98 after 7 LS.",
             ha="center", fontsize=8.5, color="#555555")
    fig.savefig(os.path.join(FIG, "mg_noisefree_closed10roll_vpt.png"),
                dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "mg_noisefree_closed10roll_vpt.pdf"),
                bbox_inches="tight")
    plt.close(fig)

    # ---- freeze ------------------------------------------------------------
    out = os.path.join(RES, "closed10_nrmse_curves.npz")
    save = dict(LS=LS, TOTAL=TOTAL, starts=starts, std_signal=std,
                thresholds=np.array(THRESHOLDS),
                curves_main=c_main, curves_alt=c_alt,
                mean_main=mean_main, std_main=sd_main,
                mean_alt=mean_alt, std_alt=sd_alt,
                finite_frac_main=frac_main,
                finite_frac_alt=models[alt_tag]["fracs"].mean(axis=0),
                vpt_main_agg=np.array([vpt[main_tag][th]["agg_LS"]
                                       for th in THRESHOLDS]),
                vpt_alt_agg=np.array([vpt[alt_tag][th]["agg_LS"]
                                      for th in THRESHOLDS]),
                vpt_main_per=np.array([vpt[main_tag][th]["per_traj"]
                                       for th in THRESHOLDS]),
                vpt_alt_per=np.array([vpt[alt_tag][th]["per_traj"]
                                      for th in THRESHOLDS]),
                protocol=np.array(json.dumps(dict(
                    test_set="fresh zero-shot 16 trajs x 20000 (seed 20261105)",
                    primary="mg_noisefree_w256_seed2025 (Task-1 FDON, 360149 params)",
                    contrast="deepened_FDON_wrap_seed20261101 (Deepened FDON, 886486 params, in/out FNN wrap)",
                    n_rolls=N_ROLLS, n_starts=M_STARTS,
                    nrmse="per-step RMSE over origins / global std, mean+-std across trajs",
                    thresholds=list(THRESHOLDS), skip=0,
                ))))
    np.savez_compressed(out, **save)
    print(f"\nsaved: {os.path.join(FIG, 'mg_noisefree_closed10roll_nrmse.png')}")
    print(f"saved: {os.path.join(FIG, 'mg_noisefree_closed10roll_vpt.png')}")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
