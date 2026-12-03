# -*- coding: utf-8 -*-
"""Deepened FDON-nowrap (5 closed-loop rolls) vs a RE-TRAINED windowed ESN.

Task-3 supplement 2, 2026-11-11. Companion to esn_vs_fdon/ (mg3ls_full,
called FDON_3ls, vs a whole-trajectory ESN over 3 rolls of 588 steps).

Models
------
Deepened FDON-nowrap : archived old2/old/results/mg1ls_full_seed20261101.pt
    FDONMG, 5x256 branch/trunk, learnable delay tau -> 7.2846,
    619,086 trainable params, NO in/out FNN wrap, L = H = 196 (1 LS).
    Loaded as-is, NOT re-trained (hence CUDA Graph is not involved).
ESN (window-refit)   : a NEW two-layer leaky DeepESN fitted here by
    esn_window_model.py. Every training sample is an independent 196-step
    real-history window warmed up from a zero reservoir state; the Ridge
    readout maps that terminal state to the next sample, and each window is
    then teacher-forced for a further 196 true steps so the readout is
    constrained on the states visited along the true trajectory (necessary,
    not sufficient, for stable autonomous rollout; no attractor-confinement
    guarantee, and exposure bias remains).
    Inference uses the SAME 196-step history. Reservoir equations, weight
    initialisation and Ridge readout are unchanged from the reference
    implementation; only the fit unit is changed from "whole trajectory,
    washout=588" to "window=196 + 196 teacher-forced steps".

Fairness (the reason for the re-fit)
------------------------------------
The previously frozen ESN was fitted on synchronised states (washout=588).
Giving it only 196 real steps at inference leaves the reservoir unsynchronised
and produces a spurious first-step error of ~1.7 instead of ~0.002. Re-fitting
on independent 196-step windows removes that train/test mismatch. Now BOTH
models consume exactly the same 196 real steps before each origin, use the
same mg_data.npz split (train 40 / val 4 / test 4), start at the same origins
and are scored on the same ground truth over 5 x 196 = 980 steps (4.9 LS).
No extra history, no future information and no cross-trajectory information
is available to either model at inference. Training budgets are NOT matched:
FDON-nowrap used 600 Adam epochs over 196,120 windows per epoch; the ESN uses
19,640 windows in one closed-form Ridge fit. "Fair" here means matched data,
inputs and scoring, not equal optimisation budgets.

Protocol B additionally uses the fresh zero-shot set old2/data/
mg_test_closed.npz (16 x 20000, seed 20261105) with the 10 origins frozen in
results/closed10_nrmse_curves_nowrap.npz, so the FDON-nowrap curve links
exactly to the archived 10-roll report.

Outputs (under this folder)
---------------------------
    results/esn_window_weights.npz          re-fitted ESN + Ridge evidence
    results/protocol.json                   locked protocol
    results/fdnowrap_vs_esn_5roll_curves.npz  frozen per-trajectory curves
    results/fdnowrap_vs_esn_5roll_metrics.json all reported numbers
    results/fdnowrap_vs_esn_run.log         run log
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # case2_midlongpred
OLD = os.path.join(ROOT, "old2", "old")          # archived FDONMG + data
ESNDIR = os.path.join(ROOT, "esn_vs_fdon")       # previous (synchronised) ESN
sys.path.insert(0, OLD)
sys.path.insert(0, ESNDIR)
sys.path.insert(0, HERE)

from mg_model import FDONMG              # noqa: E402
from esn_window_model import WindowDeepESN  # noqa: E402
from esn_model import DeepESNClosedLoop  # noqa: E402  (diagnostic only)

DATA_A = os.path.join(OLD, "data", "mg_data.npz")
DATA_B = os.path.join(ROOT, "old2", "data", "mg_test_closed.npz")
CKPT = os.path.join(OLD, "results", "mg1ls_full_seed20261101.pt")
OLD_ESN_WEIGHTS = os.path.join(ESNDIR, "results", "esn_weights.npz")
FROZEN10 = os.path.join(ROOT, "results", "closed10_nrmse_curves_nowrap.npz")
EVAL1 = os.path.join(OLD, "results", "eval_mg1ls_full_20261101.json")
RES = os.path.join(HERE, "results")
ESN_WEIGHTS = os.path.join(RES, "esn_window_weights.npz")

LS = 200
LOOKBACK = 196
HORIZON = 196
N_ROLLS = 5
TOTAL = N_ROLLS * HORIZON            # 980 steps = 4.90 LS
M_STARTS_A = 8
N_ROLLS_REF = 10
TOTAL_REF = N_ROLLS_REF * HORIZON    # 1960 steps = 9.80 LS
THRESHOLDS = (0.1, 0.3, 0.5, 1.0)
LOG_PATH = os.path.join(RES, "fdnowrap_vs_esn_run.log")

# Reference-implementation reservoir defaults; lookback is the FDON-nowrap
# look-back so the two models see identical inputs at every origin.
ESN_KW = dict(res_size1=500, res_size2=500, rho1=0.9, rho2=0.9,
              input_scale=1.0, inter_scale=1.0, alpha1=0.1, alpha2=0.1,
              lookback=LOOKBACK, seed=2025)
ESN_STRIDE = 40        # training-window sampling density (fit-time only)
ESN_BLOCK = 2048
TEACHER_STEPS = 196        # = FDON-nowrap horizon; true-value driven continuation
REG_LAMBDAS = (1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6)
WARMUP_GRID = (196, 300, 392, 500, 588)


def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


# ----------------------------------------------------------------------
def load_data_a():
    d = np.load(DATA_A, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    t32 = d["trajs"].astype(np.float32)
    n1, n2 = int(meta["n_train"]), int(meta["n_val"])
    assert t32.shape == (48, 20000), t32.shape
    assert int(meta["LS"]) == LS
    assert (n1, n2, int(meta["n_test"])) == (40, 4, 4)
    assert bool(np.all(d["idx_t_train"] < n1))
    assert bool(np.all((d["idx_t_val"] >= n1) & (d["idx_t_val"] < n1 + n2)))
    assert bool(np.all(d["idx_t_test"] >= n1 + n2))
    std = float(np.std(t32))
    log(f"[data A] {t32.shape} std={std:.6f} split=40/4/4 LS={LS} "
        f"| FDON-nowrap L=H=196, ESN window=196")
    return dict(trajs32=t32, trajs64=t32.astype(np.float64),
                test32=t32[44:48], test64=t32[44:48].astype(np.float64),
                train=t32[:n1].astype(np.float64),
                val=t32[n1:n1 + n2].astype(np.float64),
                std=std, meta=meta,
                starts=np.linspace(LOOKBACK, t32.shape[1] - TOTAL,
                                   M_STARTS_A).astype(int))


def load_data_b():
    d = np.load(DATA_B, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    t32 = d["trajs"].astype(np.float32)
    assert t32.shape == (16, 20000), t32.shape
    assert int(meta["seed"]) == 20261105
    std = float(np.std(t32))
    z = np.load(FROZEN10, allow_pickle=True)
    starts = np.asarray(z["starts"], dtype=int)
    assert abs(float(z["std_signal"]) - std) < 1e-5
    assert int(z["TOTAL"]) == TOTAL_REF
    log(f"[data B] {t32.shape} std={std:.6f} seed=20261105 | "
        f"10 archived starts, 10-roll replay -> first {TOTAL} steps")
    return dict(trajs32=t32, trajs64=t32.astype(np.float64),
                std=std, meta=meta, starts=starts,
                frozen_mean=np.asarray(z["mean_alt"], dtype=np.float64))


def build_fdon(device):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    c = ck["cfg"]
    assert int(c["lookback"]) == LOOKBACK and int(c["horizon"]) == HORIZON
    has_wrap = any(("in_fnn" in k) or ("out_fnn" in k) for k in ck["state"])
    assert not has_wrap, "this experiment must use the NO-WRAP checkpoint"
    model = FDONMG(lookback=c["lookback"], horizon=c["horizon"], m=c["d"],
                   n_token=c["n_token"], tau_init=c["tau_init"],
                   learn_tau=c.get("learn_tau", True),
                   branch_hidden=tuple(c["branch_hidden"]),
                   trunk_hidden=tuple(c["trunk_hidden"]),
                   fast_opt=True,
                   no_embed=c.get("no_embed", False),
                   no_fastformer=c.get("no_fastformer", False),
                   trunk_norm=True)
    model.load_state_dict(ck["state"], strict=True)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    x_loc = torch.arange(HORIZON, dtype=torch.float32,
                         device=device).unsqueeze(1)
    log(f"[FDON-nowrap] {os.path.basename(CKPT)} | params={n_params:,} | "
        f"L=H={HORIZON} | best_epoch={ck['best_epoch']} | "
        f"tau={float(ck['tau']):.4f} | wrap={has_wrap} | retrained=False")
    return model, x_loc, n_params, ck, has_wrap


@torch.no_grad()
def fdon_closed_rolls(model, x_loc, traj, start, device, n_rolls=N_ROLLS):
    """n_rolls autoregressive rolls; each 196-step forecast is fed back."""
    cur = np.ascontiguousarray(traj[start - LOOKBACK:start])
    out = []
    for _ in range(n_rolls):
        xt = torch.from_numpy(cur)[None].to(device)
        pred = model(xt, x_loc).squeeze(0).detach().cpu().numpy()
        out.append(pred)
        cur = np.ascontiguousarray(pred.astype(np.float32))
    return np.concatenate(out).astype(np.float64)


def finite_rmse(err, axis=0):
    """RMSE over finite entries; non-finite predictions are counted, not hidden."""
    ok = np.isfinite(err)
    with np.errstate(over="ignore", invalid="ignore"):
        e2 = np.where(ok, err ** 2, 0.0)
    cnt = ok.sum(axis=axis)
    rmse = np.sqrt(e2.sum(axis=axis) / np.maximum(cnt, 1))
    return np.where(cnt > 0, rmse, np.nan), cnt


def per_traj_curves(errors, counts, std):
    rmse, _ = finite_rmse(np.stack(errors), axis=0)
    return rmse / std, np.stack(counts).astype(np.float64).mean(axis=0)


def fdon_curves(model, x_loc, trajs32, trajs64, starts, std, device,
                n_rolls, total):
    curves, fracs = [], []
    for i in range(len(trajs32)):
        errs, cnts = [], []
        for s in starts:
            p = fdon_closed_rolls(model, x_loc, trajs32[i], s, device, n_rolls)
            errs.append(p - trajs64[i][s:s + total])
            cnts.append(np.isfinite(p))
        c, f = per_traj_curves(errs, cnts, std)
        curves.append(c)
        fracs.append(f)
        log(f"[eval FDON] traj {i + 1}/{len(trajs32)} | "
            f"@{min(196, total)}={c[min(196, total) - 1]:.4f} "
            f"@{total}={c[-1]:.4f}")
    return np.stack(curves), np.stack(fracs)


def esn_curves(esn, trajs64, starts, std, total):
    """ESN consumes exactly the same 196-step history as FDON-nowrap."""
    curves, fracs = [], []
    for i in range(len(trajs64)):
        errs, cnts = [], []
        for s in starts:
            h = trajs64[i][s - LOOKBACK:s]
            p = esn.closed_forecast(h, total)
            errs.append(p - trajs64[i][s:s + total])
            cnts.append(np.isfinite(p))
        c, f = per_traj_curves(errs, cnts, std)
        curves.append(c)
        fracs.append(f)
    return np.stack(curves), np.stack(fracs)


# ----------------------------------------------------------------------
def vpt_from_curve(curve, th, upto):
    """First threshold crossing (task-3 convention). Sensitive to spikes."""
    c = np.where(np.isfinite(curve[:upto]), curve[:upto], np.inf)
    idx = np.where(c > th)[0]
    return (int(idx[0]) + 1, False) if len(idx) else (int(upto), True)


def vpt_robust(curve, th, upto, k=20):
    """First step after which the curve stays above the threshold for k steps."""
    c = np.where(np.isfinite(curve[:upto]), curve[:upto], np.inf)
    above = c > th
    for i in range(upto - k + 1):
        if bool(above[i:i + k].all()):
            return int(i + 1), False
    return int(upto), True


def growth_rate(curve, upto):
    """Least-squares slope of log(NRMSE) over the first `upto` steps."""
    y = np.log(np.clip(curve[:upto], 1e-8, None))
    x = np.arange(1, upto + 1, dtype=np.float64)
    A = np.vstack([x, np.ones_like(x)]).T
    slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    return dict(per_step=float(slope),
                amplification_per_LS=float(np.exp(slope * LS)),
                e_fold_steps=(float(1.0 / slope) if slope > 0 else None))


def summarise(cf, ce, ff, fe, label):
    mf, sf = np.nanmean(cf, axis=0), np.nanstd(cf, axis=0, ddof=1)
    me, se = np.nanmean(ce, axis=0), np.nanstd(ce, axis=0, ddof=1)

    def at(curve, h):
        v = curve[h - 1]
        return round(float(v), 5) if np.isfinite(v) else None

    key = {}
    for h in (1, 50, 100, 196, 392, 588, 784, 980):
        a, b = at(mf, h), at(me, h)
        key[str(h)] = dict(step=h, t_over_LS=round(h / LS, 3),
                           FDON_nowrap=a, ESN=b,
                           ratio_ESN_over_FDON=(
                               round(b / a, 3) if a and b and a > 0 else None))

    def window(curve, upto):
        v = curve[:upto]
        return round(float(np.sqrt(np.nanmean(v ** 2))), 5)

    vpt = {}
    for tag, curve in (("FDON_nowrap", mf), ("ESN", me)):
        vpt[tag] = {}
        for scope, upto in (("1LS_window_196", 196), ("full_980", 980)):
            vpt[tag][scope] = {}
            for th in THRESHOLDS:
                step, cen = vpt_from_curve(curve, th, upto)
                rstep, rcen = vpt_robust(curve, th, upto)
                vpt[tag][scope][str(th)] = dict(
                    step=step, t_over_LS=round(step / LS, 3), censored=cen,
                    robust_step=rstep, robust_t_over_LS=round(rstep / LS, 3),
                    robust_censored=rcen)

    log(f"\n=== [{label}] stepwise NRMSE (mean over {cf.shape[0]} test trajs) ===")
    log(f"{'step':>6} {'t/LS':>7} {'FDON-nw':>10} {'ESN':>10} {'ESN/FDON':>10}")
    for h in (1, 50, 100, 196, 392, 588, 784, 980):
        k = key[str(h)]
        a, b = k["FDON_nowrap"] or float("nan"), k["ESN"] or float("nan")
        log(f"{h:6d} {h / LS:7.2f} {a:10.4f} {b:10.4f} "
            f"{(k['ratio_ESN_over_FDON'] or float('nan')):10.2f}")

    return dict(
        mean_fdon=mf, std_fdon=sf, mean_esn=me, std_esn=se,
        finite_frac_fdon=ff.mean(axis=0), finite_frac_esn=fe.mean(axis=0),
        key_steps=key,
        window_nrmse=dict(
            FDON_nowrap=dict(one_LS=window(mf, 196), full=window(mf, 980)),
            ESN=dict(one_LS=window(me, 196), full=window(me, 980))),
        vpt=vpt,
        growth=dict(
            FDON_nowrap_1LS=growth_rate(mf, 196),
            ESN_1LS=growth_rate(me, 196),
            FDON_nowrap_full=growth_rate(mf, 980),
            ESN_full=growth_rate(me, 980),
            ideal_Lyapunov_per_step=0.005,
            ideal_amplification_per_LS=float(np.exp(1.0))),
        finite_fraction=dict(
            FDON_nowrap=dict(at_196=round(float(ff.mean(0)[195]), 4),
                             at_980=round(float(ff.mean(0)[-1]), 4)),
            ESN=dict(at_196=round(float(fe.mean(0)[195]), 4),
                     at_980=round(float(fe.mean(0)[-1]), 4))))


# ----------------------------------------------------------------------
def verify_teacher_forced(model, x_loc, data, device):
    """Replay the archived 1-LS open-loop (direct multi-step) test NRMSE.

    NOTE: "teacher-forced" in the archived eval name denotes a single forward
    pass with the real history as input; it is NOT the sequence teacher forcing
    used to fit the ESN. FDON-nowrap has no autoregressive step, so the
    teacher-forcing / free-running distinction does not apply to it.
    """
    d = np.load(DATA_A, allow_pickle=True)
    it, io = d["idx_t_test"], d["idx_o_test"]
    t32 = data["trajs32"]
    col = np.arange(LOOKBACK)[None, :]
    X = t32[it[:, None], io[:, None] + col]
    Y = t32[it[:, None], io[:, None] + LOOKBACK + col]
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            p = model(torch.from_numpy(X[i:i + 512]).to(device), x_loc)
            preds.append(p.cpu().numpy())
    P = np.concatenate(preds, axis=0)
    nrmse = float(np.sqrt(np.mean((P - Y) ** 2)) / data["std"])
    with open(EVAL1, encoding="utf-8") as f:
        frozen = float(json.load(f)["nrmse_full_window"])
    log(f"[verify 1] teacher-forced 1-LS full-window NRMSE = {nrmse:.6f} "
        f"| archived = {frozen:.6f} | |diff| = {abs(nrmse - frozen):.2e} "
        f"| windows = {len(it)}")
    return dict(n_windows=int(len(it)), replay=nrmse, frozen=frozen,
                abs_diff=abs(nrmse - frozen))


def verify_old_esn_mismatch(data, starts):
    """Why the re-fit was necessary: the previously frozen (whole-trajectory,
    washout=588) ESN is unsynchronised when given only 196 real steps."""
    if not os.path.exists(OLD_ESN_WEIGHTS):
        return dict(skipped=True, reason="old frozen ESN not found")
    old = DeepESNClosedLoop.load(OLD_ESN_WEIGHTS, log=lambda m: None)
    sel = starts[starts >= max(WARMUP_GRID)][:4]
    rows = []
    for hlen in WARMUP_GRID:
        e = []
        for i in range(4):
            for s in sel:
                h = data["trajs64"][44 + i][s - hlen:s]
                p = old.closed_forecast(h, 1)
                e.append((p[0] - data["trajs64"][44 + i][s]) ** 2)
        v = float(np.sqrt(np.mean(e)) / data["std"])
        rows.append(dict(warmup_steps=int(hlen), step1_nrmse=round(v, 5)))
        log(f"[verify 2] old ESN warm-up {hlen:4d} -> step1 NRMSE {v:.5f}")
    return dict(note="old ESN (washout=588 whole-trajectory fit)",
                n_origins=int(len(sel)), rows=rows)


def verify_window_consistency(esn, data, starts):
    """The re-fitted ESN's first-step error at evaluation origins must match
    its validation one-step error: proof that fit and inference states agree."""
    e = []
    for i in range(4):
        for s in starts:
            h = data["test64"][i][s - LOOKBACK:s]
            p = esn.closed_forecast(h, 1)
            e.append((p[0] - data["test64"][i][s]) ** 2)
    v = float(np.sqrt(np.mean(e)) / data["std"])
    log(f"[verify 3] re-fitted ESN step1 NRMSE on 4 test trajs x "
        f"{len(starts)} origins = {v:.5f} (fit val one-step should match)")
    return dict(step1_nrmse=round(v, 5),
                n_samples=int(4 * len(starts)))


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reuse-esn", action="store_true",
                    help="load the frozen window-refitted ESN instead of fitting")
    args = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    open(LOG_PATH, "w", encoding="utf-8").close()
    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    log(f"[env] torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"device={device}")

    A = load_data_a()
    B = load_data_b()
    model, x_loc, n_params, ck, has_wrap = build_fdon(device)

    # ---- re-fit the windowed ESN on the SAME 40/4/4 split ----------------
    if args.reuse_esn and os.path.exists(ESN_WEIGHTS):
        esn = WindowDeepESN.load(ESN_WEIGHTS, log=log)
        report = getattr(esn, "fit_report", None) or {}
        ridge_scan, fit_stats = report.get("ridge_scan"), report.get("fit_stats")
        esn_source = "frozen esn_window_weights.npz in this folder (--reuse-esn)"
    else:
        esn = WindowDeepESN(**ESN_KW)
        ridge_scan, fit_stats = esn.fit(
            A["train"], A["val"], std=A["std"],
            reg_lambdas=REG_LAMBDAS, stride=ESN_STRIDE, block=ESN_BLOCK,
            teacher_steps=TEACHER_STEPS, log=log)
        for row in ridge_scan:
            log(f"[ESN]   lambda={row['reg_lambda']:<8g} "
                f"train_1step={row['train_nrmse']:.5f} "
                f"val_1step={row['val_nrmse']:.5f}")
        esn.save(ESN_WEIGHTS)
        log(f"[ESN] re-fitted window weights frozen -> {ESN_WEIGHTS}")
        esn_source = "re-fitted here on trajs[0:40] / trajs[40:44]"
    log(f"[ESN] model={esn.__class__.__name__} | hparams={esn.hparams} | "
        f"reg_lambda={esn.reg_lambda:g}")

    # ---- Protocol A: mg_data.npz test split, 8 origins, 5 rolls ----------
    log(f"\n[protocol A] {M_STARTS_A} origins x 4 test trajs x {N_ROLLS} rolls "
        f"= {TOTAL} steps ({TOTAL / LS:.2f} LS)")
    log(f"[protocol A] origins = {A['starts'].tolist()}")
    cfA, ffA = fdon_curves(model, x_loc, A["test32"], A["test64"],
                           A["starts"], A["std"], device, N_ROLLS, TOTAL)
    ceA, feA = esn_curves(esn, A["test64"], A["starts"], A["std"], TOTAL)
    SA = summarise(cfA, ceA, ffA, feA, "A / mg_data.npz test split")

    # ---- Protocol B: fresh zero-shot set, archived 10-roll origins -------
    log(f"\n[protocol B] fresh 16 zero-shot trajs x 10 archived origins, "
        f"FDON 10 rolls replayed, first {TOTAL} steps used")
    log(f"[protocol B] origins = {B['starts'].tolist()}")
    cfB10, ffB10 = fdon_curves(model, x_loc, B["trajs32"], B["trajs64"],
                               B["starts"], B["std"], device,
                               N_ROLLS_REF, TOTAL_REF)
    mean10 = np.nanmean(cfB10, axis=0)
    ref = B["frozen_mean"]
    diff10 = float(np.nanmax(np.abs(mean10 - ref)))
    log(f"[verify 4] 10-roll replay vs frozen archived curve: "
        f"max|diff| = {diff10:.6g} (expect ~1e-7)")
    # Same origins and same rolls => the 5-roll curve is exactly the prefix.
    cfB, ffB = cfB10[:, :TOTAL], ffB10[:, :TOTAL]
    ceB, feB = esn_curves(esn, B["trajs64"], B["starts"], B["std"], TOTAL)
    SB = summarise(cfB, ceB, ffB, feB, "B / fresh zero-shot set")

    # ---- independent verifications --------------------------------------
    v1 = verify_teacher_forced(model, x_loc, A, device)
    v2 = verify_old_esn_mismatch(A, A["starts"])
    v3 = verify_window_consistency(esn, A, A["starts"])

    for tag, S in (("A", SA), ("B", SB)):
        log(f"\n[summary {tag}] 1-LS window NRMSE: "
            f"FDON-nowrap={S['window_nrmse']['FDON_nowrap']['one_LS']:.4f} "
            f"ESN={S['window_nrmse']['ESN']['one_LS']:.4f} | "
            f"4.9-LS window: "
            f"FDON-nowrap={S['window_nrmse']['FDON_nowrap']['full']:.4f} "
            f"ESN={S['window_nrmse']['ESN']['full']:.4f}")
        log(f"[growth {tag}] over 196 steps: "
            f"FDON-nowrap={S['growth']['FDON_nowrap_1LS']['amplification_per_LS']:.3f}x/LS "
            f"ESN={S['growth']['ESN_1LS']['amplification_per_LS']:.3f}x/LS | "
            f"ideal e^1={S['growth']['ideal_amplification_per_LS']:.3f}x")
        a = S["vpt"]["FDON_nowrap"]["full_980"]["0.1"]
        b = S["vpt"]["ESN"]["full_980"]["0.1"]
        log(f"[VPT@0.1 {tag}] FDON-nowrap={a['step']} "
            f"(robust {a['robust_step']}) | ESN={b['step']} "
            f"(robust {b['robust_step']})")
        log(f"[finite {tag}] {S['finite_fraction']}")

    # ---- freeze ----------------------------------------------------------
    protocol = dict(
        purpose="task-3 supplement 2: Deepened FDON-nowrap vs a re-fitted "
                "window ESN, 5 closed-loop rolls, stepwise error growth",
        companion="esn_vs_fdon/ (FDON_3ls vs a whole-trajectory ESN, 3 rolls)",
        fairness="STRICT for data, inputs and scoring: both models consume "
                 "exactly the same 196 real steps before each origin; same "
                 "data split, same origins, same ground truth, same 980-step "
                 "scoring horizon. Training budgets are NOT matched: FDON-"
                 "nowrap used 600 Adam epochs over 196,120 windows per epoch, "
                 "the ESN used 19,640 windows in one closed-form Ridge fit.",
        data_source_A="old2/old/data/mg_data.npz (exact dataset that trained "
                      "FDON-nowrap; also used to re-fit the ESN)",
        train_split="trajs[0:40]",
        val_split="trajs[40:44] (FDON early stopping / ESN Ridge penalty)",
        test_split_A="trajs[44:48] (4 zero-shot trajectories)",
        data_source_B="old2/data/mg_test_closed.npz (16 fresh zero-shot "
                      "trajectories, seed 20261105); origins frozen in "
                      "results/closed10_nrmse_curves_nowrap.npz",
        global_std_A=round(A["std"], 6), global_std_B=round(B["std"], 6),
        LS_steps=LS, lookback_warmup=LOOKBACK, horizon_per_roll=HORIZON,
        n_rolls=N_ROLLS, total_steps=TOTAL, total_LS=round(TOTAL / LS, 2),
        n_origins_A=M_STARTS_A, origins_A=A["starts"].tolist(),
        n_origins_B=len(B["starts"]), origins_B=B["starts"].tolist(),
        metric="stepwise NRMSE = per-step RMSE over origins / global std; "
               "mean +- s.d. across test trajectories",
        fdon=dict(
            display_name="Deepened FDON-nowrap",
            checkpoint=os.path.basename(CKPT),
            class_name="old2/old/mg_model.py::FDONMG",
            params=n_params, best_epoch=int(ck["best_epoch"]),
            tau_eff=round(float(ck["tau"]), 4), best_val=float(ck["best_val"]),
            L=HORIZON, H=HORIZON,
            wrap_structure=bool(has_wrap),
            wrap_note="no don.in_fnn / don.out_fnn in state_dict; the wrapped "
                      "886,486-param model is a different checkpoint",
            retrained=False,
            cuda_graph="not applicable: weights loaded as-is, no re-training",
            inference="one forward pass -> 196 steps; feedback for 5 rolls"),
        esn=dict(display_name="ESN (window-refit)", source=esn_source,
                 class_name="esn_window_model.py::WindowDeepESN",
                 reference="case2_compare/paper1/Echo_State_Chaotic_Time-"
                           "Series/lorenz_recur_esn_3.py::DeepESNRollingForecaster",
                 hparams=esn.hparams, reg_lambda=float(esn.reg_lambda),
                 retrained=True,
                 fit_unit="independent 196-step real-history window -> "
                          "zero-state reservoir warm-up -> Ridge one-step map, "
                          "continued under teacher forcing for 196 true steps",
                 stride=ESN_STRIDE, block=ESN_BLOCK,
                 teacher_steps=TEACHER_STEPS,
                 teacher_forcing_rationale="a readout fitted on only the "
                           "terminal warm-up state of each window diverges in "
                           "free-run; teacher forcing broadens the state "
                           "distribution seen by the Ridge fit along the true "
                           "trajectory and is necessary but NOT sufficient for "
                           "stable free-run (no attractor-confinement "
                           "guarantee; exposure bias remains). It uses future "
                           "ground truth over the same 196-step horizon as "
                           "FDON-nowrap's training labels, but as a sequential "
                           "drive rather than parallel labels, and adds no "
                           "inference-time information",
                 rationale="the previously frozen ESN was fitted on "
                           "synchronised states (washout=588); with only 196 "
                           "real steps its first-step error is ~1.7, a "
                           "train/test mismatch artefact. Re-fitting on "
                           "196-step windows aligns fit and inference.",
                 inference="1-step autoregressive feedback after the shared "
                           "196-step history, no clamping, no noise"),
        verification=dict(
            teacher_forced_1LS=v1,
            old_esn_warmup_sweep=v2,
            new_esn_step1_consistency=v3,
            ten_roll_replay_max_abs_diff=diff10),
        caveat="FDON-nowrap decodes all 196 steps in one pass (no error "
               "feedback within the window); the ESN feeds back every single "
               "step. Inputs and data are strictly matched, but the two "
               "native inference paradigms are not step-identical closed "
               "loops. Training budgets also differ (600 Adam epochs versus "
               "one closed-form Ridge fit).",
    )
    with open(os.path.join(RES, "protocol.json"), "w", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2, ensure_ascii=False)

    npz = os.path.join(RES, "fdnowrap_vs_esn_5roll_curves.npz")
    np.savez_compressed(
        npz, LS=LS, LOOKBACK=LOOKBACK, HORIZON=HORIZON, TOTAL=TOTAL,
        starts_A=A["starts"], starts_B=B["starts"],
        std_A=A["std"], std_B=B["std"],
        curves_fdon_A=cfA, curves_esn_A=ceA,
        finite_frac_fdon_A=ffA, finite_frac_esn_A=feA,
        mean_fdon_A=SA["mean_fdon"], std_fdon_A=SA["std_fdon"],
        mean_esn_A=SA["mean_esn"], std_esn_A=SA["std_esn"],
        curves_fdon_B=cfB, curves_esn_B=ceB,
        finite_frac_fdon_B=ffB, finite_frac_esn_B=feB,
        mean_fdon_B=SB["mean_fdon"], std_fdon_B=SB["std_fdon"],
        mean_esn_B=SB["mean_esn"], std_esn_B=SB["std_esn"],
        fdon_10roll_replay_mean=mean10, fdon_10roll_archived_mean=ref,
        protocol=np.array(json.dumps(protocol, ensure_ascii=False)))

    def slim(S):
        return {k: S[k] for k in ("key_steps", "window_nrmse", "vpt",
                                  "growth", "finite_fraction")}

    payload = dict(
        generated="2026-11-11",
        system=dict(name="Mackey-Glass", beta=0.2, gamma=0.1, n=10,
                    tau_mg=17, dt=1.0, lam=0.005, LS=LS, noise_free=True),
        protocol=protocol,
        esn_ridge_scan=ridge_scan, esn_fit_stats=fit_stats,
        results=dict(protocol_A=slim(SA), protocol_B=slim(SB)),
        runtime_sec=round(time.time() - t0, 1))
    with open(os.path.join(RES, "fdnowrap_vs_esn_5roll_metrics.json"),
              "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    log(f"\n[saved] {npz}")
    log(f"[saved] {os.path.join(RES, 'fdnowrap_vs_esn_5roll_metrics.json')}")
    log(f"[saved] {os.path.join(RES, 'protocol.json')}")
    log(f"[done] total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
