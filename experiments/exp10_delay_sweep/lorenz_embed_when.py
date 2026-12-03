#!/usr/bin/env python
"""When does delay embedding actually help?  A controlled Lorenz experiment.

HYPOTHESIS (falsifiable)
------------------------
Delay embedding adds NO information: it re-arranges the same scalar samples
into less-correlated coordinates. Hence its benefit

    Delta(L) = NRMSE(no-embed) - NRMSE(delay-embed)      (>0 means embed wins)

should DECAY as the observation window L spans more correlation times. In
other words: embedding helps only when the raw window is short / strongly
autocorrelated, and becomes useless (Delta -> 0) once the window already
resolves the attractor.

DESIGN (three confounds of the earlier op-generalization runs are removed)
--------------------------------------------------------------------------
1. In-distribution zero-shot. Train on rho=28 with random ICs; test on the
   SAME rho with UNSEEN ICs. The earlier runs tested unseen rho {25,27,31},
   so attractor extrapolation dominated the error and masked any embedding
   effect.
2. Clean regression target. Observation is noisy (10% std) but the target is
   the clean trajectory, so there is no irreducible noise floor swallowing
   Delta. (The earlier runs regressed onto the noisy future.)
3. Information / coverage / capacity matched between arms. Both arms use the
   SAME token count n_token, the SAME token width m, and the SAME coverage of
   the window; the only difference is the intra-token sampling stride tau:

       no-embed : token i = x[s_i : s_i+m]           (stride 1, contiguous)
       embed    : token i = x[s_i], x[s_i+tau], ... (stride tau, learnable)

   with token starts s_i spread uniformly so that tau=1 reproduces no-embed
   EXACTLY. So "embed" is a strict one-knob perturbation of "no-embed".

The learned tau is itself the answer: if the network drives tau -> 1, it
prefers consecutive samples and embedding contributes nothing.

NOTE ON L: with m=12, L must be a multiple of m to tile the window into
n_token = L/m tokens, and n_token >= 2 is required or the two arms coincide.
That is why the pilot uses L in {36, 72, 144} (n_token = 3, 6, 12) instead of
the originally proposed L=12, which degenerates to n_token=1.

Usage
-----
    python lorenz_embed_when.py --seeds 2025,2026,2027 \
        --lookbacks 36,72,144 --arms noembed,takens --max-epochs 300
"""
import os
import sys
import csv
import json
import math
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Fastformer import Fastformer  # noqa: E402
from fnn_v2 import FNN  # noqa: E402
from lorenz_gen import lorenz_trajectory, add_noise  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(OUT_DIR, "cache")
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# --- Lorenz constants -------------------------------------------------------
RHO = 28.0
DT = 0.03
LAMBDA1 = 0.9056                 # largest Lyapunov exponent (nats / time unit)
LS_STEPS = 1.0 / (LAMBDA1 * DT)  # one Lyapunov scale in samples ~= 36.8
HORIZON = 36                     # ~0.98 LS, matches the earlier Lorenz runs
BRANCH_H = 128
TRUNK_H = 128


# ============================== utilities ===================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ============================== data ========================================
def gen_group(rng, n_traj, n_pts, noise, rho):
    """n_traj independent Lorenz trajectories: (noisy, clean) stacks."""
    noi, ori = [], []
    for _ in range(n_traj):
        x0 = tuple(rng.uniform(-0.5, 0.5, 3))
        s = lorenz_trajectory(rho, n_pts=n_pts, discard=1000, x0=x0)
        ori.append(s.astype(np.float32))
        n = add_noise(s, strength=noise, seed=int(rng.randint(0, 2 ** 31 - 1)))
        noi.append(n.astype(np.float32))
    return np.stack(noi), np.stack(ori)


def build_raw(seed, n_pts, n_tr, n_va, n_te, noise, rho):
    """Cache raw trajectories so every (L, arm) pair sees identical data."""
    tag = f"rho{rho:g}_s{seed}_n{n_pts}_tr{n_tr}_va{n_va}_te{n_te}_noi{noise:g}"
    path = os.path.join(CACHE_DIR, tag + ".npz")
    if os.path.exists(path):
        d = np.load(path)
        return {k: d[k] for k in d.files}
    rng = np.random.RandomState(seed)
    d = {}
    d["tr_noi"], d["tr_ori"] = gen_group(rng, n_tr, n_pts, noise, rho)
    d["va_noi"], d["va_ori"] = gen_group(rng, n_va, n_pts, noise, rho)
    d["te_noi"], d["te_ori"] = gen_group(rng, n_te, n_pts, noise, rho)
    np.savez_compressed(path, **d)
    return d


def make_windows(noi, ori, L, H, stride):
    """Sliding windows per trajectory (never crossing a trajectory boundary).

    X = noisy observation window (N, L); Y = CLEAN future (N, H).
    """
    Xs, Ys = [], []
    off_x = np.arange(L)[None, :]
    off_y = np.arange(H)[None, :]
    for t in range(noi.shape[0]):
        n = noi.shape[1] - L - H + 1
        if n <= 0:
            continue
        starts = np.arange(0, n, stride)
        Xs.append(noi[t][starts[:, None] + off_x])
        Ys.append(ori[t][starts[:, None] + L + off_y])
    return np.concatenate(Xs), np.concatenate(Ys)


def window_diagnostics(X, cap=3000):
    """How 'resolved' is the raw window?  lag-1 autocorr + participation ratio.

    ac1 high  -> adjacent samples redundant -> delay decorrelation might help.
    pr  high  -> window already spans many effective dimensions -> little to gain.
    """
    x = X[:cap].astype(np.float64)
    a = x[:, :-1] - x[:, :-1].mean(1, keepdims=True)
    b = x[:, 1:] - x[:, 1:].mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12
    ac1 = float(np.mean((a * b).sum(1) / den))

    Z = x - x.mean(0, keepdims=True)
    C = (Z.T @ Z) / max(len(Z) - 1, 1)
    ev = np.clip(np.linalg.eigvalsh(C), 0.0, None)
    pr = float((ev.sum() ** 2) / (ev ** 2).sum() + 1e-12)
    return ac1, pr


# ============================== models ======================================
class ReLUTrunkDeepONet(nn.Module):
    def __init__(self, branch_sizes, trunk_sizes):
        super().__init__()
        self.branch = FNN(branch_sizes, nn.functional.relu)
        self.trunk = FNN(trunk_sizes, nn.functional.relu)
        self.b = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_func, x_loc):
        b_out = self.branch(x_func)
        t_out = nn.functional.relu(self.trunk(x_loc))
        return torch.einsum("bi,ni->bn", b_out, t_out) + self.b


class EmbedFDON(nn.Module):
    """Fastformer + residual + DeepONet with a one-knob embedding switch.

    layout="strided" (default):
        token i = [x(s_i), x(s_i+tau), ..., x(s_i+(m-1)tau)]
        s_i spread uniformly over [0, L-span], span = (m-1)tau + 1.
        tau = 1  ->  tokens tile the window contiguously  ==  no-embed.

    layout="takens" (paper-consistent secondary variant):
        token i starts at i (tokens advance by 1, heavy overlap).
    """

    def __init__(self, lookback, m, n_token, learn_tau=True,
                 layout="strided", tau_init=3.0, fixed_tau=None):
        super().__init__()
        self.L = lookback
        self.m = m
        self.n_token = n_token
        self.layout = layout
        self.learn_tau = learn_tau

        self.tau_min = 1.0
        self.tau_max = max(1.0, (lookback - 1.0) / (m - 1.0))
        if learn_tau:
            t0 = min(tau_init, 0.95 * self.tau_max)
            p = (t0 - self.tau_min) / (self.tau_max - self.tau_min)
            p = min(max(p, 1e-4), 1 - 1e-4)
            self.theta = nn.Parameter(torch.tensor(math.log(p / (1 - p))))
        else:
            tv = 1.0 if fixed_tau is None else float(fixed_tau)
            self.register_buffer("tau_fixed", torch.tensor(tv))

        self.fast = Fastformer(dim=m, decode_dim=m)
        self.proj = nn.Linear(n_token * m, lookback)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.don = ReLUTrunkDeepONet(
            [lookback, BRANCH_H, BRANCH_H, BRANCH_H],
            [1, TRUNK_H, TRUNK_H, TRUNK_H],
        )

    def tau_value(self):
        if not self.learn_tau:
            return float(self.tau_fixed)
        return float(self.tau_min + (self.tau_max - self.tau_min)
                     * torch.sigmoid(self.theta))

    def _positions(self, device):
        if self.learn_tau:
            tau = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.theta)
        else:
            tau = self.tau_fixed

        j = torch.arange(self.m, device=device, dtype=torch.float32).unsqueeze(0)

        if self.layout == "strided":
            if self.n_token > 1:
                span = (self.m - 1) * tau + 1.0
                step = (self.L - span) / (self.n_token - 1.0)
                step = torch.clamp(step, min=0.0)
                start = (torch.arange(self.n_token, device=device,
                                      dtype=torch.float32) * step).unsqueeze(1)
            else:
                start = torch.zeros(1, 1, device=device, dtype=torch.float32)
        else:  # "takens": tokens advance by 1
            start = torch.arange(self.n_token, device=device,
                                 dtype=torch.float32).unsqueeze(1)

        pos = start + j * tau
        return torch.clamp(pos, 0.0, float(self.L - 1))

    def forward(self, x, x_loc):
        pos = self._positions(x.device)                # (n_token, m)
        i0 = pos.floor().long()
        frac = pos - i0.float()
        i1 = torch.clamp(i0 + 1, max=self.L - 1)
        emb = x[:, i0] * (1.0 - frac) + x[:, i1] * frac  # (B, n_token, m)

        # NOTE: this repo's Fastformer broadcasts the mask over the FEATURE
        # dim (decode_dim), not the token dim -- see Fastformer.forward.
        mask = torch.ones(1, self.m, device=x.device).bool()
        att = self.fast(emb, mask)
        dx = self.proj(att.reshape(x.size(0), -1))
        z = dx + x
        return self.don(z, x_loc)


# ============================== metrics =====================================
@torch.no_grad()
def predict(model, X, x_loc, device, batch=2048):
    model.eval()
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        outs.append(model(xb, x_loc).cpu().numpy())
    return np.concatenate(outs, axis=0)


def forecast_metrics(pred, true):
    """NRMSE over the whole horizon + per-step NRMSE -> VPT in LS units."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    sd = float(t.std()) + 1e-12
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    nrmse = rmse / sd

    per_step = np.sqrt(np.mean((p - t) ** 2, axis=0)) / sd
    over = np.where(per_step > 0.3)[0]
    vpt_steps = int(over[0]) if len(over) else int(len(per_step))
    return dict(nrmse=nrmse, nmse=nrmse ** 2,
                vpt03_steps=vpt_steps, vpt03_LS=vpt_steps / LS_STEPS,
                per_step_nrmse=per_step.tolist())


# ============================== training ====================================
def train_one(arm, L, seed, split, device, args):
    m = args.m
    n_token = L // m
    train_X, train_Y, val_X, val_Y, test_X, test_Y = split

    set_seed(seed)
    learn_tau = (arm != "noembed") and args.fixed_tau <= 0
    model = EmbedFDON(L, m, n_token,
                      learn_tau=learn_tau,
                      layout=args.layout,
                      tau_init=args.tau_init,
                      fixed_tau=(args.fixed_tau or None)).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    x_loc = torch.linspace(-1.0, 1.0, HORIZON).unsqueeze(1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)
    loss_fn = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_Y))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True)

    best_val, best_epoch, best_state = float("inf"), 0, None
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb, x_loc), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        vp = predict(model, val_X, x_loc, device)
        val_mse = float(np.mean((vp - val_Y) ** 2))
        sched.step(val_mse)

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 25 == 0:
            print(f"  [{arm} L={L} s={seed}] ep {epoch}: val_mse={val_mse:.5f} "
                  f"tau={model.tau_value():.2f} lr={opt.param_groups[0]['lr']:.1e} "
                  f"t={time.time() - t0:.0f}s", flush=True)

        if epoch - best_epoch >= args.patience:
            print(f"  [{arm} L={L} s={seed}] early stop @{epoch} "
                  f"(best ep {best_epoch})", flush=True)
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    tau_learned = model.tau_value()
    pred = predict(model, test_X, x_loc, device)
    met = forecast_metrics(pred, test_Y)

    row = dict(arm=arm, L=L, seed=seed, n_token=n_token, m=m,
               n_params=n_params, epochs=best_epoch, epochs_run=epoch,
               train_time=train_time, tau=tau_learned,
               tau_max=model.tau_max, layout=args.layout,
               nrmse=met["nrmse"], nmse=met["nmse"],
               vpt03_steps=met["vpt03_steps"], vpt03_LS=met["vpt03_LS"],
               n_train=int(len(train_X)), n_test=int(len(test_X)))
    print(f"  [done] {arm} L={L} s={seed}: nrmse={met['nrmse']:.4f} "
          f"vpt@0.3={met['vpt03_LS']:.2f}LS tau={tau_learned:.2f} "
          f"params={n_params} ep={best_epoch} t={train_time:.0f}s", flush=True)
    return row, met["per_step_nrmse"]


# ============================== figure ======================================
def make_figure(rows, per_step, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.grid": True, "grid.alpha": 0.25,
                         "axes.unicode_minus": False, "figure.dpi": 130})

    arms = sorted({r["arm"] for r in rows})
    Ls = sorted({r["L"] for r in rows})
    color = {"noembed": "tab:blue", "takens": "tab:red"}

    def agg(arm, L, key):
        v = [r[key] for r in rows if r["arm"] == arm and r["L"] == L]
        return (np.mean(v), np.std(v) / max(math.sqrt(len(v)), 1)) if v else (np.nan, np.nan)

    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.34,
                          top=0.84, bottom=0.09, left=0.06, right=0.98)

    # (A) NRMSE vs L
    ax = fig.add_subplot(gs[0, 0])
    for a in arms:
        mu, se = zip(*[agg(a, L, "nrmse") for L in Ls])
        ax.errorbar(Ls, mu, yerr=se, marker="o", capsize=3, lw=1.6,
                    color=color.get(a, "k"), label=a)
    ax.set_xlabel("window length L (steps)")
    ax.set_ylabel("zero-shot NRMSE (clean target)")
    ax.set_title("(A) Accuracy vs window length", fontweight="bold")
    ax.legend(fontsize=8)
    ax2 = ax.twiny()
    ax2.set_xlim(np.array([Ls[0], Ls[-1]]) / LS_STEPS)
    ax2.set_xlabel("L / LS", fontsize=8)

    # (B) Delta vs L  (the hypothesis test)
    ax = fig.add_subplot(gs[0, 1])
    if "noembed" in arms and "takens" in arms:
        d_mu, d_se = [], []
        for L in Ls:
            n_mu, n_se = agg("noembed", L, "nrmse")
            t_mu, t_se = agg("takens", L, "nrmse")
            d_mu.append(n_mu - t_mu)
            d_se.append(math.hypot(n_se, t_se))
        ax.errorbar(Ls, d_mu, yerr=d_se, marker="s", capsize=3, lw=1.8,
                    color="tab:green")
        ax.axhline(0, color="k", lw=0.9, ls="--")
        for L, d in zip(Ls, d_mu):
            ax.annotate(f"{d:+.4f}", (L, d), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=8)
    ax.set_xlabel("window length L (steps)")
    ax.set_ylabel("Delta = NRMSE(no-embed) - NRMSE(embed)")
    ax.set_title("(B) Embedding benefit vs L  (>0 = embed better)",
                 fontweight="bold", fontsize=9)

    # (C) learned tau vs L
    ax = fig.add_subplot(gs[0, 2])
    if "takens" in arms:
        mu, se = zip(*[agg("takens", L, "tau") for L in Ls])
        ax.errorbar(Ls, mu, yerr=se, marker="D", capsize=3, lw=1.6, color="tab:red",
                    label="learned tau")
        ax.plot(Ls, [Ls[0] * 0 + 1.0] * len(Ls), "k--", lw=0.9,
                label="tau=1 (== no-embed)")
        tmax = [max(r["tau_max"] for r in rows if r["L"] == L) for L in Ls]
        ax.plot(Ls, tmax, ":", color="gray", lw=1.0, label="tau upper bound")
        ax.legend(fontsize=7.5)
    ax.set_xlabel("window length L (steps)")
    ax.set_ylabel("learned delay tau")
    ax.set_title("(C) Does the net want a delay at all?", fontweight="bold", fontsize=9)

    # (D) per-step NRMSE curves
    ax = fig.add_subplot(gs[1, 0])
    for a in arms:
        for L in Ls:
            cur = [per_step[(r["arm"], r["L"], r["seed"])] for r in rows
                   if r["arm"] == a and r["L"] == L]
            if not cur:
                continue
            m_curve = np.mean(np.array(cur), axis=0)
            ax.plot(np.arange(1, HORIZON + 1), m_curve, lw=1.2,
                    color=color.get(a, "k"),
                    alpha=0.35 + 0.2 * Ls.index(L),
                    ls="-" if a == "noembed" else "--",
                    label=f"{a} L={L}")
    ax.axhline(0.3, color="gray", ls=":", lw=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("forecast step h")
    ax.set_ylabel("NRMSE(h)")
    ax.set_title("(D) Error growth inside the horizon", fontweight="bold", fontsize=9)
    ax.legend(fontsize=6, ncol=2)

    # (E) Delta vs effective rank (participation ratio) of the window
    ax = fig.add_subplot(gs[1, 1])
    if "noembed" in arms and "takens" in arms:
        for L in Ls:
            pr = np.mean([r["pr"] for r in rows if r["L"] == L])
            d = agg("noembed", L, "nrmse")[0] - agg("takens", L, "nrmse")[0]
            ax.scatter([pr], [d], s=55, color="tab:purple", zorder=3)
            ax.annotate(f"L={L}", (pr, d), textcoords="offset points",
                        xytext=(6, 5), fontsize=8)
        ax.axhline(0, color="k", ls="--", lw=0.9)
    ax.set_xlabel("effective rank (participation ratio) of the window")
    ax.set_ylabel("Delta")
    ax.set_title("(E) Benefit vs window's effective dimension",
                 fontweight="bold", fontsize=8.5)

    # (F) cost
    ax = fig.add_subplot(gs[1, 2])
    w = 0.35
    xs = np.arange(len(Ls))
    for k, a in enumerate(arms):
        mu = [agg(a, L, "train_time")[0] for L in Ls]
        ax.bar(xs + (k - 0.5) * w, mu, width=w, color=color.get(a, "k"),
               alpha=0.8, label=a)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(L) for L in Ls])
    ax.set_xlabel("window length L")
    ax.set_ylabel("train time to best epoch (s)")
    ax.set_title("(F) Cost is identical (same capacity)", fontweight="bold", fontsize=9)
    ax.legend(fontsize=8)

    fig.suptitle("Lorenz (rho=28, in-distribution zero-shot, clean target): "
                 "when is delay embedding worth it?",
                 fontsize=12.5, fontweight="bold", y=0.965)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"saved {path}")


# ============================== main ========================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookbacks", type=str, default="36,72,144")
    ap.add_argument("--arms", type=str, default="noembed,takens")
    ap.add_argument("--seeds", type=str, default="2025,2026,2027")
    ap.add_argument("--m", type=int, default=12)
    ap.add_argument("--layout", type=str, default="strided",
                    choices=["strided", "takens"])
    ap.add_argument("--tau-init", type=float, default=3.0)
    ap.add_argument("--fixed-tau", type=float, default=0.0,
                    help="if >0, freeze tau at this value (experiment B sweep)")
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--n-traj-train", type=int, default=6)
    ap.add_argument("--n-traj-val", type=int, default=2)
    ap.add_argument("--n-traj-test", type=int, default=4)
    ap.add_argument("--n-pts", type=int, default=4000)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--tag", type=str, default="pilot")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    lookbacks = [int(v) for v in args.lookbacks.split(",") if v.strip()]
    arms = [v for v in args.arms.split(",") if v.strip()]
    seeds = [int(v) for v in args.seeds.split(",") if v.strip()]
    device = get_device()

    for L in lookbacks:
        if L % args.m != 0:
            raise SystemExit(f"L={L} is not a multiple of m={args.m} "
                             f"(no-embed must tile the window exactly)")
        if L // args.m < 2:
            raise SystemExit(f"L={L} gives n_token={L // args.m} < 2: "
                             f"both arms would be identical")

    print(f"device={device} layout={args.layout} L={lookbacks} arms={arms} "
          f"seeds={seeds} m={args.m} horizon={HORIZON} "
          f"LS={LS_STEPS:.1f} steps")
    print(f"rho={args.rho} noise={args.noise} target=clean "
          f"train_traj={args.n_traj_train} n_pts={args.n_pts} stride={args.stride}")

    rows, per_step, diags = [], {}, {}
    for seed in seeds:
        raw = build_raw(seed, args.n_pts, args.n_traj_train, args.n_traj_val,
                        args.n_traj_test, args.noise, args.rho)
        print(f"[seed {seed}] raw trajectories ready", flush=True)
        for L in lookbacks:
            tr_X, tr_Y = make_windows(raw["tr_noi"], raw["tr_ori"], L, HORIZON, args.stride)
            va_X, va_Y = make_windows(raw["va_noi"], raw["va_ori"], L, HORIZON, args.stride)
            te_X, te_Y = make_windows(raw["te_noi"], raw["te_ori"], L, HORIZON, args.stride)
            ac1, pr = window_diagnostics(te_X)
            diags[L] = dict(ac1=ac1, pr=pr, L_over_LS=L / LS_STEPS,
                            n_windows=int(len(tr_X)))
            print(f"[L={L}] train={len(tr_X)} val={len(va_X)} test={len(te_X)} "
                  f"ac1={ac1:.4f} PR={pr:.2f} L/LS={L / LS_STEPS:.2f}", flush=True)

            split = (tr_X, tr_Y, va_X, va_Y, te_X, te_Y)
            for arm in arms:
                r, ps = train_one(arm, L, seed, split, device, args)
                r["ac1"] = ac1
                r["pr"] = pr
                r["L_over_LS"] = L / LS_STEPS
                rows.append(r)
                per_step[(arm, L, seed)] = ps

    csv_path = os.path.join(OUT_DIR, f"lorenz_embed_when_{args.tag}.csv")
    keys = ["arm", "L", "seed", "layout", "m", "n_token", "n_params", "epochs",
            "epochs_run", "train_time", "tau", "tau_max", "nrmse", "nmse",
            "vpt03_steps", "vpt03_LS", "ac1", "pr", "L_over_LS", "n_train", "n_test"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k])
                        for k in keys})
    print(f"Saved -> {csv_path}")

    summary_path = os.path.join(OUT_DIR, f"lorenz_embed_when_{args.tag}_summary.json")
    with open(summary_path, "w") as f:
        json.dump(dict(args=vars(args), diags=diags, rows=rows,
                       per_step={f"{a}|{L}|{s}": v for (a, L, s), v in per_step.items()}),
                  f, indent=2)
    print(f"Saved -> {summary_path}")

    if not args.no_plot:
        make_figure(rows, per_step,
                    os.path.join(FIG_DIR, f"lorenz_embed_when_{args.tag}.png"))

    # compact verdict table
    print("\n=== summary (mean over seeds) ===")
    print(f"{'L':>5} {'L/LS':>6} {'ac1':>7} "
          f"{'NRMSE noemb':>12} {'NRMSE emb':>10} {'Delta':>9} "
          f"{'tau':>6} {'VPT noemb':>10} {'VPT emb':>8}")
    for L in lookbacks:
        def mu(arm, key):
            v = [r[key] for r in rows if r["arm"] == arm and r["L"] == L]
            return float(np.mean(v)) if v else float("nan")
        d = mu("noembed", "nrmse") - mu("takens", "nrmse")
        print(f"{L:>5} {L / LS_STEPS:>6.2f} {diags[L]['ac1']:>7.4f} "
              f"{mu('noembed', 'nrmse'):>12.4f} {mu('takens', 'nrmse'):>10.4f} "
              f"{d:>+9.4f} {mu('takens', 'tau'):>6.2f} "
              f"{mu('noembed', 'vpt03_LS'):>10.2f} {mu('takens', 'vpt03_LS'):>8.2f}")


if __name__ == "__main__":
    main()
