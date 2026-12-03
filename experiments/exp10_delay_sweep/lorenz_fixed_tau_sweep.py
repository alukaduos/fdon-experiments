#!/usr/bin/env python
"""Section 4.6.3: fixed-tau x window-length 2-D sweep on Lorenz-63.

Extends the pilot (lorenz_embed_when.py, learnable-tau) by freezing tau on a
ladder grid, so the "which delay is best" question is answered directly:

    L in {24, 36, 72, 108, 144}, m = 12 fixed, n_token = L/12
    tau ladder clipped by the geometry bound tau_max = (L-1)/(m-1):
        L=24 : {1, 2}            L=36 : {1, 2, 3}       L=72 : {1, 2, 3, 5}
        L=108: {1, 2, 3, 5, 8}   L=144: {1, 2, 3, 5, 8, 12}
    tau = 1 degenerates to contiguous tiling == the no-embed baseline, so the
    baseline is already inside the matrix. 20 (L, tau) configs x 10 seeds.

DATA PROTOCOL: identical to the pilot (same build_raw caches, same windows,
noisy input / clean target, stride 3, 6/2/4 trajectories, H=36), so results
are directly comparable to section 4.6.2.

MODEL: FixedTauFDON is the pilot's EmbedFDON(learn_tau=False, layout="strided")
with the embedding positions precomputed ONCE in __init__ as static index
buffers (i0, i1, frac). NOTE on the task premise "integer tau => integer
positions": this holds only when the uniform token step (L-span)/(n_token-1)
is itself integer (always true for tau=1; e.g. also L=24/tau=2, L=36/tau=3).
Otherwise the pilot's strided starts are fractional (e.g. L=72,tau=3 gives
step=7.6), so a pure integer gather would NOT reproduce the pilot forward.
The buffer approach below is bitwise identical to the pilot forward for EVERY
config (same pos formula, same ops) and reduces to a pure x[:, idx] gather
whenever frac == 0 (asserted). Static shapes => CUDA-Graph friendly.

CUDA GRAPH: follows fdon_opt/exp_fdon.py capture_train_graph, with one fix:
on RE-capture (triggered by ReduceLROnPlateau lr changes) the Adam moments are
snapshotted before the warmup and restored afterwards, instead of being zeroed
(zeroing is only correct for the very first capture, where Adam state is
fresh). Without this, every lr drop would silently perturb the trajectory and
break equivalence with eager.

Equivalence smoke test (--smoke), config L=72, tau=3, seed=2025:
  1. forward equivalence vs pilot EmbedFDON for all 20 configs (max |diff|)
  2. 5 epochs eager vs CG with IDENTICAL batch order: per-batch train losses
     must match to <= 1e-6 (expected bitwise)
  3. 30 epochs eager vs CG: val_mse trajectory relative diff < 1e-4
  4. per-epoch train time in both modes => measured CG speedup
Results are printed and written to fixed_tau_smoke_test.txt.

Outputs (append/resume: existing (L,tau,seed) rows are skipped):
  lorenz_fixed_tau_sweep.csv          per-run rows
  lorenz_fixed_tau_sweep_summary.csv  per-(L,tau) aggregates

Usage:
  python lorenz_fixed_tau_sweep.py --smoke
  python lorenz_fixed_tau_sweep.py --seeds 2025,...,2034
  python lorenz_fixed_tau_sweep.py --only 72,3,2025
"""
import os
import sys
import csv
import math
import time
import argparse

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Reuse the pilot's data protocol / metrics verbatim (read-only import).
from lorenz_embed_when import (  # noqa: E402
    EmbedFDON, ReLUTrunkDeepONet, build_raw, make_windows, window_diagnostics,
    forecast_metrics, predict, set_seed, get_device,
    HORIZON, LS_STEPS, BRANCH_H, TRUNK_H,
)
from Fastformer import Fastformer  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

M_FIXED = 12
LOOKBACKS = [24, 36, 72, 108, 144]
TAU_GRID = {24: [1, 2],
            36: [1, 2, 3],
            72: [1, 2, 3, 5],
            108: [1, 2, 3, 5, 8],
            144: [1, 2, 3, 5, 8, 12]}

DETAIL_CSV = os.path.join(OUT_DIR, "lorenz_fixed_tau_sweep.csv")
SUMMARY_CSV = os.path.join(OUT_DIR, "lorenz_fixed_tau_sweep_summary.csv")
SMOKE_TXT = os.path.join(OUT_DIR, "fixed_tau_smoke_test.txt")

ROW_KEYS = ["L", "tau", "seed", "n_token", "m", "n_params", "epochs",
            "epochs_run", "train_time", "nrmse", "nmse", "vpt03_steps",
            "vpt03_LS", "ac1", "pr", "L_over_LS", "n_train", "n_test"]


# ============================== model =======================================
class FixedTauFDON(nn.Module):
    """Pilot EmbedFDON(learn_tau=False, layout="strided") with the embedding
    indices precomputed as static buffers. Bitwise-identical forward."""

    def __init__(self, lookback, m, n_token, tau):
        super().__init__()
        assert float(tau).is_integer(), f"fixed tau must be an integer, got {tau}"
        tau = int(tau)
        self.L, self.m, self.n_token, self.tau = lookback, m, n_token, tau

        tau_max = (lookback - 1.0) / (m - 1.0)
        assert tau <= tau_max + 1e-9, (
            f"tau={tau} exceeds geometric bound tau_max={tau_max:.3f} "
            f"for L={lookback}, m={m}: token span would leave the window")

        # --- positions, EXACTLY as pilot EmbedFDON._positions("strided") ----
        j = torch.arange(m, dtype=torch.float32).unsqueeze(0)          # (1,m)
        if n_token > 1:
            span = (m - 1) * float(tau) + 1.0
            step = (lookback - span) / (n_token - 1.0)
            step = max(step, 0.0)
            start = (torch.arange(n_token, dtype=torch.float32)
                     * step).unsqueeze(1)                              # (n,1)
        else:
            start = torch.zeros(1, 1, dtype=torch.float32)
        pos = torch.clamp(start + j * float(tau), 0.0, float(lookback - 1))

        i0 = pos.floor().long()
        frac = (pos - i0.float()).float()
        i1 = torch.clamp(i0 + 1, max=lookback - 1)
        assert int(i0.max()) <= lookback - 1 and int(i0.min()) >= 0

        self.register_buffer("i0", i0)              # (n_token, m) long
        self.register_buffer("i1", i1)              # (n_token, m) long
        self.register_buffer("frac", frac)          # (n_token, m) float32
        self.register_buffer("mask", torch.ones(1, m).bool())
        self.pure_gather = bool((frac == 0).all())

        if tau == 1:
            # strided layout with tau=1 must be EXACT contiguous tiling
            # (== no-embed baseline): token i = x[i*m : (i+1)*m].
            ref = (torch.arange(n_token, dtype=torch.float32).unsqueeze(1) * m
                   + torch.arange(m, dtype=torch.float32).unsqueeze(0)).long()
            assert self.pure_gather and torch.equal(self.i0, ref), (
                "tau=1 did not degenerate to contiguous tiling")

        # --- same submodules, same order, same shapes as the pilot ----------
        self.fast = Fastformer(dim=m, decode_dim=m)
        self.proj = nn.Linear(n_token * m, lookback)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.don = ReLUTrunkDeepONet(
            [lookback, BRANCH_H, BRANCH_H, BRANCH_H],
            [1, TRUNK_H, TRUNK_H, TRUNK_H],
        )

    def forward(self, x, x_loc):
        if self.pure_gather:
            emb = x[:, self.i0]                       # (B, n_token, m) gather
        else:
            emb = x[:, self.i0] * (1.0 - self.frac) + x[:, self.i1] * self.frac
        att = self.fast(emb, self.mask)
        dx = self.proj(att.reshape(x.size(0), -1))
        z = dx + x
        return self.don(z, x_loc)


# ============================== CUDA graph ==================================
def capture_train_graph(model, opt, loss_fn, x_static, y_static, x_loc):
    """Capture fwd+bwd+opt.step into a CUDA Graph (exp_fdon.py pattern).

    Difference vs exp_fdon: Adam moments are snapshotted before the warmup and
    RESTORED afterwards (exp_fdon zeroes them). Zeroing is only correct at the
    first capture (fresh Adam state); on re-capture after an lr change it would
    erase accumulated moments and break equivalence with eager.
    """
    model_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt_sd = {}
    for group in opt.param_groups:
        for p in group["params"]:
            if p in opt.state and opt.state[p]:
                opt_sd[p] = {k: v.clone() for k, v in opt.state[p].items()}

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_static, x_loc), y_static)
            loss.backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(s)

    # undo warmup: restore params and Adam state (zero only if state is fresh)
    model.load_state_dict(model_sd)
    for group in opt.param_groups:
        for p in group["params"]:
            if p not in opt.state or not opt.state[p]:
                continue
            st = opt.state[p]
            if p in opt_sd:
                for k, v in opt_sd[p].items():
                    st[k].copy_(v)
            else:
                st["exp_avg"].zero_()
                st["exp_avg_sq"].zero_()
                st["step"].zero_()

    g = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(g):
        loss_static = loss_fn(model(x_static, x_loc), y_static)
        loss_static.backward()
        opt.step()
    return g, loss_static


# ============================== training ====================================
def train_one(L, tau, seed, split, device, args, mode="cg", fixed_perms=None,
              epochs_override=None, collect_batches=False):
    """One training run. Returns (row_dict, history).

    mode="cg" captures the train step in a CUDA graph; mode="eager" runs the
    identical batch sequence (n_full = (n_train//batch)*batch, drop-last) in
    plain eager mode. fixed_perms (list of LongTensors) forces the exact
    permutation sequence (used by the smoke test for a controlled comparison).
    """
    m = args.m
    n_token = L // m
    train_X, train_Y, val_X, val_Y, test_X, test_Y = split

    set_seed(seed)
    model = FixedTauFDON(L, m, n_token, tau).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    x_loc = torch.linspace(-1.0, 1.0, HORIZON).unsqueeze(1).to(device)
    use_cg = (mode == "cg")
    if use_cg and device.type != "cuda":
        raise RuntimeError("CUDA graph mode requires a CUDA device; "
                           "refusing to silently fall back to eager")
    # capturable=True in BOTH modes: the graph records the capturable-Adam
    # kernels, so the eager comparison must run the same kernels or ulp-level
    # differences amplify over hundreds of steps and break bitwise equality.
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, capturable=True)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)
    loss_fn = nn.MSELoss()

    tX = torch.from_numpy(train_X).to(device)
    tY = torch.from_numpy(train_Y).to(device)
    n_train = len(tX)
    batch = args.batch
    n_full = (n_train // batch) * batch   # drop last incomplete batch

    graph, loss_static, cur_lr = None, None, None
    if use_cg:
        x_static = torch.empty(batch, L, device=device)
        y_static = torch.empty(batch, HORIZON, device=device)
        # real (non-NaN) data before the capture warmup; warmup is undone
        x_static.copy_(tX[:batch])
        y_static.copy_(tY[:batch])

    best_val, best_epoch, best_state = float("inf"), 0, None
    max_epochs = epochs_override or args.max_epochs
    hist = {"val_mse": [], "batch_loss": [], "epoch_time": []}

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    epoch = 0
    for epoch in range(1, max_epochs + 1):
        if use_cg and opt.param_groups[0]["lr"] != cur_lr:
            # lr is baked into the graph -> (re)capture on every lr change
            if graph is not None:
                del graph, loss_static
            graph, loss_static = capture_train_graph(
                model, opt, loss_fn, x_static, y_static, x_loc)
            cur_lr = opt.param_groups[0]["lr"]

        model.train()
        if fixed_perms is not None:
            perm = fixed_perms[(epoch - 1) % len(fixed_perms)].to(device)
        else:
            perm = torch.randperm(n_train, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        te0 = time.time()
        if use_cg:
            for i in range(0, n_full, batch):
                idx = perm[i:i + batch]
                x_static.copy_(tX[idx])
                y_static.copy_(tY[idx])
                graph.replay()
                if collect_batches:
                    hist["batch_loss"].append(float(loss_static))
        else:
            for i in range(0, n_full, batch):
                idx = perm[i:i + batch]
                xb, yb = tX[idx], tY[idx]
                loss = loss_fn(model(xb, x_loc), yb)
                if collect_batches:
                    hist["batch_loss"].append(float(loss))
                opt.zero_grad()
                loss.backward()
                opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        hist["epoch_time"].append(time.time() - te0)

        vp = predict(model, val_X, x_loc, device)   # eager, outside the graph
        val_mse = float(np.mean((vp - val_Y) ** 2))
        sched.step(val_mse)
        hist["val_mse"].append(val_mse)

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}

        if epoch - best_epoch >= args.patience:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    pred = predict(model, test_X, x_loc, device)
    met = forecast_metrics(pred, test_Y)

    row = dict(L=L, tau=tau, seed=seed, n_token=n_token, m=m,
               n_params=n_params, epochs=best_epoch, epochs_run=epoch,
               train_time=train_time, nrmse=met["nrmse"], nmse=met["nmse"],
               vpt03_steps=met["vpt03_steps"], vpt03_LS=met["vpt03_LS"],
               n_train=int(len(train_X)), n_test=int(len(test_X)))

    if graph is not None:
        del graph, loss_static
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row, hist


# ============================== smoke test ==================================
def _forward_equiv_report(device, m):
    """FixedTauFDON vs pilot EmbedFDON forward, all 20 configs."""
    lines = ["[1] forward equivalence vs pilot EmbedFDON "
             "(learn_tau=False, strided), same weights, random input:"]
    worst = 0.0
    for L in LOOKBACKS:
        for tau in TAU_GRID[L]:
            n_token = L // m
            ref = EmbedFDON(L, m, n_token, learn_tau=False, layout="strided",
                            fixed_tau=float(tau)).to(device)
            new = FixedTauFDON(L, m, n_token, tau).to(device)
            new.load_state_dict(ref.state_dict(), strict=False)
            ref.eval()
            new.eval()
            g = torch.Generator().manual_seed(7)
            x = torch.randn(8, L, generator=g).to(device)
            x_loc = torch.linspace(-1.0, 1.0, HORIZON).unsqueeze(1).to(device)
            with torch.no_grad():
                d = float((ref(x, x_loc) - new(x, x_loc)).abs().max())
            worst = max(worst, d)
            tag = "pure-gather" if new.pure_gather else "interp(frac>0)"
            lines.append(f"  L={L:>3} tau={tau:>2} ({tag:>15}): "
                         f"max|diff| = {d:.3e}")
            del ref, new
    lines.append(f"  => worst max|diff| over all 20 configs = {worst:.3e} "
                 f"(0.0 expected: identical pos formula and ops)")
    return lines, worst


def run_smoke(device, args):
    L_s, tau_s, seed_s = 72, 3, 2025
    m = args.m
    lines = []
    lines.append("=" * 74)
    lines.append("SMOKE TEST: fixed-tau sweep  (config L=72, tau=3, seed=2025)")
    lines.append(f"device={device} torch={torch.__version__} "
                 f"cuda={torch.version.cuda}")
    if device.type == "cuda":
        lines.append(f"gpu={torch.cuda.get_device_name(0)}")
    lines.append("=" * 74)

    raw = build_raw(seed_s, args.n_pts, args.n_traj_train, args.n_traj_val,
                    args.n_traj_test, args.noise, args.rho)
    split = (make_windows(raw["tr_noi"], raw["tr_ori"], L_s, HORIZON, args.stride)
             + make_windows(raw["va_noi"], raw["va_ori"], L_s, HORIZON, args.stride)
             + make_windows(raw["te_noi"], raw["te_ori"], L_s, HORIZON, args.stride))
    n_train = len(split[0])
    n_full = (n_train // args.batch) * args.batch
    lines.append(f"data: n_train={n_train} n_full={n_full} "
                 f"({n_full // args.batch} full batches/epoch, drop-last)")

    # --- [1] forward equivalence, all configs -------------------------------
    fw_lines, worst_fw = _forward_equiv_report(device, m)
    lines += fw_lines

    # --- [2] 5-epoch per-batch loss equivalence, identical batch order ------
    gen = torch.Generator().manual_seed(123)
    perms5 = [torch.randperm(n_train, generator=gen) for _ in range(5)]
    _, h_e5 = train_one(L_s, tau_s, seed_s, split, device, args, mode="eager",
                        fixed_perms=perms5, epochs_override=5,
                        collect_batches=True)
    _, h_c5 = train_one(L_s, tau_s, seed_s, split, device, args, mode="cg",
                        fixed_perms=perms5, epochs_override=5,
                        collect_batches=True)
    le = np.array(h_e5["batch_loss"])
    lc = np.array(h_c5["batch_loss"])
    d_max = float(np.max(np.abs(le - lc)))
    bitwise = bool(np.array_equal(le, lc))
    lines.append("")
    lines.append("[2] 5-epoch per-batch train-loss equivalence "
                 "(identical permutations, drop-last):")
    lines.append(f"  n_batches compared = {len(le)}")
    lines.append(f"  bitwise identical  = {bitwise}")
    lines.append(f"  max |loss_eager - loss_cg| = {d_max:.3e}  (require <= 1e-6)")
    ok2 = d_max <= 1e-6

    # --- [3] 30-epoch val_mse trajectory + timing ---------------------------
    gen = torch.Generator().manual_seed(456)
    perms30 = [torch.randperm(n_train, generator=gen) for _ in range(30)]
    _, h_e30 = train_one(L_s, tau_s, seed_s, split, device, args, mode="eager",
                         fixed_perms=perms30, epochs_override=30)
    _, h_c30 = train_one(L_s, tau_s, seed_s, split, device, args, mode="cg",
                         fixed_perms=perms30, epochs_override=30)
    ve = np.array(h_e30["val_mse"])
    vc = np.array(h_c30["val_mse"])
    rel = np.abs(ve - vc) / np.maximum(np.abs(ve), 1e-12)
    rel_max = float(rel.max())
    te = float(np.mean(h_e30["epoch_time"]))
    tc = float(np.mean(h_c30["epoch_time"]))
    speedup = te / max(tc, 1e-12)
    lines.append("")
    lines.append("[3] 30-epoch val_mse trajectory + per-epoch train time:")
    lines.append(f"  max relative |val_eager - val_cg| / val = {rel_max:.3e}  "
                 f"(require < 1e-4)")
    lines.append(f"  eager epoch time (train phase) = {te * 1e3:.1f} ms")
    lines.append(f"  CG    epoch time (train phase) = {tc * 1e3:.1f} ms")
    lines.append(f"  measured CG speedup = {speedup:.2f}x")
    ok3 = rel_max < 1e-4

    # pilot reference for the later sanity check (L=72 takens, tau~2.95)
    pilot_csv = os.path.join(OUT_DIR, "lorenz_embed_when_pilot.csv")
    if os.path.exists(pilot_csv):
        ref = [float(r["nrmse"]) for r in csv.DictReader(open(pilot_csv))
               if r["arm"] == "takens" and int(r["L"]) == 72]
        if ref:
            lines.append("")
            lines.append(f"[ref] pilot L=72 takens (learnable tau~2.95) "
                         f"NRMSE over {len(ref)} seeds: "
                         f"mean={np.mean(ref):.4f} "
                         f"range=[{min(ref):.4f}, {max(ref):.4f}]  "
                         f"-- full-run tau=3 NRMSE should be in this range")

    verdict = ok2 and ok3
    lines.append("")
    lines.append(f"VERDICT: {'PASS' if verdict else 'FAIL'} "
                 f"(loss-equiv {'OK' if ok2 else 'BAD'}, "
                 f"val-trajectory {'OK' if ok3 else 'BAD'}, "
                 f"forward max|diff|={worst_fw:.1e})")
    lines.append("=" * 74)

    text = "\n".join(lines)
    print(text, flush=True)
    with open(SMOKE_TXT, "w") as f:
        f.write(text + "\n")
    print(f"saved -> {SMOKE_TXT}", flush=True)
    return verdict, speedup


# ============================== sweep =======================================
def build_configs():
    cfgs = []
    for L in LOOKBACKS:
        for tau in TAU_GRID[L]:
            tau_max = (L - 1.0) / (M_FIXED - 1.0)
            if tau <= tau_max + 1e-9:
                cfgs.append((L, tau))
            else:
                print(f"[skip-config] L={L} tau={tau} infeasible "
                      f"(tau_max={tau_max:.2f})", flush=True)
    return cfgs


def load_done(path):
    done = set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            done.add((int(r["L"]), int(r["tau"]), int(r["seed"])))
    return done


def fmt_row(r):
    out = {}
    for k in ROW_KEYS:
        v = r[k]
        if isinstance(v, float):
            out[k] = f"{v:.2f}" if k == "train_time" else f"{v:.6f}"
        else:
            out[k] = v
    return out


def write_summary(detail_path, summary_path):
    rows = list(csv.DictReader(open(detail_path)))
    groups = {}
    for r in rows:
        groups.setdefault((int(r["L"]), int(r["tau"])), []).append(r)
    keys = ["L", "tau", "n_token", "m", "n_seeds", "nrmse_mean", "nrmse_std",
            "nrmse_min", "nrmse_max", "nmse_mean", "vpt03_LS_mean",
            "train_time_mean", "n_params"]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for (L, tau) in sorted(groups):
            g = groups[(L, tau)]
            v = np.array([float(r["nrmse"]) for r in g])
            tt = np.array([float(r["train_time"]) for r in g])
            w.writerow(dict(
                L=L, tau=tau, n_token=g[0]["n_token"], m=g[0]["m"],
                n_seeds=len(g),
                nrmse_mean=f"{v.mean():.6f}",
                nrmse_std=f"{v.std(ddof=1):.6f}" if len(g) > 1 else "nan",
                nrmse_min=f"{v.min():.6f}", nrmse_max=f"{v.max():.6f}",
                nmse_mean=f"{np.mean([float(r['nmse']) for r in g]):.6f}",
                vpt03_LS_mean=f"{np.mean([float(r['vpt03_LS']) for r in g]):.4f}",
                train_time_mean=f"{tt.mean():.2f}",
                n_params=g[0]["n_params"]))
    print(f"Saved -> {summary_path}", flush=True)


def run_sweep(device, args, seeds, only=None):
    configs = build_configs()
    if only is not None:
        L0, tau0, seed0 = only
        assert (L0, tau0) in configs, f"config L={L0} tau={tau0} not in grid"
        seeds = [seed0]
        configs = [(L0, tau0)]

    done = load_done(DETAIL_CSV)
    write_header = not os.path.exists(DETAIL_CSV)
    print(f"device={device} mode={'eager' if args.eager else 'cuda-graph'} "
          f"configs={len(configs)} seeds={seeds} "
          f"(already done: {len(done)})", flush=True)

    with open(DETAIL_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ROW_KEYS)
        if write_header:
            w.writeheader()
            f.flush()
        for seed in seeds:
            raw = build_raw(seed, args.n_pts, args.n_traj_train,
                            args.n_traj_val, args.n_traj_test,
                            args.noise, args.rho)
            print(f"[seed {seed}] raw trajectories ready", flush=True)
            for (L, tau) in configs:
                if (L, tau, seed) in done:
                    print(f"[SKIP] L={L} tau={tau} seed={seed} done",
                          flush=True)
                    continue
                tr = make_windows(raw["tr_noi"], raw["tr_ori"], L, HORIZON,
                                  args.stride)
                va = make_windows(raw["va_noi"], raw["va_ori"], L, HORIZON,
                                  args.stride)
                te = make_windows(raw["te_noi"], raw["te_ori"], L, HORIZON,
                                  args.stride)
                ac1, pr = window_diagnostics(te[0])
                split = tr + va + te
                mode = "eager" if args.eager else "cg"
                row, _ = train_one(L, tau, seed, split, device, args,
                                   mode=mode)
                row["ac1"] = ac1
                row["pr"] = pr
                row["L_over_LS"] = L / LS_STEPS
                w.writerow(fmt_row(row))
                f.flush()
                print(f"[done] L={L} tau={tau} seed={seed}: "
                      f"nrmse={row['nrmse']:.4f} nmse={row['nmse']:.4f} "
                      f"vpt@0.3={row['vpt03_LS']:.2f}LS "
                      f"ep={row['epochs']}/{row['epochs_run']} "
                      f"params={row['n_params']} "
                      f"t={row['train_time']:.0f}s", flush=True)

    if os.path.exists(DETAIL_CSV):
        write_summary(DETAIL_CSV, SUMMARY_CSV)


# ============================== main ========================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str,
                    default="2025,2026,2027,2028,2029,"
                            "2030,2031,2032,2033,2034")
    ap.add_argument("--m", type=int, default=M_FIXED)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--rho", type=float, default=28.0)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--n-traj-train", type=int, default=6)
    ap.add_argument("--n-traj-val", type=int, default=2)
    ap.add_argument("--n-traj-test", type=int, default=4)
    ap.add_argument("--n-pts", type=int, default=4000)
    ap.add_argument("--smoke", action="store_true",
                    help="run the eager-vs-CG equivalence smoke test and exit")
    ap.add_argument("--eager", action="store_true",
                    help="disable CUDA graph (debug; sweep default is CG)")
    ap.add_argument("--only", type=str, default="",
                    help="single run 'L,tau,seed' (still appends to the CSV)")
    args = ap.parse_args()

    if args.m != M_FIXED:
        raise SystemExit(f"m must be {M_FIXED} for this sweep (grid assumes it)")

    device = get_device()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.smoke:
        ok, speedup = run_smoke(device, args)
        if not ok:
            raise SystemExit("smoke test FAILED - do not launch the sweep")
        return

    only = None
    if args.only:
        parts = [int(v) for v in args.only.split(",")]
        assert len(parts) == 3, "--only expects 'L,tau,seed'"
        only = tuple(parts)
    run_sweep(device, args, seeds, only=only)


if __name__ == "__main__":
    main()
