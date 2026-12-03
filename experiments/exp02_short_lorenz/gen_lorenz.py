# -*- coding: utf-8 -*-
"""Lorenz-63 data generation for fdon_2611 (task 2, short-term prediction).

System: canonical Lorenz-63 sigma=10, beta=8/3, rho=28, sampled every dt=0.03,
RK4 integrator (substep h=dt/3), x-sequence only.

Scale recipe (same as MG in gen_mg.py):
  lambda_step = lambda_cont * dt = 0.8917 * 0.03 ~ 0.02675
  LS    = floor(1 / lambda_step)  = 37   (1 Lyapunov scale in steps)
  d     = 2*floor(sqrt(LS))       = 12   (embedding dim)
  tau   = floor(LS / d)           = 3    (delay)
  N     = d * tau                 = 36   (lookback = horizon)

Data: 40 independent trajectories x 10000 steps (burn 2000), random initial
conditions -> zero-shot = unseen ICs (train/val/test = 32/4/4 trajectories).

lambda_eff self-check (hard gate, mirrors MG): two trajectories initialised
1e-6 apart must diverge exponentially with rate ~ lambda_step and saturate at
the attractor scale; otherwise abort (data not chaotic).
"""
import json
import os
import time

import numpy as np

SIGMA = 10.0
BETA = 8.0 / 3.0
RHO = 28.0
DT = 0.03
LAMBDA_CONT = 0.8917          # largest Lyapunov exponent per unit time
LAMBDA_STEP = LAMBDA_CONT * DT  # ~0.02675 per sample step

LS = int(1.0 / LAMBDA_STEP)   # 37
D_EMB = 2 * int(np.sqrt(LS))  # 12
TAU = LS // D_EMB             # 3
LOOKBACK = D_EMB * TAU        # 36
HORIZON = LOOKBACK            # 36

N_TRAJ = 40
TRAJ_LEN = 10000
BURN = 2000
N_TRAIN, N_VAL, N_TEST = 32, 4, 4
STRIDE_TRAIN = 3
STRIDE_EVAL = 3

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def lorenz_deriv(states):
    """states: (n, 3) -> (n, 3)."""
    x, y, z = states[:, 0], states[:, 1], states[:, 2]
    return np.stack([SIGMA * (y - x),
                     x * (RHO - z) - y,
                     x * y - BETA * z], axis=1)


def integrate_batch(x0, n_pts, h=None):
    """RK4 from x0 (n,3), sample x every DT, return (n, n_pts) x-sequences.

    `n_pts` is the number of POST-burn samples returned.
    """
    if h is None:
        h = DT / 3.0
    sps = int(round(DT / h))
    total = (n_pts + BURN) * sps
    s = x0.astype(np.float64).copy()
    xs = np.empty((x0.shape[0], n_pts), dtype=np.float64)
    cnt = 0
    for i in range(total):
        k1 = lorenz_deriv(s)
        k2 = lorenz_deriv(s + h / 2 * k1)
        k3 = lorenz_deriv(s + h / 2 * k2)
        k4 = lorenz_deriv(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i >= BURN * sps and (i - BURN * sps) % sps == 0:
            xs[:, cnt] = s[:, 0]
            cnt += 1
            if cnt >= n_pts:
                break
    return xs


def lambda_check(n_steps=8000, xi=1e-6):
    """Two trajectories xi apart; chaotic => exponential divergence rate
    ~ LAMBDA_STEP and saturation at the attractor scale."""
    x0 = np.array([[0.1, 0.1, 0.1],
                   [0.1 + xi, 0.1, 0.1]])
    X = integrate_batch(x0, n_steps)
    d = np.abs(X[0] - X[1])
    rows = []
    for t in [100, 200, 400, 800, 1600, 3200, 5000, n_steps - 1]:
        rate = np.log(max(d[t], 1e-300) / xi) / t
        rows.append((t, float(d[t]), float(rate)))
    return rows


def make_idx(traj_ids, traj_len, stride):
    ts, os_ = [], []
    for k in traj_ids:
        for o in range(0, traj_len - LOOKBACK - HORIZON + 1, stride):
            ts.append(k)
            os_.append(o)
    return np.array(ts, dtype=np.int32), np.array(os_, dtype=np.int32)


def main():
    t0 = time.time()
    print(f"[Lorenz data] sigma={SIGMA} beta={BETA} rho={RHO} dt={DT}")
    print(f"[Lorenz data] lambda_cont={LAMBDA_CONT} -> lambda_step={LAMBDA_STEP:.5f} "
          f"-> LS={LS}")
    print(f"[Lorenz data] d={D_EMB} tau={TAU} lookback=horizon={LOOKBACK}")
    print(f"[Lorenz data] {N_TRAJ} trajs x {TRAJ_LEN} (burn {BURN}), "
          f"train/val/test = {N_TRAIN}/{N_VAL}/{N_TEST} (zero-shot ICs)")

    # ---- 1. lambda self-check (hard gate) ----
    print("\n[1] lambda_eff self-check (two trajectories 1e-6 apart)")
    rows = lambda_check()
    for t, d, r in rows:
        print(f"    t={t:6d}  |d|={d:.3e}  rate={r:+.5f}")
    rate_mid = np.mean([r for t, d, r in rows if t in (400, 800)])
    saturated = max(d for t, d, r in rows if t >= 3200)
    ok_rate = 0.015 <= rate_mid <= 0.040
    ok_sat = saturated > 1.0
    print(f"  => rate(400-800)={rate_mid:+.5f} (target ~{LAMBDA_STEP:.4f}), "
          f"saturated |d|={saturated:.2f}")
    print(f"  => SELF-CHECK {'PASS' if (ok_rate and ok_sat) else 'FAIL'}")
    if not (ok_rate and ok_sat):
        raise SystemExit("ABORT: Lorenz data not chaotic. Fix integrator/sampling.")

    # ---- 2. generate trajectories ----
    print("\n[2] generating trajectories")
    rng = np.random.RandomState(20261103)
    x_inits = rng.uniform(-1.0, 1.0, (N_TRAJ, 3))
    trajs = integrate_batch(x_inits, TRAJ_LEN)
    print(f"  trajs shape={trajs.shape} std={trajs.std():.4f} "
          f"range=[{trajs.min():.3f}, {trajs.max():.3f}] t={time.time()-t0:.1f}s")

    # ---- 3. window indices ----
    tr = np.arange(N_TRAIN)
    va = np.arange(N_TRAIN, N_TRAIN + N_VAL)
    te = np.arange(N_TRAIN + N_VAL, N_TRAJ)
    it, ot = make_idx(tr, TRAJ_LEN, STRIDE_TRAIN)
    iv, ov = make_idx(va, TRAJ_LEN, STRIDE_EVAL)
    ie, oe = make_idx(te, TRAJ_LEN, STRIDE_EVAL)
    print(f"  train windows={len(it)} (stride {STRIDE_TRAIN})  "
          f"val={len(iv)} test={len(ie)} (stride {STRIDE_EVAL})")

    meta = dict(sigma=SIGMA, beta=BETA, rho=RHO, dt=DT,
                lam_cont=LAMBDA_CONT, lam_step=float(LAMBDA_STEP), LS=LS,
                d_emb=D_EMB, tau=TAU, lookback=LOOKBACK, horizon=HORIZON,
                n_traj=N_TRAJ, traj_len=TRAJ_LEN, burn=BURN,
                n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST,
                stride_train=STRIDE_TRAIN, stride_eval=STRIDE_EVAL,
                lambda_check=dict(rate_mid=float(rate_mid), saturated=float(saturated),
                                  pass_bool=bool(ok_rate and ok_sat)),
                integrator="RK4 (substep h=dt/3), x-sequence only")
    out = os.path.join(DATA_DIR, "lorenz_data.npz")
    np.savez_compressed(out, trajs=trajs.astype(np.float32),
                        idx_t_train=it, idx_o_train=ot,
                        idx_t_val=iv, idx_o_val=ov,
                        idx_t_test=ie, idx_o_test=oe,
                        meta=json.dumps(meta))
    print(f"\n[done] saved {out}  total {time.time()-t0:.1f}s")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
