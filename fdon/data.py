# -*- coding: utf-8 -*-
"""MG data loading / windowing / noise injection for fdon_2611.

Data source: mg_data.npz (48 independent trajectories x 20000 steps, lambda
self-check PASSED: rate_mid=0.00337, saturated=0.458). Train/val/test split =
40/4/4 trajectories, zero-shot = unseen initial conditions.

Noise convention (matches lorenz_gen.add_noise): additive Gaussian
  noisy = clean + N(0, strength * std(clean)), std over the whole trajectory
  tensor (global attractor scale). MG 20% -> strength=0.2, Lorenz 10% -> 0.1.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DATA_PATH = os.path.join(REPO_ROOT, "data", "synthetic", "mg_data.npz")

# 1-LS arm (lambda=0.005, dt=1 -> LS=200; d=28, tau=7 -> N=196)
LOOKBACK = 196
HORIZON = 196
STRIDE_TRAIN = 20
STRIDE_EVAL = 20

# Per-system configs: data file, scale recipe, and FDON widths.
# MG: widened 256 (the 196->128 waist would bottleneck). Lorenz: 128 (36->128 up-projects).
SYSTEMS = {
    "mg": dict(lam=0.005, LS=200, d=28, tau=7, lookback=196, horizon=196,
               stride_train=20, stride_eval=20, data_file="mg_data.npz",
               branch_hidden=(256,), trunk_hidden=(256,),
               in_fnn=(256, 256), out_fnn=(256,)),
    "lorenz": dict(lam=0.8917, LS=37, d=12, tau=3, lookback=36, horizon=36,
                   stride_train=3, stride_eval=3, data_file="lorenz_data.npz",
                   branch_hidden=(128,), trunk_hidden=(128,),
                   in_fnn=(128, 128), out_fnn=(128,)),
}


def system_config(system):
    return SYSTEMS[system]


def load_data(system="mg"):
    """Return (trajs float32 (n_traj, L), meta dict) for a system."""
    fname = SYSTEMS[system]["data_file"]
    d = np.load(os.path.join(REPO_ROOT, "data", "synthetic", fname), allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    return d["trajs"].astype(np.float32), meta


def load_mg():
    """Backward-compatible wrapper."""
    return load_data("mg")


def make_idx(traj_ids, traj_len, lookback, horizon, stride):
    """Enumerate (traj_id, offset) window origins."""
    ts, os_ = [], []
    for k in traj_ids:
        for o in range(0, traj_len - lookback - horizon + 1, stride):
            ts.append(k)
            os_.append(o)
    return np.array(ts, dtype=np.int64), np.array(os_, dtype=np.int64)


def add_noise(trajs, strength, seed):
    """Additive Gaussian noise: noisy = trajs + N(0, strength*std(trajs))."""
    rng = np.random.RandomState(seed)
    std = float(np.std(trajs))
    return (trajs + rng.normal(0.0, strength * std, size=trajs.shape)).astype(np.float32)


def prepare(noise_str, seed, meta=None, trajs=None):
    """Load data, optionally inject noise, and return window index sets.

    Returns dict: trajs (clean), inputs (noisy if noise_str>0 else clean),
    meta, and idx dictionaries (train/val/test origin arrays).
    """
    if trajs is None or meta is None:
        trajs, meta = load_mg()
    n_train = int(meta["n_train"])
    n_val = int(meta["n_val"])
    n_test = int(meta["n_test"])
    n_traj = trajs.shape[0]
    L = trajs.shape[1]

    inputs = add_noise(trajs, noise_str, seed) if noise_str > 0 else trajs

    def idx(ids, stride):
        return make_idx(ids, L, LOOKBACK, HORIZON, stride)

    it, ot = idx(np.arange(n_train), STRIDE_TRAIN)
    iv, ov = idx(np.arange(n_train, n_train + n_val), STRIDE_EVAL)
    ie, oe = idx(np.arange(n_train + n_val, n_train + n_val + n_test), STRIDE_EVAL)

    return dict(trajs=trajs, inputs=inputs, meta=meta,
                idx_train=(it, ot), idx_val=(iv, ov), idx_test=(ie, oe),
                n_train=n_train, n_val=n_val, n_test=n_test, n_traj=n_traj)
