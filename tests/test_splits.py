"""Trajectory-level split isolation and cached opgen protocol (CPU)."""
import json

import numpy as np

from conftest import ROOT, read_json
from fdon.data import add_noise, make_idx, system_config


def _synthetic(key):
    z = np.load(ROOT / "data" / "synthetic" / f"{key}.npz", allow_pickle=True)
    return z["trajs"].astype(np.float32), json.loads(str(z["meta"]))


def test_mg_split_is_40_4_4_and_disjoint():
    trajs, meta = _synthetic("mg_data")
    assert trajs.shape == (48, 20000)
    n_train, n_val, n_test = meta["n_train"], meta["n_val"], meta["n_test"]
    assert (n_train, n_val, n_test) == (40, 4, 4)
    ids_train = set(range(n_train))
    ids_val = set(range(n_train, n_train + n_val))
    ids_test = set(range(n_train + n_val, n_train + n_val + n_test))
    assert ids_train.isdisjoint(ids_val)
    assert ids_train.isdisjoint(ids_test)
    assert ids_val.isdisjoint(ids_test)


def test_lorenz_split_is_32_4_4():
    trajs, meta = _synthetic("lorenz_data")
    assert trajs.shape[0] == 40
    assert (meta["n_train"], meta["n_val"], meta["n_test"]) == (32, 4, 4)
    cfg = system_config("lorenz")
    assert cfg["lookback"] == cfg["horizon"] == 36
    assert cfg["stride_train"] == cfg["stride_eval"] == 3
    assert cfg["tau"] == 3 and cfg["d"] == 12


def test_make_idx_no_cross_trajectory_windows():
    tid, off = make_idx([0, 1], traj_len=1000, lookback=196, horizon=196, stride=20)
    assert set(tid) == {0, 1}
    assert (off >= 0).all()
    assert (off + 196 + 196 <= 1000).all()
    assert np.all(np.diff(off[tid == 0]) == 20)
    assert np.all(np.diff(off[tid == 1]) == 20)


def test_add_noise_deterministic_and_scaled():
    x = np.arange(100, dtype=np.float32)
    a = add_noise(x, 0.2, 2025)
    b = add_noise(x, 0.2, 2025)
    assert np.array_equal(a, b)
    noise = a - x
    expected = 0.2 * float(np.std(x))
    # 100 draws: allow sampling variation, while still detecting a wrong scale.
    assert abs(float(np.std(noise)) - expected) < 0.15 * expected


def test_opgen_train_test_rho_disjoint_and_x16_cache_count():
    cfg7 = read_json("configs/exp07.json")
    cfg9 = read_json("configs/exp09.json")
    for cfg in (cfg7, cfg9):
        train = set(cfg["data"]["rho_train"])
        test = set(cfg["data"]["rho_test"])
        assert train.isdisjoint(test)
        assert train == {26, 28, 30}
        assert test == {25, 27, 31}
    caches = sorted((ROOT / "data" / "opgen").glob("ds_seed*_x16.npz"))
    assert len(caches) == 20
    assert not list((ROOT / "data" / "opgen").glob("ds_seed*_x0.npz"))
    assert not list((ROOT / "data" / "opgen").glob("ds_seed*_x8.npz"))
