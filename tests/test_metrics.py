"""Metric definitions plus frozen NRMSE/VPT values (CPU)."""
import json

import numpy as np

from conftest import ROOT, read_csv
from fdon.metrics import compute_metrics, stepwise_nrmse, vpt


def test_compute_metrics_known_values():
    pred = np.array([1.0, 2.0, 3.0])
    true = np.array([1.0, 2.0, 5.0])
    m = compute_metrics(pred, true)
    assert abs(m["mae"] - 2 / 3) < 1e-9
    assert abs(m["mse"] - 4 / 3) < 1e-9
    assert abs(m["rmse"] - np.sqrt(4 / 3)) < 1e-9
    assert abs(m["nrmse"] - m["rmse"] / np.std(true)) < 1e-9


def test_stepwise_nrmse_shape_and_zero():
    true = np.random.RandomState(0).randn(8, 36).astype(np.float32)
    std = float(np.std(true))
    nr = stepwise_nrmse(true, true, std)
    assert nr.shape == (36,)
    assert np.allclose(nr, 0.0, atol=1e-6)


def test_vpt_first_crossing_and_censored():
    true = np.zeros((1, 10))
    pred = np.linspace(0, 0.9, 10).reshape(1, -1)
    steps, ls = vpt(pred, true, threshold=0.5, ls_steps=10, std=1.0, skip=0)
    assert steps == 6 and abs(ls - 0.6) < 1e-9
    steps, ls = vpt(pred, true, threshold=10.0, ls_steps=10, std=1.0, skip=0)
    assert steps == 10 and abs(ls - 1.0) < 1e-9


def test_frozen_exp01_prediction_nrmse_matches_csv():
    z = np.load(ROOT / "results" / "exp01" / "pred_mg_noisefree_w256_seed2025.npz")
    recomputed = compute_metrics(z["pred"], z["true"])["nrmse"]
    row = read_csv("results/exp01/mg_noisefree_w256.csv")[0]
    assert abs(recomputed - float(row["nrmse"])) < 1e-6
    assert abs(recomputed - 0.017241) < 1e-6


def test_frozen_exp05_vpt_mean_matches_summary():
    z = np.load(ROOT / "results" / "exp05" / "closed10_nrmse_curves.npz",
                allow_pickle=True)
    idx = list(z["thresholds"]).index(0.5)
    frozen_vpt_ls = z["vpt_main_per"][idx] / float(z["LS"])
    with open(ROOT / "results" / "exp05" / "closed10_3models_summary.json",
              encoding="utf-8-sig") as f:
        summary = json.load(f)
    paper_value = summary["models"]["Task-1 FDON"]["vpt_mean_ls"][idx]
    assert abs(float(frozen_vpt_ls.mean()) - float(paper_value)) < 1e-6
    assert abs(float(paper_value) - 4.12625) < 1e-6
