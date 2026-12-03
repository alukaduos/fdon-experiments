# -*- coding: utf-8 -*-
"""Metrics: pointwise errors + valid prediction time (VPT)."""
import numpy as np


def compute_metrics(pred, true):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    mae = float(np.mean(np.abs(pred - true)))
    mse = float(np.mean((pred - true) ** 2))
    rmse = float(np.sqrt(mse))
    std = float(np.std(true))
    return dict(mae=mae, mse=mse, rmse=rmse,
                nmse=mse / (std ** 2), nrmse=rmse / std)


def stepwise_rmse(pred, true):
    """Per-time-step RMSE across samples: shape (horizon,)."""
    err = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return np.sqrt(np.mean(err ** 2, axis=0))


def stepwise_nrmse(pred, true, std):
    """Per-time-step NRMSE across samples: shape (horizon,)."""
    return stepwise_rmse(pred, true) / std


def vpt(pred, true, threshold, ls_steps, std, skip=10):
    """Valid prediction time: first step (after `skip` warm-up steps) where the
    stepwise NRMSE exceeds threshold.

    Returns (steps, ls): the crossing step and its value in Lyapunov scales.
    If the horizon never crosses the threshold, returns the full horizon.
    """
    nr = stepwise_nrmse(pred, true, std)
    if skip > 0:
        nr = nr[skip:]
    exceed = np.where(nr > threshold)[0]
    steps = (int(exceed[0]) + skip) if len(exceed) > 0 else (len(nr) + skip)
    return steps, steps / float(ls_steps)
