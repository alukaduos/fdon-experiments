# -*- coding: utf-8 -*-
"""Closed-loop autoregressive rollout + valid prediction time (VPT).

Closed-loop protocol: initial lookback is a noisy window; each roll predicts
the next horizon steps, and the forecast is fed back as the next lookback
(no noise re-injection, since the model is a denoiser). VPT is computed from
the stepwise NRMSE (averaged over several start points) against clean truth.
"""
import numpy as np
import torch


@torch.no_grad()
def closed_loop_rollout(model, noisy_traj, clean_traj, start, lookback, horizon,
                        n_rolls, device, x_loc):
    """Return (forecast, truth), each of length up to n_rolls*horizon."""
    cur = noisy_traj[start:start + lookback].astype(np.float32)
    preds, truths = [], []
    for r in range(n_rolls):
        pred = model(torch.from_numpy(cur)[None].to(device),
                     x_loc).cpu().numpy()[0]
        s = start + lookback + r * horizon
        e = s + horizon
        if e > len(clean_traj):
            break
        preds.append(pred)
        truths.append(clean_traj[s:e])
        cur = pred.astype(np.float32)          # closed loop: feed the forecast back
    if not preds:
        return None, None
    return np.concatenate(preds), np.concatenate(truths)


def rollout_stepwise_nrmse(model, noisy_traj, clean_traj, starts, lookback,
                           horizon, n_rolls, device, x_loc, std):
    """Average per-step NRMSE across several closed-loop start points."""
    errs = []
    for st in starts:
        pred, truth = closed_loop_rollout(model, noisy_traj, clean_traj, st,
                                          lookback, horizon, n_rolls, device, x_loc)
        if pred is None:
            continue
        errs.append(pred - truth)
    if not errs:
        return None
    L = min(len(e) for e in errs)
    E = np.stack([e[:L] for e in errs])        # (n_start, L)
    rmse = np.sqrt(np.mean(E ** 2, axis=0))    # (L,)
    return rmse / std


def vpt_from_nrmse(nrmse, threshold, ls_steps, skip=10):
    """First step (after `skip` warm-up steps) where NRMSE exceeds threshold.

    The first few steps carry an initial transient that is not informative of
    predictability, so they are ignored. Returns (steps, steps/ls); if the
    threshold is never crossed, returns the full length (i.e. the ceiling).
    """
    nrmse = np.asarray(nrmse, dtype=np.float64)
    if skip > 0:
        nrmse = nrmse[skip:]
    exceed = np.where(nrmse > threshold)[0]
    steps = (int(exceed[0]) + skip) if len(exceed) > 0 else (len(nrmse) + skip)
    return steps, steps / float(ls_steps)
