# -*- coding: utf-8 -*-
"""Windowed two-layer leaky Deep ESN trained on the SAME 196-step history as
Deepened FDON-nowrap (task-3 supplement 2, 2026-11-11).

Why a NEW fit is required
-------------------------
The ESN frozen in esn_vs_fdon/ was fitted by streaming a whole 20,000-step
trajectory from a zero reservoir state with washout=588. Its readout therefore
maps a *synchronised* reservoir state to the next sample. If inference is
given only the 196 real steps that FDON-nowrap consumes, the reservoir is not
yet synchronised and the first-step error is ~1.7 instead of ~0.002: an
artefact of a train/test mismatch, not a statement about model capacity.

Here the training unit is the WINDOW, exactly as for FDON-nowrap:
    sample = (196 real steps [s-196, s) -> zero-state reservoir warm-up
              -> state x2 -> target x[s])
Every window starts from a fresh zero reservoir state, so the state
distribution seen at fit time is identical to the state distribution at the
forecast origin.

After the warm-up each window continues under TEACHER FORCING with the true
signal for `teacher_steps` further steps (=196, the FDON-nowrap horizon), and
every one of those states is also a (state -> next true value) Ridge sample.
This broadens the state distribution on which Wout is constrained, from a single
terminal state per window to the states visited along the true trajectory. A
readout fitted on the terminal state alone diverges in free run as soon as its
own (slightly wrong) prediction is fed back. Teacher forcing is therefore a
necessary condition for stability in this setting, NOT a guarantee that
free-run outputs stay on the attractor: it adds training samples but imposes
no constraint; boundedness comes from the saturating tanh and leaky
integration, and a train/inference distribution gap (exposure bias) remains.
The true values used here have the same 196-step horizon as FDON-nowrap's
training labels, so no extra information is available at inference time.

Inference consumes the same 196 real steps, reads out step 1 from that state,
then feeds back its own prediction autoregressively.

Reservoir equations, weight-initialisation order and the Ridge readout are
unchanged from the reference implementation
(case2_compare/paper1/Echo_State_Chaotic_Time-Series/lorenz_recur_esn_3.py):

    x1 <- (1-a1)*x1 + a1*tanh(Win*u + W1@x1)
    x2 <- (1-a2)*x2 + a2*tanh(W12@x1 + W2@x2)
    y   = Wout @ x2

Batched GEMM warm-up: B windows are advanced in parallel as matrices
(r1, B) / (r2, B), which makes ~1e5 independent 196-step warm-ups practical.
"""
from __future__ import annotations

import json
import time

import numpy as np


class WindowDeepESN:
    """Two-layer leaky DeepESN fitted on fixed-length history windows."""

    def __init__(self, res_size1=500, res_size2=500,
                 rho1=0.9, rho2=0.9,
                 input_scale=1.0, inter_scale=1.0,
                 alpha1=0.1, alpha2=0.1,
                 lookback=196, seed=2025):
        self.res1, self.res2 = int(res_size1), int(res_size2)
        self.a1, self.a2 = float(alpha1), float(alpha2)
        self.lookback, self.seed = int(lookback), int(seed)
        self.hparams = dict(res_size1=self.res1, res_size2=self.res2,
                            rho1=float(rho1), rho2=float(rho2),
                            input_scale=float(input_scale),
                            inter_scale=float(inter_scale),
                            alpha1=self.a1, alpha2=self.a2,
                            lookback=self.lookback, seed=self.seed)
        # Identical generator and draw order as the reference implementation.
        rng = np.random.RandomState(self.seed)
        self.Win = (rng.rand(self.res1, 1) - 0.5) * float(input_scale)
        self.W1 = self._reservoir_matrix(rng, self.res1, float(rho1))
        self.W12 = (rng.rand(self.res2, self.res1) - 0.5) * float(inter_scale)
        self.W2 = self._reservoir_matrix(rng, self.res2, float(rho2))
        self.Wout = None
        self.reg_lambda = None
        self.fit_report = None

    @staticmethod
    def _reservoir_matrix(rng, size, rho):
        W = rng.randn(size, size)
        radius = float(np.max(np.abs(np.linalg.eigvals(W))))
        if not np.isfinite(radius) or radius <= 0.0:
            raise RuntimeError("degenerate reservoir: zero spectral radius")
        return W * (rho / radius)

    # ------------------------------------------------------------------
    def _advance(self, X1, X2, u):
        """Advance B reservoir states in parallel. u has shape (B,)."""
        X1 = (1.0 - self.a1) * X1 + self.a1 * np.tanh(
            self.Win * u[None, :] + self.W1 @ X1)
        X2 = (1.0 - self.a2) * X2 + self.a2 * np.tanh(
            self.W12 @ X1 + self.W2 @ X2)
        return X1, X2

    def _zero_state(self, B):
        return (np.zeros((self.res1, B), dtype=np.float64),
                np.zeros((self.res2, B), dtype=np.float64))

    def _warm(self, H):
        """H: (B, lookback) real histories -> terminal states (r1,B),(r2,B)."""
        X1, X2 = self._zero_state(H.shape[0])
        for t in range(self.lookback):
            X1, X2 = self._advance(X1, X2, H[:, t])
        return X1, X2

    # ------------------------------------------------------------------
    def _moments(self, trajs, stride, block, teacher_steps, log=None):
        """Stream S'S, S'y, y'y over window + teacher-forced samples.

        For each batch of window origins s:
          * warm up from a zero state on traj[s-L:s]  -> state predicts traj[s]
          * feed the TRUE traj[s], traj[s+1], ... for `teacher_steps` steps
            and collect each resulting state with its next true value.
        """
        XtX = np.zeros((self.res2, self.res2), dtype=np.float64)
        Xty = np.zeros(self.res2, dtype=np.float64)
        yy = 0.0
        n = 0
        for j, traj in enumerate(trajs):
            max_s = len(traj) - teacher_steps - 1
            origins = np.arange(self.lookback, max_s + 1, stride)
            for k in range(0, len(origins), block):
                s = origins[k:k + block]
                B = len(s)
                H = np.stack([traj[q - self.lookback:q] for q in s])
                X1, X2 = self._warm(H)
                # terminal warm-up state -> x[s]
                y = np.asarray(traj[s], dtype=np.float64)
                S = X2.T                       # (B, r2)
                XtX += S.T @ S
                Xty += S.T @ y
                yy += float(y @ y)
                n += B
                # teacher-forced continuation -> x[s+1] ... x[s+K]
                for t in range(teacher_steps):
                    u = np.asarray(traj[s + t], dtype=np.float64)
                    X1, X2 = self._advance(X1, X2, u)
                    y = np.asarray(traj[s + t + 1], dtype=np.float64)
                    S = X2.T
                    XtX += S.T @ S
                    Xty += S.T @ y
                    yy += float(y @ y)
                    n += B
            if log is not None:
                log(f"[ESN] windows: trajectory {j + 1}/{len(trajs)} done, "
                    f"cumulative samples={n:,}")
        return XtX, Xty, yy, n

    @staticmethod
    def _ridge_rmse(XtX, Xty, yy, n, Wout):
        mse = (yy - 2.0 * Wout.dot(Xty) + Wout.dot(XtX).dot(Wout)) / max(n, 1)
        return float(np.sqrt(max(mse, 0.0)))

    def fit(self, train_trajs, val_trajs, std=1.0,
            reg_lambdas=(1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6),
            stride=20, block=2048, teacher_steps=196, log=print):
        """Window Ridge fit; penalty selected on the validation split only."""
        t0 = time.time()
        log(f"[ESN] window fit: lookback={self.lookback}, "
            f"teacher_steps={teacher_steps}, stride={stride}, block={block}, "
            f"train trajs={len(train_trajs)}, val trajs={len(val_trajs)}")
        trX, trY, trYY, trN = self._moments(
            train_trajs, stride, block, teacher_steps, log)
        vaX, vaY, vaYY, vaN = self._moments(
            val_trajs, stride, block, teacher_steps, log)
        log(f"[ESN] samples: train={trN:,} val={vaN:,} "
            f"| moments time={time.time() - t0:.1f}s")

        eye = np.eye(self.res2)
        scan = []
        for lam in reg_lambdas:
            Wout = np.linalg.solve(trX + float(lam) * eye, trY)
            r_tr = self._ridge_rmse(trX, trY, trYY, trN, Wout)
            r_va = self._ridge_rmse(vaX, vaY, vaYY, vaN, Wout)
            scan.append(dict(reg_lambda=float(lam), Wout=Wout,
                             train_rmse=r_tr, train_nrmse=r_tr / std,
                             val_rmse=r_va, val_nrmse=r_va / std))
        best = min(scan, key=lambda r: r["val_rmse"])
        self.Wout = best["Wout"].copy()
        self.reg_lambda = best["reg_lambda"]
        log(f"[ESN] selected reg_lambda={self.reg_lambda:g} | "
            f"train 1-step NRMSE={best['train_nrmse']:.5f} | "
            f"val 1-step NRMSE={best['val_nrmse']:.5f} | "
            f"fit time={time.time() - t0:.1f}s")

        ridge_scan = [dict(reg_lambda=r["reg_lambda"],
                           train_nrmse=round(r["train_nrmse"], 6),
                           val_nrmse=round(r["val_nrmse"], 6))
                      for r in scan]
        stats = dict(n_train_windows=int(trN // (teacher_steps + 1)),
                     n_val_windows=int(vaN // (teacher_steps + 1)),
                     n_train_samples=int(trN), n_val_samples=int(vaN),
                     stride=int(stride), block=int(block),
                     lookback=self.lookback,
                     teacher_steps=int(teacher_steps),
                     fit_time_sec=round(time.time() - t0, 2))
        self.fit_report = dict(ridge_scan=ridge_scan, fit_stats=stats)
        return ridge_scan, stats

    # ------------------------------------------------------------------
    def closed_forecast(self, history, horizon):
        """Autonomous rollout from exactly `lookback` real samples.

        Step 1 is the readout of the state reached after the 196-step history
        has been consumed once from a zero state -- the same construction as
        every training window. Every later step feeds back its own prediction.
        """
        if self.Wout is None:
            raise RuntimeError("fit()/load() must run before forecasting")
        h = np.asarray(history, dtype=np.float64)
        if h.ndim != 1 or len(h) != self.lookback:
            raise ValueError(f"history must be 1-D of length {self.lookback}")
        horizon = int(horizon)
        X1, X2 = self._warm(h[None, :])
        y = float(self.Wout @ X2[:, 0])
        preds = np.empty(horizon, dtype=np.float64)
        u = np.empty(1, dtype=np.float64)
        for k in range(horizon):
            preds[k] = y
            u[0] = y
            X1, X2 = self._advance(X1, X2, u)
            y = float(self.Wout @ X2[:, 0])
        return preds

    # ------------------------------------------------------------------
    def save(self, path, fit_report=None):
        np.savez_compressed(
            path, Win=self.Win, W1=self.W1, W12=self.W12, W2=self.W2,
            Wout=self.Wout,
            meta=np.array(json.dumps(dict(
                hparams=self.hparams, reg_lambda=self.reg_lambda,
                fit_report=fit_report if fit_report is not None
                else self.fit_report))))

    @classmethod
    def load(cls, path, log=print):
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        hp = meta["hparams"]
        obj = cls.__new__(cls)          # skip the (expensive) eigvals re-init
        obj.res1, obj.res2 = int(hp["res_size1"]), int(hp["res_size2"])
        obj.a1, obj.a2 = float(hp["alpha1"]), float(hp["alpha2"])
        obj.lookback, obj.seed = int(hp["lookback"]), int(hp["seed"])
        obj.hparams = hp
        obj.Win, obj.W1 = z["Win"], z["W1"]
        obj.W12, obj.W2 = z["W12"], z["W2"]
        obj.Wout = z["Wout"]
        obj.reg_lambda = float(meta["reg_lambda"])
        obj.fit_report = meta.get("fit_report")
        log(f"[ESN] window weights loaded from {path} "
            f"(lookback={obj.lookback}, reg_lambda={obj.reg_lambda:g})")
        return obj
