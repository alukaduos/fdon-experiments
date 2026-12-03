# -*- coding: utf-8 -*-
"""Two-layer leaky Deep ESN with a linear Ridge readout (task-3 supplement).

Reference
---------
F:/PythonProject_DON/case2_compare/paper1/Echo_State_Chaotic_Time-Series/
lorenz_recur_esn.py, lorenz_recur_esn_3.py :: DeepESNRollingForecaster

The reservoir equations, the weight-initialisation order and the Ridge
readout are inherited unchanged:

    x1 <- (1-a1)*x1 + a1*tanh(Win*u + W1@x1)
    x2 <- (1-a2)*x2 + a2*tanh(W12@x1 + W2@x2)
    y   = Wout @ x2

with W1, W2 drawn from N(0,1) and rescaled to spectral radius rho1/rho2,
Win/W12 uniform in (-0.5, 0.5) scaled by input_scale/inter_scale.

Adaptations for this experiment (documented, not silent)
--------------------------------------------------------
1. Streaming Ridge: S'S, S'y and y'y are accumulated instead of materialising
   the state matrix S. With 40 x 20000 x 500 float64 states S would need
   ~3.1 GB. It also makes a scan over the Ridge penalty essentially free.
2. Every training/validation trajectory is washed out independently from a
   zero reservoir state.
3. Fixed an off-by-one in the reference rolling_forecast(): it re-feeds the
   last warm-up sample a second time before the first forecast, shifting the
   reservoir one step relative to the trained one-step map. Here step 1 is
   the readout of the state reached after the real history has been consumed
   exactly once, i.e. the teacher-forced one-step prediction of x[origin].
4. Pure numpy: no pandas / csv / tqdm / Qt5Agg / plotting inside the model.
"""
from __future__ import annotations

import json
import time

import numpy as np


class DeepESNClosedLoop:
    """Two-layer leaky Deep ESN + Ridge readout with autonomous rollout."""

    def __init__(self, res_size1=500, res_size2=500,
                 rho1=0.9, rho2=0.9,
                 input_scale=1.0, inter_scale=1.0,
                 alpha1=0.1, alpha2=0.1,
                 washout=588, seed=2025):
        self.res1, self.res2 = int(res_size1), int(res_size2)
        self.a1, self.a2 = float(alpha1), float(alpha2)
        self.washout = int(washout)
        self.seed = int(seed)
        self.hparams = dict(res_size1=self.res1, res_size2=self.res2,
                            rho1=float(rho1), rho2=float(rho2),
                            input_scale=float(input_scale),
                            inter_scale=float(inter_scale),
                            alpha1=self.a1, alpha2=self.a2,
                            washout=self.washout, seed=self.seed)
        # Same generator and same draw order as the reference implementation
        # (np.random.seed -> rand / randn), so the reservoir is reproducible.
        rng = np.random.RandomState(self.seed)
        self.Win = (rng.rand(self.res1, 1) - 0.5) * float(input_scale)
        self.W1 = self._reservoir_matrix(rng, self.res1, float(rho1))
        self.W12 = (rng.rand(self.res2, self.res1) - 0.5) * float(inter_scale)
        self.W2 = self._reservoir_matrix(rng, self.res2, float(rho2))
        self.Wout = None
        self.reg_lambda = None

    @staticmethod
    def _reservoir_matrix(rng, size, rho):
        W = rng.randn(size, size)
        radius = float(np.max(np.abs(np.linalg.eigvals(W))))
        if not np.isfinite(radius) or radius <= 0.0:
            raise RuntimeError("degenerate reservoir: zero spectral radius")
        return W * (rho / radius)

    # ------------------------------------------------------------------
    def _advance(self, x1, x2, u):
        """One reservoir update driven by scalar input u."""
        x1 = (1.0 - self.a1) * x1 + self.a1 * np.tanh(
            self.Win[:, 0] * float(u) + self.W1.dot(x1))
        x2 = (1.0 - self.a2) * x2 + self.a2 * np.tanh(
            self.W12.dot(x1) + self.W2.dot(x2))
        return x1, x2

    def _zero_state(self):
        return np.zeros(self.res1), np.zeros(self.res2)

    def _readout(self, x2):
        if self.Wout is None:
            raise RuntimeError("fit() / load() must run before forecasting")
        return float(self.Wout.dot(x2))

    # ------------------------------------------------------------------
    def _moments(self, sequences, log=None, block=2048):
        """Accumulate S'S, S'y, y'y, n over all 1-step samples.

        States are buffered and flushed as one BLAS GEMM per ``block`` rows.
        A per-sample ``XtX += outer(x2, x2)`` would allocate and stream a
        500x500 (2 MB) temporary 800,000 times, which dominates the runtime.
        """
        XtX = np.zeros((self.res2, self.res2), dtype=np.float64)
        Xty = np.zeros(self.res2, dtype=np.float64)
        yy = 0.0
        n = 0
        Sbuf = np.empty((block, self.res2), dtype=np.float64)
        ybuf = np.empty(block, dtype=np.float64)
        b = 0

        def flush():
            # Augmented assignment rebinds the name, so the accumulator arrays
            # must also be declared nonlocal (numpy += itself is in-place).
            nonlocal b, yy, n, XtX, Xty
            if b == 0:
                return
            S = Sbuf[:b]
            y = ybuf[:b]
            XtX += S.T @ S
            Xty += S.T @ y
            yy += float(y @ y)
            n += b
            b = 0

        for j, seq in enumerate(sequences):
            x1, x2 = self._zero_state()
            for t in range(1, len(seq)):
                x1, x2 = self._advance(x1, x2, seq[t - 1])
                if t >= self.washout:
                    Sbuf[b] = x2
                    ybuf[b] = float(seq[t])
                    b += 1
                    if b == block:
                        flush()
            if log is not None:
                log(f"[ESN] moments: trajectory {j + 1}/{len(sequences)} "
                    f"done, cumulative samples~{n + b:,}")
        flush()
        return XtX, Xty, yy, n

    @staticmethod
    def _ridge_rmse(XtX, Xty, yy, n, Wout):
        """RMSE of the Ridge fit in closed form (no state matrix needed)."""
        mse = (yy - 2.0 * Wout.dot(Xty) + Wout.dot(XtX).dot(Wout)) / max(n, 1)
        return float(np.sqrt(max(mse, 0.0)))

    def fit(self, train_trajs, val_trajs=None, std=1.0,
            reg_lambdas=(1e-8, 1e-6, 1e-4, 1e-2, 1e-1), log=print):
        """Streaming Ridge; the penalty is selected on the validation split.

        Only train/val trajectories are touched here. The test split is never
        used for fitting or hyper-parameter selection.
        """
        t0 = time.time()
        log(f"[ESN] train moments: {len(train_trajs)} trajectories ...")
        trX, trY, trYY, trN = self._moments(train_trajs, log=log)
        if val_trajs is not None and len(val_trajs) > 0:
            log(f"[ESN] validation moments: {len(val_trajs)} trajectories ...")
            vaX, vaY, vaYY, vaN = self._moments(val_trajs, log=log)
        else:
            vaX = vaY = None
            vaYY, vaN = None, 0

        eye = np.eye(self.res2)
        scan = []
        for lam in reg_lambdas:
            Wout = np.linalg.solve(trX + float(lam) * eye, trY)
            r_tr = self._ridge_rmse(trX, trY, trYY, trN, Wout)
            r_va = (self._ridge_rmse(vaX, vaY, vaYY, vaN, Wout)
                    if vaX is not None else float("nan"))
            scan.append(dict(reg_lambda=float(lam), Wout=Wout,
                             train_rmse=r_tr, train_nrmse=r_tr / std,
                             val_rmse=r_va, val_nrmse=r_va / std))

        selector = (lambda r: r["val_rmse"]) if vaX is not None else (
            lambda r: r["train_rmse"])
        best = min(scan, key=selector)
        self.Wout = best["Wout"].copy()
        self.reg_lambda = best["reg_lambda"]
        log(f"[ESN] selected reg_lambda={self.reg_lambda:g} | "
            f"train 1-step NRMSE={best['train_nrmse']:.5f} | "
            f"val 1-step NRMSE={best['val_nrmse']:.5f} | "
            f"fit time={time.time() - t0:.1f}s")

        report = [dict(reg_lambda=r["reg_lambda"],
                       train_nrmse=round(r["train_nrmse"], 6),
                       val_nrmse=(round(r["val_nrmse"], 6)
                                  if np.isfinite(r["val_nrmse"]) else None))
                  for r in scan]
        stats = dict(n_train_samples=int(trN), n_val_samples=int(vaN),
                     fit_time_sec=round(time.time() - t0, 2))
        return report, stats

    # ------------------------------------------------------------------
    def closed_forecast(self, history, horizon):
        """Autonomous closed-loop rollout from a real history window.

        ``history[-1]`` is the sample immediately before the forecast origin.
        Step 1 is the teacher-forced one-step prediction of that origin;
        every later step feeds back its own prediction (no ground truth is
        re-injected, no clamping, no noise).
        """
        if self.Wout is None:
            raise RuntimeError("fit()/load() must be called before forecasting")
        horizon = int(horizon)
        x1, x2 = self._zero_state()
        for u in history:
            x1, x2 = self._advance(x1, x2, u)
        preds = np.empty(horizon, dtype=np.float64)
        y = self._readout(x2)
        for k in range(horizon):
            preds[k] = y
            x1, x2 = self._advance(x1, x2, y)
            y = self._readout(x2)
        return preds

    # ------------------------------------------------------------------
    def save(self, path, fit_report=None):
        """Freeze reservoir, readout and the Ridge-selection evidence together."""
        np.savez_compressed(
            path, Win=self.Win, W1=self.W1, W12=self.W12, W2=self.W2,
            Wout=self.Wout,
            meta=np.array(json.dumps(dict(hparams=self.hparams,
                                          reg_lambda=self.reg_lambda,
                                          fit_report=fit_report))))

    @classmethod
    def load(cls, path, log=print):
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        hp = meta["hparams"]
        obj = cls.__new__(cls)          # skip the (expensive) eigvals re-init
        obj.res1, obj.res2 = int(hp["res_size1"]), int(hp["res_size2"])
        obj.a1, obj.a2 = float(hp["alpha1"]), float(hp["alpha2"])
        obj.washout, obj.seed = int(hp["washout"]), int(hp["seed"])
        obj.hparams = hp
        obj.Win, obj.W1 = z["Win"], z["W1"]
        obj.W12, obj.W2 = z["W12"], z["W2"]
        obj.Wout = z["Wout"]
        obj.reg_lambda = float(meta["reg_lambda"])
        obj.fit_report = meta.get("fit_report")
        log(f"[ESN] weights loaded from {path} "
            f"(reg_lambda={obj.reg_lambda:g})")
        return obj
