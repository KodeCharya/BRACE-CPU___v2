"""Lightweight risk & error-bound calibrators for BRACE-v2.

Implements:
- FastDefectCalibrator: 1D log-defect calibrator producing:
  1. Calibrated failure probability P(relL2 > tau | defect) via Newton-Raphson
     logistic regression (Platt scaling) on log(euler_defect).
  2. Log-linear point error estimate e_hat = exp(a * log(defect) + b).
  3. Split Conformal Risk Control (Angelopoulos et al., 2024) multiplicative
     upper bound U_alpha(defect) = e_hat * q_{1-alpha}, guaranteeing finite-sample
     coverage P(true_err <= U_alpha) >= 1 - alpha under exchangeability.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import numpy as np

from solvers.base import relative_l2_error
from uncertainty.calibrator import brier_score, expected_calibration_error, failure_metrics


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_1d_logistic_newton(x: np.ndarray, y: np.ndarray, l2: float = 1e-6, max_iter: int = 50) -> Tuple[float, float]:
    """Exact Newton-Raphson 1D logistic regression: P(y=1|x) = sigmoid(w*x + b)."""
    w, b = 0.0, 0.0
    n = float(len(x))
    for _ in range(max_iter):
        z = w * x + b
        p = _sigmoid(z)
        r = p - y
        wt = np.maximum(p * (1.0 - p), 1e-12)
        g_w = float(np.dot(x, r)) / n + l2 * w
        g_b = float(np.mean(r))
        h_ww = float(np.dot(x * x, wt)) / n + l2
        h_wb = float(np.dot(x, wt)) / n
        h_bb = float(np.mean(wt)) + 1e-12
        det = h_ww * h_bb - h_wb * h_wb
        if abs(det) < 1e-18:
            break
        dw = (h_bb * g_w - h_wb * g_b) / det
        db = (-h_wb * g_w + h_ww * g_b) / det
        w -= dw
        b -= db
        if abs(dw) + abs(db) < 1e-10:
            break
    return float(w), float(b)


class FastDefectCalibrator:
    """Calibration + split-conformal error bound on scalar Euler defect."""

    def __init__(self, tau: float = 0.01, alpha: float = 0.10, seed: int = 0):
        self.tau = float(tau)
        self.alpha = float(alpha)
        self.seed = int(seed)
        # Log-linear regression: log(err) ~ slope * log(defect) + intercept
        self.slope: float = 1.0
        self.intercept: float = 0.0
        # Split conformal multiplicative quantile on err / e_hat
        self.conformal_mult: float = 1.0
        # 1D Platt parameters on standardized log(defect)
        self.log_mean: float = 0.0
        self.log_std: float = 1.0
        self.platt_w: float = 1.0
        self.platt_b: float = 0.0
        # Summary priors from calibration split
        self.median_defect: float = 0.01
        self.defect_quantiles: Dict[float, float] = {}
        self.fitted: bool = False

    def fit_arrays(self, defects: np.ndarray, errors: np.ndarray) -> dict:
        """Fit from precomputed (defects, errors) arrays using a 50/50 split for conformal & Platt."""
        t0 = time.perf_counter()
        defects = np.asarray(defects, dtype=np.float64)
        errors = np.asarray(errors, dtype=np.float64)
        n = len(defects)
        log_d = np.log(np.maximum(defects, 1e-12))
        log_e = np.log(np.maximum(errors, 1e-12))
        y = (errors > self.tau).astype(np.float64)

        perm = np.random.default_rng(self.seed).permutation(n)
        n_fit = max(1, n // 2)
        fit_idx = perm[:n_fit]
        cal_idx = perm[n_fit:] if n - n_fit >= 1 else perm[:n_fit]

        # 1. Log-linear error predictor on fit_idx
        ld_f = log_d[fit_idx]
        le_f = log_e[fit_idx]
        var_d = float(np.var(ld_f))
        if var_d > 1e-12:
            self.slope = float(np.cov(ld_f, le_f, ddof=0)[0, 1] / var_d)
        else:
            self.slope = 1.0
        self.intercept = float(np.mean(le_f) - self.slope * np.mean(ld_f))

        # 2. Split conformal multiplicative bound on cal_idx
        pred_cal = np.exp(self.slope * log_d[cal_idx] + self.intercept)
        ratios = errors[cal_idx] / np.maximum(pred_cal, 1e-12)
        nc = len(ratios)
        q_level = min(1.0, np.ceil((nc + 1) * (1.0 - self.alpha)) / nc)
        self.conformal_mult = float(np.quantile(ratios, q_level, method="higher" if q_level < 1.0 else "linear"))

        # 3. 1D Platt scaling on cal_idx (with log_mean/log_std from fit_idx)
        self.log_mean = float(np.mean(ld_f))
        self.log_std = float(np.std(ld_f) + 1e-8)
        z_cal = (log_d[cal_idx] - self.log_mean) / self.log_std
        self.platt_w, self.platt_b = _fit_1d_logistic_newton(z_cal, y[cal_idx], l2=1e-6)

        self.median_defect = float(np.median(defects))
        for b in [0.05, 0.10, 0.20, 0.40, 0.60]:
            self.defect_quantiles[b] = float(np.quantile(defects, 1.0 - b))

        self.fitted = True
        fit_ms = (time.perf_counter() - t0) * 1000.0

        probs_cal = self.predict_failure_prob_batch(defects[cal_idx])
        upper_cal = self.predict_conformal_upper_batch(defects[cal_idx])
        diag = {
            "n_total": int(n),
            "n_fit": int(len(fit_idx)),
            "n_cal": int(len(cal_idx)),
            "fit_ms": float(fit_ms),
            "failure_rate": float(np.mean(y)),
            "brier": brier_score(probs_cal, y[cal_idx]),
            "ece": expected_calibration_error(probs_cal, y[cal_idx]),
            "conformal_coverage": float(np.mean(errors[cal_idx] <= upper_cal)),
            "conformal_mult": self.conformal_mult,
            "slope": self.slope,
            "intercept": self.intercept,
        }
        diag.update({f"cal_{k}": v for k, v in failure_metrics(probs_cal, y[cal_idx]).items()})
        return diag

    def fit_from_paths(self, fast_surr, kernel, cal_paths: List[str], stride: int = 4,
                       max_steps: int | None = None, pde: str = "burgers") -> dict:
        """Collect (defect, true_error) pairs from calibration trajectories and fit."""
        defects, errors = [], []
        for path in cal_paths:
            d = np.load(path)
            states = d["states"].astype(np.float64)
            times = d["times"].astype(np.float64)
            d.close()
            meta = json.load(open(path[:-4] + ".json"))
            dt = float(times[1] - times[0]) if times.size > 1 else 0.001
            limit = states.shape[0] - 1 if max_steps is None else min(max_steps, states.shape[0] - 1)
            if pde == "burgers":
                nu = float(meta.get("nu", 0.01))
                params = np.array([nu], dtype=np.float64)
                for i in range(0, limit, stride):
                    u_t = states[i]
                    u_pred = fast_surr.predict(u_t, params, float(times[i]))
                    defects.append(kernel.euler_defect_norm(u_t, u_pred, nu, dt))
                    errors.append(relative_l2_error(u_pred, states[i + 1]))
            else:
                a = float(meta.get("a", 1.0))
                D = float(meta.get("D", 0.01))
                params = np.array([a, D], dtype=np.float64)
                for i in range(0, limit, stride):
                    u_t = states[i]
                    u_pred = fast_surr.predict(u_t, params, float(times[i]))
                    defects.append(kernel.euler_defect_norm(u_t, u_pred, a, D, dt))
                    errors.append(relative_l2_error(u_pred, states[i + 1]))
        return self.fit_arrays(np.asarray(defects), np.asarray(errors))

    def predict_error(self, defect: float) -> float:
        ld = np.log(max(defect, 1e-12))
        return float(np.exp(self.slope * ld + self.intercept))

    def predict_conformal_upper(self, defect: float) -> float:
        return self.predict_error(defect) * self.conformal_mult

    def predict_failure_prob(self, defect: float) -> float:
        z = (np.log(max(defect, 1e-12)) - self.log_mean) / self.log_std
        val = self.platt_w * z + self.platt_b
        val = max(-60.0, min(60.0, val))
        return float(1.0 / (1.0 + np.exp(-val)))

    def predict_error_batch(self, defects: np.ndarray) -> np.ndarray:
        ld = np.log(np.maximum(defects, 1e-12))
        return np.exp(self.slope * ld + self.intercept)

    def predict_conformal_upper_batch(self, defects: np.ndarray) -> np.ndarray:
        return self.predict_error_batch(defects) * self.conformal_mult

    def predict_failure_prob_batch(self, defects: np.ndarray) -> np.ndarray:
        z = (np.log(np.maximum(defects, 1e-12)) - self.log_mean) / self.log_std
        return _sigmoid(self.platt_w * z + self.platt_b)
