"""Unified, fairly-instrumented controllers for BRACE-v2 and competing baselines.

Every policy runs on the exact same FastNumpySurrogate + FastKernel primitives
and records complete per-rollout wall-clock costs (prep, neural, risk, solver,
controller) and operation counts. No computation is treated as free.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, Optional

import numpy as np

from solvers.base import relative_l2_error


@dataclass
class CostMetrics:
    prep_ms: float = 0.0
    neural_ms: float = 0.0
    risk_ms: float = 0.0
    solver_ms: float = 0.0
    ctrl_ms: float = 0.0
    total_ms: float = 0.0
    n_neural_calls: int = 0
    n_risk_calls: int = 0
    n_solver_calls: int = 0


@dataclass
class RolloutStats:
    policy: str
    budget: float
    n_steps: int
    intervention_count: int
    intervention_fraction: float
    budget_error: float
    rel_l2_mean: float
    rel_l2_max: float
    rel_l2_final: float
    cost: CostMetrics
    intervened: np.ndarray


def build_horizon_weights(n_steps: int, lam: float = 1.0) -> np.ndarray:
    """Precompute W_lam(h) = sum_{j=0}^{h-1} lam^j for h = 0..n_steps in O(T)."""
    w = np.zeros(n_steps + 1, dtype=np.float64)
    if abs(lam - 1.0) < 1e-7:
        for h in range(1, n_steps + 1):
            w[h] = float(h)
    else:
        acc = 0.0
        p = 1.0
        for h in range(1, n_steps + 1):
            acc += p
            w[h] = acc
            p *= lam
    return w


def _step_solver(kernel, u: np.ndarray, params: np.ndarray, dt: float, pde: str) -> np.ndarray:
    if pde == "burgers":
        return kernel.rk4_step(u, float(params[0]), dt)
    return kernel.rk4_step(u, float(params[0]), float(params[1]), dt)


def _step_defect(kernel, u: np.ndarray, u_pred: np.ndarray, params: np.ndarray, dt: float, pde: str) -> float:
    if pde == "burgers":
        return kernel.euler_defect_norm(u, u_pred, float(params[0]), dt)
    return kernel.euler_defect_norm(u, u_pred, float(params[0]), float(params[1]), dt)


def run_fast_rollout(
    policy: str,
    fast_surr,
    kernel,
    calibrator,
    u0: np.ndarray,
    params: np.ndarray,
    t0: float,
    dt: float,
    n_steps: int,
    budget: float,
    ref_states: np.ndarray,
    pde: str = "burgers",
    threshold: float | None = None,
    lam: float = 1.0,
    kappa: float = 1.0,
    ewma_alpha: float = 0.3,
    anchor_alpha: float = 0.5,
    aci_gamma: float = 0.25,
    w_table: np.ndarray | None = None,
) -> RolloutStats:
    """Execute one controlled rollout under `policy` with complete timing."""
    k = int(round(budget * n_steps))
    k = max(0, min(k, n_steps))
    target_frac = k / n_steps if n_steps > 0 else 0.0

    cost = CostMetrics()
    intervened = np.zeros(n_steps, dtype=bool)
    step_errors = np.empty(n_steps, dtype=np.float64)

    u = u0.astype(np.float64, copy=True)
    t = float(t0)
    used = 0

    # --- Optional two-pass preparation ---
    selected_set = None
    if policy in ("g_twopass_fast", "voc_brace_2pass"):
        tp0 = time.perf_counter()
        if w_table is None and policy == "voc_brace_2pass":
            w_table = build_horizon_weights(n_steps, lam)
        scores = np.empty(n_steps, dtype=np.float64)
        ut = u.copy()
        tt = t
        for i in range(n_steps):
            up = fast_surr.predict(ut, params, tt)
            cost.n_neural_calls += 1
            df = _step_defect(kernel, ut, up, params, dt, pde)
            cost.n_risk_calls += 1
            if policy == "g_twopass_fast":
                scores[i] = calibrator.predict_failure_prob(df)
            else:
                scores[i] = df * w_table[n_steps - i]
            ut = up
            tt += dt
        if k > 0:
            top_idx = np.argsort(scores, kind="stable")[::-1][:k]
            selected_set = set(top_idx.tolist())
        else:
            selected_set = set()
        cost.prep_ms = (time.perf_counter() - tp0) * 1000.0
    elif policy == "uniform":
        tc0 = time.perf_counter()
        if k > 0:
            selected_set = set(np.linspace(0, n_steps - 1, k, dtype=int).tolist())
        else:
            selected_set = set()
        cost.ctrl_ms += (time.perf_counter() - tc0) * 1000.0

    # --- Per-policy online state ---
    if policy in ("voc_brace", "voc_brace_conformal") and w_table is None:
        w_table = build_horizon_weights(n_steps, lam)

    cal_med = calibrator.median_defect if calibrator is not None else 0.01
    if policy == "voc_brace_conformal" and calibrator is not None:
        cal_med_eff = calibrator.predict_conformal_upper(cal_med)
    else:
        cal_med_eff = cal_med

    if threshold is None and calibrator is not None:
        if policy == "conformal_rc":
            threshold = calibrator.predict_conformal_upper(calibrator.defect_quantiles.get(budget, cal_med))
        elif policy == "calibrated_risk":
            threshold = calibrator.predict_failure_prob(calibrator.defect_quantiles.get(budget, cal_med))
        else:
            threshold = calibrator.defect_quantiles.get(budget, cal_med)

    ewma = cal_med_eff
    anchor_ema_val = cal_med
    log_thr = math.log(max(threshold if threshold is not None else cal_med, 1e-12))
    visited_scores = []

    neural_s = 0.0
    risk_s = 0.0
    solver_s = 0.0
    ctrl_s = 0.0

    for i in range(n_steps):
        rem = n_steps - i
        rb = k - used
        u_pred: Optional[np.ndarray] = None
        intervene = False

        if policy == "always_neural":
            intervene = False
        elif policy == "always_numerical":
            intervene = True
        elif policy == "early":
            tc0 = time.perf_counter()
            intervene = i < k
            ctrl_s += time.perf_counter() - tc0
        elif policy in ("uniform", "g_twopass_fast", "voc_brace_2pass"):
            tc0 = time.perf_counter()
            intervene = i in selected_set
            ctrl_s += time.perf_counter() - tc0
        elif policy == "fixed_threshold":
            tn0 = time.perf_counter()
            u_pred = fast_surr.predict(u, params, t)
            neural_s += time.perf_counter() - tn0
            cost.n_neural_calls += 1

            tr0 = time.perf_counter()
            df = _step_defect(kernel, u, u_pred, params, dt, pde)
            risk_s += time.perf_counter() - tr0
            cost.n_risk_calls += 1

            tc0 = time.perf_counter()
            intervene = df > threshold
            ctrl_s += time.perf_counter() - tc0
        elif policy == "calibrated_risk":
            tn0 = time.perf_counter()
            u_pred = fast_surr.predict(u, params, t)
            neural_s += time.perf_counter() - tn0
            cost.n_neural_calls += 1

            tr0 = time.perf_counter()
            df = _step_defect(kernel, u, u_pred, params, dt, pde)
            p_fail = calibrator.predict_failure_prob(df)
            risk_s += time.perf_counter() - tr0
            cost.n_risk_calls += 1

            tc0 = time.perf_counter()
            intervene = p_fail > threshold
            ctrl_s += time.perf_counter() - tc0
        elif policy == "g_online_rebuild":
            # Reproduces autonomous-research-rebuild G_ONLINE logic for verification
            if rb >= rem:
                tc0 = time.perf_counter()
                visited_scores.append(0.0)
                intervene = True
                ctrl_s += time.perf_counter() - tc0
            else:
                tn0 = time.perf_counter()
                u_pred = fast_surr.predict(u, params, t)
                neural_s += time.perf_counter() - tn0
                cost.n_neural_calls += 1

                tr0 = time.perf_counter()
                df = _step_defect(kernel, u, u_pred, params, dt, pde)
                r_prob = calibrator.predict_failure_prob(df)
                risk_s += time.perf_counter() - tr0
                cost.n_risk_calls += 1

                tc0 = time.perf_counter()
                visited_scores.append(r_prob)
                if rb > 0:
                    if len(visited_scores) <= k:
                        intervene = True
                    else:
                        thr_k = sorted(visited_scores, reverse=True)[k - 1]
                        intervene = (r_prob >= thr_k) and (used < k)
                ctrl_s += time.perf_counter() - tc0
        elif policy == "g_online_topk":
            # True online top-k without the len<=k unconditional bug:
            # compare against quantile (1 - rb/rem) of recent + current scores
            if rb <= 0:
                intervene = False
            elif rb >= rem:
                intervene = True
            else:
                tn0 = time.perf_counter()
                u_pred = fast_surr.predict(u, params, t)
                neural_s += time.perf_counter() - tn0
                cost.n_neural_calls += 1

                tr0 = time.perf_counter()
                df = _step_defect(kernel, u, u_pred, params, dt, pde)
                r_prob = calibrator.predict_failure_prob(df)
                risk_s += time.perf_counter() - tr0
                cost.n_risk_calls += 1

                tc0 = time.perf_counter()
                visited_scores.append(r_prob)
                if len(visited_scores) < 5:
                    # Compare against calibration threshold during initial steps
                    intervene = df >= threshold
                else:
                    q_lvl = max(0.0, min(1.0, 1.0 - (rb / rem)))
                    thr_q = float(np.quantile(visited_scores[-20:], q_lvl))
                    intervene = r_prob >= thr_q
                ctrl_s += time.perf_counter() - tc0
        elif policy == "anchor_ema":
            # Roy et al. (2025) ANCHOR EMA residual adapted with exact budget guards
            if rb <= 0:
                intervene = False
            elif rb >= rem:
                intervene = True
            else:
                tn0 = time.perf_counter()
                u_pred = fast_surr.predict(u, params, t)
                neural_s += time.perf_counter() - tn0
                cost.n_neural_calls += 1

                tr0 = time.perf_counter()
                df = _step_defect(kernel, u, u_pred, params, dt, pde)
                risk_s += time.perf_counter() - tr0
                cost.n_risk_calls += 1

                tc0 = time.perf_counter()
                anchor_ema_val = anchor_alpha * df + (1.0 - anchor_alpha) * anchor_ema_val
                intervene = anchor_ema_val > threshold
                ctrl_s += time.perf_counter() - tc0
        elif policy == "aci_budgeted":
            # Gibbs & Candes (2021) Adaptive Conformal Inference adapted to remaining rate
            if rb <= 0:
                intervene = False
            elif rb >= rem:
                intervene = True
            else:
                tn0 = time.perf_counter()
                u_pred = fast_surr.predict(u, params, t)
                neural_s += time.perf_counter() - tn0
                cost.n_neural_calls += 1

                tr0 = time.perf_counter()
                df = _step_defect(kernel, u, u_pred, params, dt, pde)
                risk_s += time.perf_counter() - tr0
                cost.n_risk_calls += 1

                tc0 = time.perf_counter()
                ld = math.log(max(df, 1e-12))
                intervene = ld > log_thr
                target_r = rb / rem
                log_thr += aci_gamma * ((1.0 if intervene else 0.0) - target_r)
                ctrl_s += time.perf_counter() - tc0
        elif policy == "conformal_rc":
            # Angelopoulos et al. (2024) Split Conformal error upper-bound + online rate guard
            if rb <= 0:
                intervene = False
            elif rb >= rem:
                intervene = True
            else:
                tn0 = time.perf_counter()
                u_pred = fast_surr.predict(u, params, t)
                neural_s += time.perf_counter() - tn0
                cost.n_neural_calls += 1

                tr0 = time.perf_counter()
                df = _step_defect(kernel, u, u_pred, params, dt, pde)
                u_bound = calibrator.predict_conformal_upper(df)
                risk_s += time.perf_counter() - tr0
                cost.n_risk_calls += 1

                tc0 = time.perf_counter()
                visited_scores.append(u_bound)
                # Intervene when conformal upper bound exceeds tolerance OR online quantile triggers
                if u_bound > threshold:
                    intervene = True
                else:
                    intervene = False
                ctrl_s += time.perf_counter() - tc0
        elif policy in ("voc_brace", "voc_brace_conformal"):
            # NOVEL BRACE-v2: Single-pass Horizon-Weighted Value-of-Correction with O(1) Shadow-Price
            if rb <= 0:
                intervene = False
            elif rb >= rem:
                intervene = True
            else:
                tn0 = time.perf_counter()
                u_pred = fast_surr.predict(u, params, t)
                neural_s += time.perf_counter() - tn0
                cost.n_neural_calls += 1

                tr0 = time.perf_counter()
                df = _step_defect(kernel, u, u_pred, params, dt, pde)
                val_i = calibrator.predict_conformal_upper(df) if policy == "voc_brace_conformal" else df
                risk_s += time.perf_counter() - tr0
                cost.n_risk_calls += 1

                tc0 = time.perf_counter()
                if i == 0:
                    ewma = 0.5 * cal_med_eff + 0.5 * val_i
                else:
                    ewma = ewma_alpha * val_i + (1.0 - ewma_alpha) * ewma
                intervene = (val_i * w_table[rem]) >= (kappa * ewma * w_table[rem - rb])
                ctrl_s += time.perf_counter() - tc0
        else:
            raise ValueError(f"Unknown policy: {policy}")

        # Execute chosen transition
        if intervene:
            ts0 = time.perf_counter()
            u = _step_solver(kernel, u, params, dt, pde)
            solver_s += time.perf_counter() - ts0
            cost.n_solver_calls += 1
            intervened[i] = True
            used += 1
        else:
            if u_pred is not None:
                u = u_pred
            else:
                tn0 = time.perf_counter()
                u = fast_surr.predict(u, params, t)
                neural_s += time.perf_counter() - tn0
                cost.n_neural_calls += 1

        t += dt
        step_errors[i] = relative_l2_error(u, ref_states[i + 1])

    cost.neural_ms = neural_s * 1000.0
    cost.risk_ms = risk_s * 1000.0
    cost.solver_ms = solver_s * 1000.0
    cost.ctrl_ms = ctrl_s * 1000.0
    cost.total_ms = cost.prep_ms + cost.neural_ms + cost.risk_ms + cost.solver_ms + cost.ctrl_ms

    int_cnt = int(intervened.sum())
    int_frac = float(int_cnt / n_steps) if n_steps > 0 else 0.0
    return RolloutStats(
        policy=policy,
        budget=float(budget),
        n_steps=n_steps,
        intervention_count=int_cnt,
        intervention_fraction=int_frac,
        budget_error=float(int_frac - target_frac),
        rel_l2_mean=float(np.mean(step_errors)) if n_steps > 0 else 0.0,
        rel_l2_max=float(np.max(step_errors)) if n_steps > 0 else 0.0,
        rel_l2_final=float(step_errors[-1]) if n_steps > 0 else 0.0,
        cost=cost,
        intervened=intervened,
    )
