"""Automated correctness, equivalence, causality, and budget tests for BRACE-v2.

Run from project root:
    PYTHONPATH=src .venv/bin/python -m pytest tests/ -v
"""

from __future__ import annotations

import os
import numpy as np
import pytest

from models.surrogate import NeuralSurrogate, SurrogateConfig
from solvers.burgers import BurgersSolver
from solvers.advection_diffusion import AdvectionDiffusionSolver
from uncertainty.features import normalized_residual
from brace_v2.fast_engine import (
    FastNumpySurrogate,
    FastBurgersKernel,
    FastAdvectionDiffusionKernel,
)
from brace_v2.calibrators import FastDefectCalibrator
from brace_v2.controllers import run_fast_rollout, build_horizon_weights


def _make_dummy_surrogate(nx=32, n_params=1, activation="relu", seed=0):
    cfg = SurrogateConfig(
        nx=nx, n_params=n_params, n_time=1,
        hidden_layers=3, hidden_units=32, activation=activation, seed=seed,
    )
    s = NeuralSurrogate(cfg)
    rng = np.random.default_rng(seed)
    s.u_mean = rng.normal(0.0, 0.2, size=nx)
    s.u_std = rng.uniform(0.5, 1.5, size=nx)
    s.p_mean = rng.normal(0.02, 0.005, size=n_params)
    s.p_std = rng.uniform(0.005, 0.02, size=n_params)
    s.t_mean = 0.1
    s.t_std = 0.05
    s.inc_mean = rng.normal(0.0, 0.001, size=nx)
    s.inc_std = rng.uniform(0.005, 0.02, size=nx)
    return s


@pytest.mark.parametrize("activation", ["relu", "tanh", "gelu", "silu"])
@pytest.mark.parametrize("n_params", [1, 2])
def test_fast_numpy_surrogate_matches_pytorch(activation, n_params):
    s = _make_dummy_surrogate(nx=32, n_params=n_params, activation=activation, seed=7)
    fast = FastNumpySurrogate(s)
    rng = np.random.default_rng(42)
    for _ in range(10):
        u = rng.normal(0.0, 1.0, size=32)
        p = rng.uniform(0.005, 0.03, size=n_params)
        t = float(rng.uniform(0.0, 0.5))
        y_torch = s.predict(u, p, np.array([t]))
        y_fast = fast.predict(u, p, t)
        assert np.max(np.abs(y_torch - y_fast)) < 1e-5


def test_fast_numpy_surrogate_matches_saved_checkpoint():
    ckpt = "checkpoints/surrogate_seed0.pt"
    if not os.path.exists(ckpt):
        pytest.skip("checkpoint not present")
    s = NeuralSurrogate()
    s.load(ckpt, device="cpu")
    fast = FastNumpySurrogate(s)
    rng = np.random.default_rng(0)
    for _ in range(10):
        u = rng.normal(0.0, 1.0, size=64)
        p = np.array([0.02])
        t = float(rng.uniform(0.0, 0.2))
        y_torch = s.predict(u, p, np.array([t]))
        y_fast = fast.predict(u, p, t)
        assert np.max(np.abs(y_torch - y_fast)) < 1e-6


def test_fast_burgers_kernel_matches_reference_solver():
    nx = 64
    L = 1.0
    nu = 0.015
    dt = 0.001
    solver = BurgersSolver(nx=nx, L=L, nu=nu)
    kernel = FastBurgersKernel(nx=nx, L=L)
    u = np.sin(2.0 * np.pi * solver.x) + 0.3 * np.cos(4.0 * np.pi * solver.x)
    u_ref = solver.advance(u, 0.0, dt, 1)
    u_fast = kernel.rk4_step(u, nu, dt)
    assert np.max(np.abs(u_ref - u_fast)) < 1e-14

    u_pred = u + 0.01 * np.sin(6.0 * np.pi * solver.x)
    r_ref = normalized_residual(u, u_pred, nu, dt, L)
    r_fast = kernel.normalized_residual(u, u_pred, nu, dt)
    assert abs(r_ref - r_fast) < 1e-12


def test_fast_advdiff_kernel_matches_reference_solver():
    nx = 64
    L = 1.0
    a, D, dt = 1.0, 0.005, 0.001
    solver = AdvectionDiffusionSolver(nx=nx, L=L, a=a, D=D)
    kernel = FastAdvectionDiffusionKernel(nx=nx, L=L)
    u = np.sin(2.0 * np.pi * solver.x) + 0.2 * np.cos(6.0 * np.pi * solver.x)
    u_ref = solver.advance(u, 0.0, dt, 1)
    u_fast = kernel.rk4_step(u, a, D, dt)
    assert np.max(np.abs(u_ref - u_fast)) < 1e-14


def test_calibrator_monotonicity_and_conformal_coverage():
    rng = np.random.default_rng(123)
    defects = rng.lognormal(mean=-4.5, sigma=0.6, size=1000)
    noise = rng.lognormal(mean=0.0, sigma=0.2, size=1000)
    errors = defects * noise
    cal = FastDefectCalibrator(tau=0.01, alpha=0.10, seed=0)
    cal.fit_arrays(defects[:500], errors[:500])

    # Monotonicity in defect
    grid = np.linspace(1e-4, 1e-1, 50)
    probs = cal.predict_failure_prob_batch(grid)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.all(np.diff(probs) >= -1e-12)

    # Empirical coverage on held-out 500 samples should be near 1 - alpha = 0.90
    upper = cal.predict_conformal_upper_batch(defects[500:])
    cov = float(np.mean(errors[500:] <= upper))
    assert cov >= 0.84, f"conformal coverage too low: {cov}"


def test_budgeted_policies_enforce_exact_budget_and_causality():
    s = _make_dummy_surrogate(nx=32, n_params=1, activation="relu", seed=1)
    fast = FastNumpySurrogate(s)
    kernel = FastBurgersKernel(nx=32, L=1.0)
    cal = FastDefectCalibrator(tau=0.01, alpha=0.10, seed=0)
    rng = np.random.default_rng(9)
    cal.fit_arrays(rng.uniform(0.002, 0.03, 200), rng.uniform(0.002, 0.03, 200))

    n_steps = 40
    x = np.linspace(0.0, 1.0, 32, endpoint=False)
    u0 = np.sin(2.0 * np.pi * x)
    nu = 0.02
    params = np.array([nu])
    dt = 0.001
    solver = BurgersSolver(nx=32, L=1.0, nu=nu)
    _, ref_states = solver.solve_trajectory(u0, 0.0, n_steps * dt, dt)
    ref_perturbed = ref_states.copy()
    ref_perturbed[1:] += 10.0  # corrupt future ground truth

    budgeted_policies = [
        "early",
        "uniform",
        "g_twopass_fast",
        "g_online_topk",
        "anchor_ema",
        "aci_budgeted",
        "conformal_rc",
        "voc_brace",
        "voc_brace_2pass",
        "voc_brace_conformal",
    ]
    for pol in budgeted_policies:
        for bud in [0.05, 0.20, 0.60]:
            k_exp = int(round(bud * n_steps))
            r1 = run_fast_rollout(pol, fast, kernel, cal, u0, params, 0.0, dt,
                                  n_steps, bud, ref_states, pde="burgers")
            r2 = run_fast_rollout(pol, fast, kernel, cal, u0, params, 0.0, dt,
                                  n_steps, bud, ref_perturbed, pde="burgers")
            assert r1.intervention_count == k_exp, (pol, bud, r1.intervention_count, k_exp)
            assert abs(r1.budget_error) < 1e-12
            # Decisions must NOT depend on future reference states
            assert np.array_equal(r1.intervened, r2.intervened), f"{pol} leaked future reference!"
            # Cost invariants
            c = r1.cost
            assert abs(c.total_ms - (c.prep_ms + c.neural_ms + c.risk_ms + c.solver_ms + c.ctrl_ms)) < 1e-9
            assert c.n_solver_calls == r1.intervention_count


def test_horizon_weights_properties():
    w1 = build_horizon_weights(10, lam=1.0)
    assert np.allclose(w1, np.arange(11, dtype=float))
    w95 = build_horizon_weights(10, lam=0.95)
    assert w95[0] == 0.0 and w95[1] == 1.0
    assert np.all(np.diff(w95) > 0)
