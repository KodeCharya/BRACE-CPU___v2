"""Comprehensive reproducible benchmark suite for BRACE-v2.

Runs:
1. Main Burgers-1D comparison (5 seeds x 25 test trajectories x 5 budgets x 15 policies)
   on the unified FastEngine, plus calibration quality comparison vs original RiskEstimator.
2. OOD Burgers-1D generalization (5 seeds x 25 ood_test trajectories x 5 budgets).
3. Component ablation (step-by-step decomposition from original G_twopass to VoC-BRACE).
4. Hyperparameter sensitivity (lambda, kappa, ewma_alpha).
5. Resolution & repeated-run timing/memory/CPU scaling (nx = 64, 128, 256, 512; T = 60, 120).

All outputs written to results/brace_v2/ (never overwrites original raw results).
"""

from __future__ import annotations

import json
import os
import resource
import time
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np
import torch

torch.set_num_threads(1)

from models.surrogate import NeuralSurrogate, SurrogateConfig
from models.trainer import collect_npz_paths
from solvers.burgers import BurgersSolver
from solvers.base import relative_l2_error
from uncertainty.risk_estimator import RiskEstimator
from uncertainty.features import extract_features
from uncertainty.calibrator import brier_score, expected_calibration_error, _auroc
from controller.policies import Policy, ControlContext, Controller
from controller.rollout import simulate_rollout

from brace_v2.fast_engine import FastNumpySurrogate, FastBurgersKernel
from brace_v2.calibrators import FastDefectCalibrator
from brace_v2.controllers import run_fast_rollout, build_horizon_weights


BUDGETS = [0.05, 0.10, 0.20, 0.40, 0.60]
SEEDS = [0, 1, 2, 3, 4]
N_TEST = 25
N_STEPS = 60
TAU = 0.01
L_DOMAIN = 1.0

POLICIES_EVAL = [
    "always_neural",
    "always_numerical",
    "early",
    "uniform",
    "fixed_threshold",
    "calibrated_risk",
    "g_twopass_fast",
    "g_online_rebuild",
    "g_online_topk",
    "anchor_ema",
    "aci_budgeted",
    "conformal_rc",
    "voc_brace",
    "voc_brace_2pass",
    "voc_brace_conformal",
]


def _load_trajs(paths: List[str], n_steps: int) -> list:
    out = []
    for pth in paths:
        d = np.load(pth)
        states = d["states"].astype(np.float64)
        times = d["times"].astype(np.float64)
        d.close()
        meta = json.load(open(pth[:-4] + ".json"))
        nu = float(meta.get("nu", 0.01))
        dt = float(times[1] - times[0]) if times.size > 1 else 0.001
        n_avail = min(n_steps, states.shape[0] - 1)
        out.append({
            "traj_id": meta["trajectory_id"],
            "nu": nu,
            "params": np.array([nu], dtype=np.float64),
            "dt": dt,
            "t0": float(times[0]),
            "u0": states[0],
            "ref_states": states[:n_avail + 1],
            "ref_times": times[:n_avail + 1],
            "n_steps": n_avail,
        })
    return out


def _record_from_stats(split: str, seed: int, traj_id: str, nu: float, st) -> dict:
    return {
        "split": split,
        "seed": seed,
        "traj_id": traj_id,
        "nu": nu,
        "policy": st.policy,
        "budget": st.budget,
        "n_steps": st.n_steps,
        "intervention_count": st.intervention_count,
        "intervention_fraction": st.intervention_fraction,
        "budget_error": st.budget_error,
        "rel_l2_mean": st.rel_l2_mean,
        "rel_l2_max": st.rel_l2_max,
        "rel_l2_final": st.rel_l2_final,
        "prep_ms": st.cost.prep_ms,
        "neural_ms": st.cost.neural_ms,
        "risk_ms": st.cost.risk_ms,
        "solver_ms": st.cost.solver_ms,
        "ctrl_ms": st.cost.ctrl_ms,
        "total_ms": st.cost.total_ms,
        "n_neural_calls": st.cost.n_neural_calls,
        "n_risk_calls": st.cost.n_risk_calls,
        "n_solver_calls": st.cost.n_solver_calls,
        "throughput_steps_per_s": (st.n_steps / (st.cost.total_ms / 1000.0)) if st.cost.total_ms > 0 else 0.0,
    }


def evaluate_calibration(seed: int, surr: NeuralSurrogate, fast_surr: FastNumpySurrogate,
                         kernel: FastBurgersKernel, re_orig: RiskEstimator,
                         cal_fast: FastDefectCalibrator, cal_fast_h60: FastDefectCalibrator,
                         paths: List[str], split_name: str, max_steps: int = 60, stride: int = 1) -> dict:
    """Compare original 6-feature RiskEstimator vs FastDefectCalibrator on held-out split."""
    p_orig_uncal, p_orig_cal, p_1d_full, p_1d_h60, u_conf, errs, ys = [], [], [], [], [], [], []
    t_orig_s = 0.0
    t_fast_s = 0.0
    for pth in paths:
        d = np.load(pth)
        states = d["states"].astype(np.float64)
        times = d["times"].astype(np.float64)
        d.close()
        meta = json.load(open(pth[:-4] + ".json"))
        nu = float(meta["nu"])
        params = np.array([nu], dtype=np.float64)
        dt = float(times[1] - times[0])
        limit = min(max_steps, states.shape[0] - 1)
        for i in range(0, limit, stride):
            u_t = states[i]
            t = float(times[i])

            # Original timing (full score flow: predict + 6 features + logit + Platt)
            to0 = time.perf_counter()
            u_p_orig = surr.predict(u_t, params, np.array([t]))
            feats = extract_features(surr, u_t, u_p_orig, params, t, dt, L_DOMAIN)
            logit = re_orig.risk_model.predict_logit(feats[None, :])[0]
            pu = 1.0 / (1.0 + np.exp(-logit))
            pc = float(re_orig.platt.calibrate(np.array([logit]))[0])
            t_orig_s += time.perf_counter() - to0

            # Fast timing (predict + 1D defect + Platt + Conformal bound)
            tf0 = time.perf_counter()
            u_p_fast = fast_surr.predict(u_t, params, t)
            df = kernel.euler_defect_norm(u_t, u_p_fast, nu, dt)
            p1f = cal_fast.predict_failure_prob(df)
            p1h = cal_fast_h60.predict_failure_prob(df)
            uc = cal_fast_h60.predict_conformal_upper(df)
            t_fast_s += time.perf_counter() - tf0

            err = relative_l2_error(u_p_fast, states[i + 1])
            p_orig_uncal.append(pu)
            p_orig_cal.append(pc)
            p_1d_full.append(p1f)
            p_1d_h60.append(p1h)
            u_conf.append(uc)
            errs.append(err)
            ys.append(1.0 if err > TAU else 0.0)

    p_orig_uncal = np.array(p_orig_uncal)
    p_orig_cal = np.array(p_orig_cal)
    p_1d_full = np.array(p_1d_full)
    p_1d_h60 = np.array(p_1d_h60)
    u_conf = np.array(u_conf)
    errs = np.array(errs)
    ys = np.array(ys)

    n = len(ys)
    return {
        "seed": seed,
        "split": split_name,
        "n_samples": int(n),
        "fail_rate": float(np.mean(ys)),
        "orig_step_ms": (t_orig_s / n) * 1000.0,
        "fast_step_ms": (t_fast_s / n) * 1000.0,
        "orig_uncal_auroc": _auroc(p_orig_uncal, ys),
        "orig_uncal_ece": expected_calibration_error(p_orig_uncal, ys),
        "orig_uncal_brier": brier_score(p_orig_uncal, ys),
        "orig_cal_auroc": _auroc(p_orig_cal, ys),
        "orig_cal_ece": expected_calibration_error(p_orig_cal, ys),
        "orig_cal_brier": brier_score(p_orig_cal, ys),
        "fast_1d_full_auroc": _auroc(p_1d_full, ys),
        "fast_1d_full_ece": expected_calibration_error(p_1d_full, ys),
        "fast_1d_full_brier": brier_score(p_1d_full, ys),
        "fast_1d_h60_auroc": _auroc(p_1d_h60, ys),
        "fast_1d_h60_ece": expected_calibration_error(p_1d_h60, ys),
        "fast_1d_h60_brier": brier_score(p_1d_h60, ys),
        "fast_conformal_coverage": float(np.mean(errs <= u_conf)),
    }


def run_component_ablation(surr: NeuralSurrogate, fast_surr: FastNumpySurrogate,
                           kernel: FastBurgersKernel, re_orig: RiskEstimator,
                           cal_fast: FastDefectCalibrator, trajs: list, budget: float = 0.20) -> List[dict]:
    """Decompose speedup and accuracy across architectural/algorithmic stages (seed 0)."""
    stages = []
    # Stage 0: Original G_twopass (PyTorch + np.roll + 6-feat RiskEstimator + 2-pass)
    rec0 = []
    for tr in trajs:
        solver = BurgersSolver(nx=64, L=L_DOMAIN, nu=tr["nu"])
        ctx = ControlContext(surrogate=surr, solver=solver, risk_estimator=re_orig,
                             L=L_DOMAIN, dt=tr["dt"], budget=budget, threshold=0.0,
                             target_intervention_rate=budget)
        ctl = Controller(Policy.BUDGET_RISK_RANKED, ctx)
        r = simulate_rollout(ctl, tr["u0"], tr["params"], tr["t0"], tr["dt"],
                             tr["n_steps"], tr["ref_states"], tr["ref_times"])
        rec0.append({
            "rel_l2_mean": r.rel_l2_mean,
            "prep_ms": r.prepare_wall_s * 1000.0,
            "exec_ms": r.total_wall_s * 1000.0,
            "total_ms": (r.prepare_wall_s + r.total_wall_s) * 1000.0,
            "frac": r.intervention_fraction,
        })
    stages.append({
        "stage": "0_orig_g_twopass",
        "rel_l2_mean": float(np.mean([x["rel_l2_mean"] for x in rec0])),
        "prep_ms": float(np.mean([x["prep_ms"] for x in rec0])),
        "total_ms": float(np.mean([x["total_ms"] for x in rec0])),
        "frac": float(np.mean([x["frac"] for x in rec0])),
    })

    # Fast stages on identical trajectories
    for pol_name, label in [
        ("g_twopass_fast", "1_fast_engine_1d_defect_2pass"),
        ("voc_brace_2pass", "2_add_horizon_voc_2pass"),
        ("voc_brace", "3_single_pass_shadow_price_voc_brace"),
        ("early", "4_early_schedule_zero_risk"),
    ]:
        rs = [run_fast_rollout(pol_name, fast_surr, kernel, cal_fast,
                               tr["u0"], tr["params"], tr["t0"], tr["dt"],
                               tr["n_steps"], budget, tr["ref_states"], pde="burgers")
              for tr in trajs]
        stages.append({
            "stage": label,
            "rel_l2_mean": float(np.mean([r.rel_l2_mean for r in rs])),
            "prep_ms": float(np.mean([r.cost.prep_ms for r in rs])),
            "total_ms": float(np.mean([r.cost.total_ms for r in rs])),
            "frac": float(np.mean([r.intervention_fraction for r in rs])),
        })
    return stages


def run_scaling_benchmark(surr: NeuralSurrogate) -> List[dict]:
    """Measure CPU wall-clock, peak RSS, and throughput across nx = 64..512 and T = 60, 120."""
    rows = []
    for nx in [64, 128, 256, 512]:
        cfg = SurrogateConfig(nx=nx, n_params=1, n_time=1, hidden_layers=3, hidden_units=64, activation="relu")
        s_nx = NeuralSurrogate(cfg) if nx != 64 else surr
        if nx != 64:
            s_nx.u_mean = np.zeros(nx); s_nx.u_std = np.ones(nx)
            s_nx.p_mean = np.array([0.02]); s_nx.p_std = np.array([0.01])
            s_nx.t_mean = 0.0; s_nx.t_std = 1.0
            s_nx.inc_mean = np.zeros(nx); s_nx.inc_std = np.ones(nx)
        fast_nx = FastNumpySurrogate(s_nx)
        kernel_nx = FastBurgersKernel(nx=nx, L=1.0)
        solver_nx = BurgersSolver(nx=nx, L=1.0, nu=0.015)
        x = np.linspace(0.0, 1.0, nx, endpoint=False)
        u0 = np.sin(2.0 * np.pi * x) + 0.3 * np.cos(4.0 * np.pi * x)
        dt = min(0.001, solver_nx.stable_dt(u0, safety=0.35))
        cal_dummy = FastDefectCalibrator(); cal_dummy.median_defect = 0.01
        _, ref = solver_nx.solve_trajectory(u0, 0.0, 60 * dt, dt)

        for n_steps in [60, 120] if nx <= 256 else [60]:
            if ref.shape[0] < n_steps + 1:
                _, ref_use = solver_nx.solve_trajectory(u0, 0.0, n_steps * dt, dt)
            else:
                ref_use = ref[:n_steps + 1]
            for pol in ["always_neural", "always_numerical", "voc_brace", "early"]:
                # Repeated runs (5x) for stable median & worst-case
                times_ms = []
                for _ in range(5):
                    r = run_fast_rollout(pol, fast_nx, kernel_nx, cal_dummy,
                                         u0, np.array([0.015]), 0.0, dt,
                                         n_steps, 0.20, ref_use, pde="burgers")
                    times_ms.append(r.cost.total_ms)
                rows.append({
                    "nx": nx,
                    "n_steps": n_steps,
                    "policy": pol,
                    "median_ms": float(np.median(times_ms)),
                    "max_ms": float(np.max(times_ms)),
                    "throughput_steps_per_s": float(n_steps / (np.median(times_ms) / 1000.0)),
                })
    return rows


def main():
    t_start_wall = time.perf_counter()
    t_start_cpu = os.times()

    out_dir = "results/brace_v2"
    os.makedirs(out_dir, exist_ok=True)

    cal_paths = collect_npz_paths("data/processed/burgers/calibration")
    test_paths = collect_npz_paths("data/processed/burgers/test")[:N_TEST]
    ood_paths = collect_npz_paths("data/processed/burgers/ood_test")[:N_TEST]

    test_trajs = _load_trajs(test_paths, N_STEPS)
    ood_trajs = _load_trajs(ood_paths, N_STEPS)
    test_trajs_120 = _load_trajs(test_paths, 120)

    main_records: List[dict] = []
    ood_records: List[dict] = []
    long_records: List[dict] = []
    cal_records: List[dict] = []
    ablation_records: List[dict] = []
    sensitivity_records: List[dict] = []

    for seed in SEEDS:
        print(f"[Seed {seed}] loading surrogate & fitting calibrators...")
        surr = NeuralSurrogate()
        surr.load(f"checkpoints/surrogate_seed{seed}.pt", device="cpu")
        fast_surr = FastNumpySurrogate(surr)
        kernel = FastBurgersKernel(nx=64, L=L_DOMAIN)

        # Fit both original 6-feature RiskEstimator and FastDefectCalibrator on cal split
        re_orig = RiskEstimator(tau=TAU, L=L_DOMAIN, seed=seed)
        re_orig.fit(surr, cal_paths, stride=4)

        cal_fast = FastDefectCalibrator(tau=TAU, alpha=0.10, seed=seed)
        cal_fast.fit_from_paths(fast_surr, kernel, cal_paths, stride=4, max_steps=None, pde="burgers")

        cal_fast_h60 = FastDefectCalibrator(tau=TAU, alpha=0.10, seed=seed)
        cal_fast_h60.fit_from_paths(fast_surr, kernel, cal_paths, stride=2, max_steps=N_STEPS, pde="burgers")

        # Calibration metrics on held-out TEST (first 60 steps) and OOD_TEST
        cal_records.append(evaluate_calibration(seed, surr, fast_surr, kernel, re_orig,
                                                cal_fast, cal_fast_h60, test_paths, "test_h60", max_steps=60, stride=1))
        cal_records.append(evaluate_calibration(seed, surr, fast_surr, kernel, re_orig,
                                                cal_fast, cal_fast_h60, test_paths, "test_full", max_steps=9999, stride=4))
        cal_records.append(evaluate_calibration(seed, surr, fast_surr, kernel, re_orig,
                                                cal_fast, cal_fast_h60, ood_paths, "ood_h60", max_steps=60, stride=1))

        # Run Main TEST (60 steps) and OOD_TEST (60 steps)
        for split_name, trajs, target_list in [("test", test_trajs, main_records), ("ood_test", ood_trajs, ood_records)]:
            for tr in trajs:
                # Non-budgeted endpoints (A and B)
                for pol, bval in [("always_neural", 0.0), ("always_numerical", 1.0)]:
                    st = run_fast_rollout(pol, fast_surr, kernel, cal_fast_h60,
                                          tr["u0"], tr["params"], tr["t0"], tr["dt"],
                                          tr["n_steps"], bval, tr["ref_states"], pde="burgers")
                    target_list.append(_record_from_stats(split_name, seed, tr["traj_id"], tr["nu"], st))

                # Budgeted & threshold policies across 5 budgets
                for bud in BUDGETS:
                    for pol in POLICIES_EVAL[2:]:
                        st = run_fast_rollout(pol, fast_surr, kernel, cal_fast_h60,
                                              tr["u0"], tr["params"], tr["t0"], tr["dt"],
                                              tr["n_steps"], bud, tr["ref_states"], pde="burgers",
                                              lam=1.0, kappa=1.0)
                        target_list.append(_record_from_stats(split_name, seed, tr["traj_id"], tr["nu"], st))

        # Long-horizon (120 steps) on test_trajs_120 for key policies
        for tr in test_trajs_120:
            for bud in [0.10, 0.20, 0.40]:
                for pol in ["early", "uniform", "g_twopass_fast", "anchor_ema", "aci_budgeted", "voc_brace", "voc_brace_conformal"]:
                    st = run_fast_rollout(pol, fast_surr, kernel, cal_fast_h60,
                                          tr["u0"], tr["params"], tr["t0"], tr["dt"],
                                          tr["n_steps"], bud, tr["ref_states"], pde="burgers")
                    long_records.append(_record_from_stats("test_h120", seed, tr["traj_id"], tr["nu"], st))

        # Component ablation & sensitivity on seed 0
        if seed == 0:
            print("[Seed 0] running component ablation, sensitivity & scaling...")
            ablation_records = run_component_ablation(surr, fast_surr, kernel, re_orig, cal_fast_h60, test_trajs, budget=0.20)
            for lam in [0.92, 0.95, 0.98, 1.00]:
                for kappa in [0.95, 1.00, 1.05, 1.10]:
                    for ewma_a in [0.2, 0.3, 0.5]:
                        if lam != 1.0 and ewma_a != 0.3:
                            continue
                        for sp_name, trajs in [("test", test_trajs), ("ood_test", ood_trajs)]:
                            rs = [run_fast_rollout("voc_brace", fast_surr, kernel, cal_fast_h60,
                                                   tr["u0"], tr["params"], tr["t0"], tr["dt"],
                                                   tr["n_steps"], 0.20, tr["ref_states"], pde="burgers",
                                                   lam=lam, kappa=kappa, ewma_alpha=ewma_a)
                                  for tr in trajs]
                            sensitivity_records.append({
                                "split": sp_name, "lam": lam, "kappa": kappa, "ewma_alpha": ewma_a,
                                "rel_l2_mean": float(np.mean([r.rel_l2_mean for r in rs])),
                                "rel_l2_max": float(np.mean([r.rel_l2_max for r in rs])),
                                "rel_l2_final": float(np.mean([r.rel_l2_final for r in rs])),
                                "total_ms": float(np.mean([r.cost.total_ms for r in rs])),
                                "avg_risk_calls": float(np.mean([r.cost.n_risk_calls for r in rs])),
                            })
            scaling_records = run_scaling_benchmark(surr)

    # Repeated benchmark stability (10x sweeps on seed 0 test_trajs at B=0.20)
    surr0 = NeuralSurrogate(); surr0.load("checkpoints/surrogate_seed0.pt", device="cpu")
    fast0 = FastNumpySurrogate(surr0); kernel0 = FastBurgersKernel(nx=64, L=L_DOMAIN)
    cal0 = FastDefectCalibrator(tau=TAU, alpha=0.10, seed=0)
    cal0.fit_from_paths(fast0, kernel0, cal_paths, stride=2, max_steps=N_STEPS, pde="burgers")
    repeat_records = []
    for pol in ["always_neural", "always_numerical", "early", "uniform", "g_twopass_fast", "anchor_ema", "aci_budgeted", "voc_brace", "voc_brace_conformal"]:
        sweep_ms = []
        for rep in range(10):
            t0_r = time.perf_counter()
            for tr in test_trajs:
                run_fast_rollout(pol, fast0, kernel0, cal0, tr["u0"], tr["params"], tr["t0"], tr["dt"],
                                 tr["n_steps"], 0.20 if pol not in ("always_neural", "always_numerical") else (0.0 if pol == "always_neural" else 1.0),
                                 tr["ref_states"], pde="burgers")
            sweep_ms.append(((time.perf_counter() - t0_r) * 1000.0) / len(test_trajs))
        repeat_records.append({
            "policy": pol,
            "n_sweeps": 10,
            "median_ms_per_traj": float(np.median(sweep_ms)),
            "iqr_ms_per_traj": float(np.percentile(sweep_ms, 75) - np.percentile(sweep_ms, 25)),
            "min_ms_per_traj": float(np.min(sweep_ms)),
            "max_ms_per_traj": float(np.max(sweep_ms)),
        })

    wall_elapsed = time.perf_counter() - t_start_wall
    cpu_end = os.times()
    cpu_user = cpu_end.user - t_start_cpu.user
    cpu_sys = cpu_end.system - t_start_cpu.system
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    meta_summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": float(wall_elapsed),
        "cpu_user_seconds": float(cpu_user),
        "cpu_sys_seconds": float(cpu_sys),
        "cpu_utilization_pct": float(100.0 * (cpu_user + cpu_sys) / max(wall_elapsed, 1e-9)),
        "peak_rss_mb": float(peak_rss_mb),
        "n_main_records": len(main_records),
        "n_ood_records": len(ood_records),
        "n_long_records": len(long_records),
    }

    with open(os.path.join(out_dir, "main_test_records.json"), "w") as f:
        json.dump(main_records, f)
    with open(os.path.join(out_dir, "ood_test_records.json"), "w") as f:
        json.dump(ood_records, f)
    with open(os.path.join(out_dir, "long_h120_records.json"), "w") as f:
        json.dump(long_records, f)
    with open(os.path.join(out_dir, "calibration_comparison.json"), "w") as f:
        json.dump(cal_records, f, indent=2)
    with open(os.path.join(out_dir, "component_ablation.json"), "w") as f:
        json.dump(ablation_records, f, indent=2)
    with open(os.path.join(out_dir, "sensitivity.json"), "w") as f:
        json.dump(sensitivity_records, f, indent=2)
    with open(os.path.join(out_dir, "scaling.json"), "w") as f:
        json.dump(scaling_records, f, indent=2)
    with open(os.path.join(out_dir, "repeat_timings.json"), "w") as f:
        json.dump(repeat_records, f, indent=2)
    with open(os.path.join(out_dir, "run_metadata.json"), "w") as f:
        json.dump(meta_summary, f, indent=2)

    print("\n=== BENCHMARK SUITE COMPLETE ===")
    print(json.dumps(meta_summary, indent=2))


if __name__ == "__main__":
    main()
