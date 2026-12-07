"""Statistical analysis and independent verification for BRACE-v2 experiments.

Computes:
- Per-policy x budget summaries (mean, std, 95% t-CI across seeds and trajectories)
- Budget compliance audit (mean & max |actual - nominal|)
- Paired statistical tests (paired t-test, Wilcoxon signed-rank, Cohen's d_z)
  at both trajectory-mean level (n=25) and seed-mean level (n=5)
- Calibration comparison (AUROC, ECE, Brier, conformal coverage, step latency)
- Speedup & memory reduction vs original BRACE-CPU baseline

Outputs machine-readable JSON and CSV tables in results/brace_v2/summary/.
"""

from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


def summarize_group(records: List[dict], group_keys=("policy", "budget")) -> List[dict]:
    groups = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in group_keys)].append(r)

    rows = []
    for key in sorted(groups):
        rs = groups[key]
        rel_m = np.array([r["rel_l2_mean"] for r in rs], dtype=float)
        rel_x = np.array([r["rel_l2_max"] for r in rs], dtype=float)
        rel_f = np.array([r["rel_l2_final"] for r in rs], dtype=float)
        frac = np.array([r["intervention_fraction"] for r in rs], dtype=float)
        tot = np.array([r["total_ms"] for r in rs], dtype=float)
        prep = np.array([r["prep_ms"] for r in rs], dtype=float)
        nn_ms = np.array([r["neural_ms"] for r in rs], dtype=float)
        rk_ms = np.array([r["risk_ms"] for r in rs], dtype=float)
        sv_ms = np.array([r["solver_ms"] for r in rs], dtype=float)
        ct_ms = np.array([r["ctrl_ms"] for r in rs], dtype=float)
        nn_calls = np.array([r["n_neural_calls"] for r in rs], dtype=float)
        rk_calls = np.array([r["n_risk_calls"] for r in rs], dtype=float)
        tp = np.array([r["throughput_steps_per_s"] for r in rs], dtype=float)

        # Seed-level aggregation (n_seeds = 5) for honest seed CI
        by_seed = defaultdict(list)
        for r in rs:
            by_seed[r["seed"]].append(r["rel_l2_mean"])
        seed_means = np.array([np.mean(v) for v in by_seed.values()], dtype=float)
        if len(seed_means) >= 2:
            t_mult = float(stats.t.ppf(0.975, df=len(seed_means) - 1))
            seed_ci95 = t_mult * float(np.std(seed_means, ddof=1) / np.sqrt(len(seed_means)))
        else:
            seed_ci95 = 0.0

        bud = float(rs[0]["budget"])
        max_bud_err = float(np.max(np.abs(frac - bud)))

        row = {k: v for k, v in zip(group_keys, key)}
        row.update({
            "n": len(rs),
            "rel_l2_mean": float(rel_m.mean()),
            "rel_l2_std": float(rel_m.std(ddof=1)) if len(rel_m) > 1 else 0.0,
            "seed_ci95": seed_ci95,
            "rel_l2_max": float(rel_x.mean()),
            "rel_l2_final": float(rel_f.mean()),
            "frac_mean": float(frac.mean()),
            "max_budget_err": max_bud_err,
            "total_ms_mean": float(tot.mean()),
            "total_ms_p99": float(np.percentile(tot, 99)),
            "prep_ms_mean": float(prep.mean()),
            "neural_ms_mean": float(nn_ms.mean()),
            "risk_ms_mean": float(rk_ms.mean()),
            "solver_ms_mean": float(sv_ms.mean()),
            "ctrl_ms_mean": float(ct_ms.mean()),
            "n_neural_calls": float(nn_calls.mean()),
            "n_risk_calls": float(rk_calls.mean()),
            "throughput_steps_per_s": float(tp.mean()),
        })
        rows.append(row)
    return rows


def paired_test(records: List[dict], pol_a: str, bud_a: float, pol_b: str, bud_b: float) -> dict:
    """Paired statistical comparison (diff = A - B; negative favors A)."""
    map_a = {(r["seed"], r["traj_id"]): r for r in records if r["policy"] == pol_a and abs(r["budget"] - bud_a) < 1e-9}
    map_b = {(r["seed"], r["traj_id"]): r for r in records if r["policy"] == pol_b and abs(r["budget"] - bud_b) < 1e-9}
    keys = sorted(set(map_a) & set(map_b))
    if not keys:
        return {}

    diffs = np.array([map_a[k]["rel_l2_mean"] - map_b[k]["rel_l2_mean"] for k in keys], dtype=float)
    cost_diffs = np.array([map_a[k]["total_ms"] - map_b[k]["total_ms"] for k in keys], dtype=float)

    # Trajectory-mean aggregation (averaging across seeds per trajectory -> n_traj independent trajectories)
    traj_a = defaultdict(list)
    traj_b = defaultdict(list)
    seed_a = defaultdict(list)
    seed_b = defaultdict(list)
    for k in keys:
        s, tid = k
        traj_a[tid].append(map_a[k]["rel_l2_mean"])
        traj_b[tid].append(map_b[k]["rel_l2_mean"])
        seed_a[s].append(map_a[k]["rel_l2_mean"])
        seed_b[s].append(map_b[k]["rel_l2_mean"])

    tids = sorted(traj_a)
    t_diffs = np.array([np.mean(traj_a[t]) - np.mean(traj_b[t]) for t in tids], dtype=float)
    sids = sorted(seed_a)
    s_diffs = np.array([np.mean(seed_a[s]) - np.mean(seed_b[s]) for s in sids], dtype=float)

    def _stats(arr):
        m = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        dz = m / sd if sd > 1e-12 else 0.0
        if len(arr) >= 2 and sd > 1e-15:
            _, p_t = stats.ttest_1samp(arr, 0.0)
            p_t = float(p_t)
        else:
            p_t = 1.0
        if len(arr) >= 6 and np.any(np.abs(arr) > 1e-15):
            try:
                _, p_w = stats.wilcoxon(arr)
                p_w = float(p_w)
            except Exception:
                p_w = 1.0
        else:
            p_w = float("nan")
        return {"n": len(arr), "mean_diff": m, "cohens_dz": dz, "p_ttest": p_t, "p_wilcoxon": p_w}

    return {
        "comparison": f"{pol_a}({bud_a}) - {pol_b}({bud_b})",
        "cost_diff_ms_mean": float(np.mean(cost_diffs)),
        "pair_level": _stats(diffs),
        "traj_level": _stats(t_diffs),
        "seed_level": _stats(s_diffs),
    }


def write_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    base_dir = "results/brace_v2"
    sum_dir = os.path.join(base_dir, "summary")
    os.makedirs(sum_dir, exist_ok=True)

    main_recs = json.load(open(os.path.join(base_dir, "main_test_records.json")))
    ood_recs = json.load(open(os.path.join(base_dir, "ood_test_records.json")))
    long_recs = json.load(open(os.path.join(base_dir, "long_h120_records.json")))
    cal_recs = json.load(open(os.path.join(base_dir, "calibration_comparison.json")))

    main_sum = summarize_group(main_recs)
    ood_sum = summarize_group(ood_recs)
    long_sum = summarize_group(long_recs)

    write_csv(os.path.join(sum_dir, "main_summary.csv"), main_sum)
    write_csv(os.path.join(sum_dir, "ood_summary.csv"), ood_sum)
    write_csv(os.path.join(sum_dir, "long_h120_summary.csv"), long_sum)

    # Paired tests on main & OOD
    paired_results = {"main_test": [], "ood_test": []}
    for bud in [0.05, 0.10, 0.20, 0.40, 0.60]:
        for comp in [
            ("voc_brace", "g_twopass_fast"),
            ("voc_brace", "uniform"),
            ("voc_brace", "early"),
            ("voc_brace", "anchor_ema"),
            ("voc_brace", "aci_budgeted"),
            ("voc_brace", "g_online_topk"),
            ("voc_brace_conformal", "voc_brace"),
        ]:
            paired_results["main_test"].append(paired_test(main_recs, comp[0], bud, comp[1], bud))
            paired_results["ood_test"].append(paired_test(ood_recs, comp[0], bud, comp[1], bud))
        paired_results["main_test"].append(paired_test(main_recs, "voc_brace", bud, "always_neural", 0.0))
        paired_results["ood_test"].append(paired_test(ood_recs, "voc_brace", bud, "always_neural", 0.0))

    with open(os.path.join(sum_dir, "paired_tests.json"), "w") as f:
        json.dump(paired_results, f, indent=2)

    # Calibration summary across 5 seeds
    cal_by_split = defaultdict(list)
    for c in cal_recs:
        cal_by_split[c["split"]].append(c)
    cal_summary = {}
    for sp, cs in cal_by_split.items():
        cal_summary[sp] = {
            k: float(np.mean([x[k] for x in cs]))
            for k in cs[0] if isinstance(cs[0][k], (int, float)) and k != "seed"
        }
    with open(os.path.join(sum_dir, "calibration_summary.json"), "w") as f:
        json.dump(cal_summary, f, indent=2)

    # Compare against original baseline (exp_20261207_100942_f749e350)
    repro_files = glob.glob("results/repro_baseline/*_all.json")
    baseline_comp = {}
    if repro_files:
        orig_recs = json.load(open(repro_files[0]))
        orig_g = defaultdict(list)
        for r in orig_recs:
            if r["policy"] == "G_brace_budget":
                orig_g[r["budget"]].append(r)
        v2_g = defaultdict(list)
        for r in main_recs:
            if r["policy"] == "voc_brace":
                v2_g[r["budget"]].append(r)
        for bud in sorted(orig_g):
            og = orig_g[bud]
            vg = v2_g[bud]
            o_true_ms = float(np.mean([(r["total_wall_s"] + r["prepare_wall_s"]) * 1000.0 for r in og]))
            o_exec_ms = float(np.mean([r["total_wall_s"] * 1000.0 for r in og]))
            v_ms = float(np.mean([r["total_ms"] for r in vg]))
            o_err = float(np.mean([r["rel_l2_mean"] for r in og]))
            v_err = float(np.mean([r["rel_l2_mean"] for r in vg]))
            baseline_comp[str(bud)] = {
                "orig_rel_l2": o_err,
                "voc_brace_rel_l2": v_err,
                "error_reduction_pct": 100.0 * (o_err - v_err) / o_err,
                "orig_true_ms": o_true_ms,
                "orig_exec_ms": o_exec_ms,
                "voc_brace_ms": v_ms,
                "speedup_vs_orig_true": o_true_ms / v_ms,
                "speedup_vs_orig_exec": o_exec_ms / v_ms,
            }
    with open(os.path.join(sum_dir, "baseline_comparison.json"), "w") as f:
        json.dump(baseline_comp, f, indent=2)

    # Print concise report to stdout
    print("=== MAIN TEST (Burgers 1D, 5 seeds x 25 trajs, FastEngine) at B=0.20 ===")
    for r in main_sum:
        if r["policy"] in ("always_neural", "always_numerical") or abs(r["budget"] - 0.20) < 1e-9:
            print(f"{r['policy']:<22} B={r['budget']:4.2f} relL2={r['rel_l2_mean']:.5f}±{r['seed_ci95']:.5f} "
                  f"max={r['rel_l2_max']:.4f} fin={r['rel_l2_final']:.4f} frac={r['frac_mean']:.3f} "
                  f"ms={r['total_ms_mean']:.3f} (risk={r['risk_ms_mean']:.3f}, nn_calls={r['n_neural_calls']:.1f}, rk_calls={r['n_risk_calls']:.1f})")

    print("\n=== OOD TEST (Burgers 1D shifted nu & mean, 5 seeds x 25 trajs) at B=0.20 ===")
    for r in ood_sum:
        if r["policy"] in ("always_neural", "always_numerical") or abs(r["budget"] - 0.20) < 1e-9:
            print(f"{r['policy']:<22} B={r['budget']:4.2f} relL2={r['rel_l2_mean']:.5f}±{r['seed_ci95']:.5f} "
                  f"max={r['rel_l2_max']:.4f} fin={r['rel_l2_final']:.4f} frac={r['frac_mean']:.3f} ms={r['total_ms_mean']:.3f}")

    print("\n=== CALIBRATION COMPARISON (5-seed means) ===")
    for sp, cs in cal_summary.items():
        print(f"  {sp}: orig_step={cs['orig_step_ms']:.3f}ms fast_step={cs['fast_step_ms']:.4f}ms "
              f"| orig_cal AUROC={cs['orig_cal_auroc']:.4f} ECE={cs['orig_cal_ece']:.4f} Brier={cs['orig_cal_brier']:.4f} "
              f"| fast_h60 AUROC={cs['fast_1d_h60_auroc']:.4f} ECE={cs['fast_1d_h60_ece']:.4f} Brier={cs['fast_1d_h60_brier']:.4f} "
              f"| conf_cov={cs['fast_conformal_coverage']:.3f}")

    print("\n=== SPEEDUP & ACCURACY VS ORIGINAL G_brace_budget ===")
    for b, c in baseline_comp.items():
        print(f"  B={b}: relL2 {c['orig_rel_l2']:.5f} -> {c['voc_brace_rel_l2']:.5f} (-{c['error_reduction_pct']:.1f}%) "
              f"| ms {c['orig_true_ms']:.2f} (exec {c['orig_exec_ms']:.2f}) -> {c['voc_brace_ms']:.3f} "
              f"({c['speedup_vs_orig_true']:.1f}x vs true, {c['speedup_vs_orig_exec']:.1f}x vs exec)")


if __name__ == "__main__":
    main()
