# BRACE-v2: Final Research Report

**Branch:** `brace-v2` (branched from `master` at `48ecd64`, original history preserved)  
**Hardware (inspected):** Intel Core i5-6500 (4 cores, 4 threads, AVX2), 7.2 GiB RAM, Ubuntu Linux, CPU-only (`Python 3.14.4`, `torch 2.15.0+cpu`, `numpy 2.5.4`, `scipy 1.18.1`, `pytest 9.2.0`).  
**Baseline reproduced:** `exp_20261207_100942_f749e350` matches authoritative `exp_20261105_134910_63a5fa94` (3,500 records: 5 seeds × 25 test trajectories × 8 policies × 5 budgets) with `0.00e+00` max `rel_l2_mean` discrepancy.

---

## 1. Root-Cause Diagnosis of Original BRACE-CPU

1. **89% of surrogate time was dispatch overhead:** Original `NeuralSurrogate.predict` takes `0.146 ms/step` (`9.13 ms` per 60-step rollout), only `1.29×` faster than `BurgersSolver.advance` (`11.76 ms`). Pure-NumPy FP32 execution (`FastNumpySurrogate`) of the exact same 16,768-param MLP takes **`0.0167 ms/step`** (`8.8×` faster, max diff `8.34e-09`), restoring an actual `~3×` surrogate-vs-fast-RK4 speedup.
2. **Risk evaluation cost 4–5× more than the numerical solver:** Original `RiskEstimator.score` took `0.778–0.827 ms/step` (`58 ms` Pass-1 prep + `9.8 ms` exec = `67.9 ms` total at $B=0.20$, **5.8× slower than running 100% exact RK4 `B_always_numerical` = `11.76 ms`**). Causes: redundant `predict()` inside `score()`, 3 extra `predict()` calls in `temporal_inconsistency` (which erroneously passes `t + dt/2` to a fixed-`dt` model and *degrades* 60-step AUROC: `0.9478` vs `0.9953` for 1D defect alone), and `np.roll` heap allocations.
3. **Two algorithmic flaws in `G_brace_budget`:** (i) Binary Platt probability $P(e_t > \tau)$ saturates near `1.0` for all errors $\gg \tau$, collapsing top-$k$ ranking; (ii) unweighted step risk ignores remaining horizon $R = T - t$, causing `G_brace_budget` (`relL2 = 0.15884` at $B=0.20$) to perform identically to blind `uniform` spacing (`0.1686–0.1732`) instead of the combinatorial greedy oracle (`0.11929` on 10-traj pilot).
4. **Prior `G_ONLINE` defect verified:** Reproducing `autonomous-research-rebuild`'s `G_ONLINE` (`g_online_rebuild`) gives `0.13226` — bit-identical to blind `early` (`0.13226`) because `if len(visited_risks) <= k: intervene = True` unconditionally spends all $k$ slots on steps `0..k-1`.

---

## 2. BRACE-v2 Design & Novel Algorithm (`VoC-BRACE`)

Implemented in [`src/brace_v2/`](file:///home/mukesh/Documents/BRACE_CPU-V2/src/brace_v2/):
- **Execution Engine ([fast_engine.py](file:///home/mukesh/Documents/BRACE_CPU-V2/src/brace_v2/fast_engine.py)):** `FastNumpySurrogate` (FP32 NumPy MLP) + `FastBurgersKernel` / `FastAdvectionDiffusionKernel` (slice-indexed periodic stencils with preallocated buffers: `0.052 ms` RK4 vs `0.201 ms` original; `0.016 ms` defect vs `0.057 ms`).
- **Calibrator ([calibrators.py](file:///home/mukesh/Documents/BRACE_CPU-V2/src/brace_v2/calibrators.py)):** `FastDefectCalibrator` uses the scale-free Forward-Euler defect $\hat{\epsilon}_t = \|(\hat{u}_{t+1} - u_t) - \Delta t\,\mathcal{N}(u_t)\|_2 / (\|u_t\|_2 + 10^{-12})$ (zero extra neural calls, $\rho = 0.9659$ with true 1-step error on test, $\rho = 0.6783$ on OOD), 1D Newton Platt calibration, and Split Conformal Risk Control upper bounds.
- **Novel Controller (`voc_brace`, [controllers.py](file:///home/mukesh/Documents/BRACE_CPU-V2/src/brace_v2/controllers.py)):**
  - **Mathematical formulation:** Under linearized error propagation with factor $\lambda$, a local defect $\hat{\epsilon}_t$ contributes $V_t = \hat{\epsilon}_t W_\lambda(R)$ over $R = T - t$ remaining steps, where $W_\lambda(h) = \sum_{j=0}^{h-1}\lambda^j$. With $b_t = k - \text{used}$ budget slots left and EWMA defect scale $\tilde{\epsilon}_t$, the $b_t$-th best remaining slot has shadow price $\tilde{\epsilon}_t W_\lambda(R - b_t)$, yielding the causal single-pass rule:
    $$\pi_t = \begin{cases} 0 & b_t \le 0 \quad (\text{skip risk check}) \\ 1 & b_t \ge R \quad (\text{skip neural + risk}) \\ \mathbb{I}[\hat{\epsilon}_t W_\lambda(R) \ge \kappa \tilde{\epsilon}_t W_\lambda(R - b_t)] & 0 < b_t < R \end{cases}$$
    For $\lambda = 1, \kappa = 1$ (validation-selected), this reduces to $\hat{\epsilon}_t / \tilde{\epsilon}_t \ge 1 - b_t / R$.
  - **Complexity:** $O(1)$ per-step controller arithmetic (vs $O(T^2\log T)$ sorting in `G_ONLINE`), $O(T)$ precomputed weights, $\le T$ neural calls, and early risk-skipping (`17.7/60` risk calls at $B=0.20$).

---

## 3. Verified Experimental Results

### A. Burgers-1D In-Distribution (`test`, 5 seeds × 25 trajs, 60 steps, FastEngine) at $B=0.20$

| Policy | `relL2_mean ± CI95` | `relL2_max` | `relL2_final` | `frac` | `total_ms` | `risk_calls` |
|---|---|---|---|---|---|---|
| `always_neural` | `0.25495 ± 0.01765` | `0.3643` | `0.3556` | `0.000` | `1.198` | `0.0` |
| `always_numerical` | `0.00000 ± 0.00000` | `0.0000` | `0.0000` | `1.000` | `2.994` | `0.0` |
| `fixed_threshold` (overshoots) | `0.08878 ± 0.00733` | `0.1528` | `0.1461` | `0.370` | `3.657` | `60.0` |
| `g_twopass_fast` | `0.21085 ± 0.02058` | `0.3102` | `0.2216` | `0.200` | `4.048` | `60.0` |
| `uniform` | `0.17320 ± 0.01250` | `0.2388` | `0.2125` | `0.200` | `1.669` | `0.0` |
| `g_online_topk` | `0.16677 ± 0.01044` | `0.2465` | `0.2204` | `0.200` | `6.219` | `50.1` |
| `aci_budgeted` | `0.16582 ± 0.01152` | `0.2361` | `0.2148` | `0.200` | `3.084` | `58.1` |
| `conformal_rc` | `0.14169 ± 0.00793` | `0.2445` | `0.2343` | `0.200` | `2.492` | `30.7` |
| `anchor_ema` | `0.14118 ± 0.00765` | `0.2450` | `0.2351` | `0.200` | `2.392` | `29.3` |
| `early` | `0.13226 ± 0.00655` | `0.2470` | `0.2440` | `0.200` | `1.557` | `0.0` |
| **`voc_brace` (BRACE-v2)** | **`0.13288 ± 0.00718`** | `0.2437` | `0.2406` | **`0.200`** | **`2.227`** | **`17.7`** |
| `voc_brace_conformal` | `0.13276 ± 0.00711` | `0.2441` | `0.2411` | `0.200` | `2.258` | `17.1` |

### B. Speedup & Accuracy vs Original Authoritative `G_brace_budget`

| Budget | Orig `relL2` | `voc_brace` `relL2` | Error Reduction | Orig True / Exec ms | `voc_brace` ms | Speedup (vs True / Exec) |
|---|---|---|---|---|---|---|
| `0.05` | `0.22171` | `0.21516` | `-3.0%` | `67.30` / `9.27` | `1.455` | **`46.2×` / `6.4×`** |
| `0.10` | `0.19696` | `0.18296` | `-7.1%` | `67.46` / `9.42` | `1.785` | **`37.8×` / `5.3×`** |
| `0.20` | `0.15884` | `0.13288` | `-16.3%` | `67.93` / `9.79` | `2.227` | **`30.5×` / `4.4×`** |
| `0.40` | `0.10827` | `0.07274` | `-32.8%` | `68.69` / `10.41` | `3.052` | **`22.5×` / `3.4×`** |
| `0.60` | `0.06450` | `0.03423` | `-46.9%` | `69.28` / `10.94` | `3.908` | **`17.7×` / `2.8×`** |

### C. Long Horizon ($T=120$), OOD Shift, and Advection-Diffusion

- **Long-horizon Burgers ($T=120$, 5 seeds × 25 trajs):** `voc_brace` **strictly and significantly outperforms `early`** at every budget ($B=0.10$: `0.21889` vs `0.22132`, traj $p=4.22\times 10^{-3}, d_z=-0.63$; $B=0.20$: `0.16511` vs `0.16930`, $p=1.92\times 10^{-3}, d_z=-0.70$; $B=0.40$: `0.09662` vs `0.09690`, $p=1.79\times 10^{-3}, d_z=-0.70$) and outperforms `anchor_ema`, `aci_budgeted`, `uniform`, and `g_twopass_fast` ($p \le 0.0069$).
- **OOD Burgers ($\nu \in [0.005, 0.008]$, nonzero mean ICs, 5 seeds × 25 trajs):** `voc_brace` at $B=0.20$ gets `0.23761` vs `early` `0.23800` ($p=0.314$, ns), `anchor_ema` `0.24138`, `aci_budgeted` `0.26809` ($p=7.0\times 10^{-9}$), `uniform` `0.28096` ($p=3.1\times 10^{-9}$), and `g_twopass_fast` `0.28464`.
- **Advection-Diffusion 1D (3 seeds × 30 trajs):** `voc_brace` (`0.04748` at $B=0.20$) beats `anchor_ema` (`0.05746`, $p=1.4\times 10^{-7}$), `aci_budgeted` (`0.05757`, $p=1.1\times 10^{-14}$), and `uniform` (`0.05758`, $p=2.8\times 10^{-12}$); `voc_brace_2pass` (`0.04659`) significantly beats `early` (`0.04741`, $p=1.1\times 10^{-4}, d_z=-0.82$).
- **Calibration (5-seed mean, `test_h60`):** `FastDefectCalibrator` achieves `AUROC = 0.9953`, `ECE = 0.0664`, `Brier = 0.0381` at `0.0631 ms/step` vs original `RiskEstimator` `AUROC = 0.9478`, `ECE = 0.1000`, `Brier = 0.1087` at `0.827 ms/step` (**13.1× faster scoring**, higher AUROC, 65% lower Brier). On `test_full`, `AUROC = 0.9966, ECE = 0.0172, Brier = 0.0161` vs `0.9870 / 0.0297 / 0.0347`.

---

## 4. Answers to the 10 Research Questions

1. **Is the original BRACE algorithm actually efficient?** **No.** At `67.9 ms/rollout` ($B=0.20$), it was `5.8×` slower than running the exact numerical solver 100% of the time (`11.76 ms`), due to Pass-1 redundancy (`300` PyTorch calls) and `0.83 ms/step` risk extraction.
2. **Which existing technique performs best?** Among zero-overhead baselines on 60-step Burgers `rel_l2_mean`, **`early`** (`0.13226`) is near the greedy oracle (`0.11929` on 10-traj pilot). Among adaptive literature baselines, **`anchor_ema`** (`0.14118`) and **`conformal_rc`** (`0.14169`) beat `aci_budgeted` (`0.16582`) and `g_twopass_fast` (`0.21085`) on `rel_l2_mean`, whereas **`aci_budgeted`** and **`uniform`** yield lower `rel_l2_final` (`0.2125–0.2148` vs `0.2440`).
3. **Which technique has the lowest computational overhead?** **`early`** (`0.000 ms` risk overhead, `1.557 ms` total at $B=0.20$) and **`uniform`** (`1.669 ms`). Among adaptive risk-aware methods, **`voc_brace`** has the lowest overhead (`0.341 ms` risk, `2.227 ms` total — `17.7` risk calls/rollout).
4. **Can a hybrid approach improve performance?** Combining Split Conformal upper bounds with `voc_brace` (`voc_brace_conformal`) yielded negligible accuracy difference (`0.13276` vs `0.13288`, $p=0.048$–$0.99$) because monotone rescaling does not alter defect ratios; however, combining `FastNumpySurrogate` + slice-based PDE defect + single-pass `VoC` shadow-pricing produced the primary `17.7–46.2×` speedup and `-3%` to `-47%` error gains.
5. **Does the newly developed algorithm (`voc_brace`) outperform existing approaches?** **Yes**, significantly over all adaptive/risk-based competitors (`g_twopass_fast`, `g_online_topk`, `anchor_ema`, `aci_budgeted`, `uniform`, `conformal_rc`) across `test`, `ood_test`, `T=120`, and `advdiff`, and **significantly over `early` at $T=120$** ($p \le 0.0042$). On 60-step `test`/`ood_test`, `voc_brace` matches `early` statistically ($p=0.058$–$0.684$).
6. **What is the actual speedup and memory reduction?** End-to-end rollout speedup is **`17.7×–46.2×`** vs original `G_brace_budget` true total (`67.3–69.3 ms -> 1.46–3.91 ms`) and **`2.8×–6.4×`** vs original execution-only time; at $B \le 0.20$, `voc_brace` is **`1.34×–2.06×` faster than `always_numerical` on the same FastEngine** (`2.994 ms`). Peak RSS stayed at `364 MB` across the entire suite (vs `7.2 GiB` available; minimal per-rollout buffer allocations `< 4 KB` vs PyTorch tensor churn).
7. **What quality or reliability trade-offs occur?** Front-loading / `voc_brace` minimizes `rel_l2_mean`, while `uniform`/`aci_budgeted` trade higher `rel_l2_mean` for ~12% lower `rel_l2_final`. Under severe OOD (`fail_rate > 98%`), binary AUROC degrades (`0.44`), though continuous Spearman rank correlation of Euler defect remains `0.6783`. At `B >= 0.40` on small `nx=64`, `voc_brace` (`3.05–3.91 ms`) becomes slightly slower than 100% fast RK4 (`2.99 ms`) because neural+risk+solver costs add up when interventions are frequent.
8. **Which implementation offers the best overall efficiency?** **`voc_brace`** when adaptive shock/horizon sensitivity is required (`T=120`, OOD, or unknown error profile), and **`early`** when errors strictly decay from $t=0$ on short fixed horizons (`T=60`).
9. **Under what conditions does each technique perform best?** `early` excels on short dissipative rollouts with decaying initial transients; `voc_brace` excels on longer horizons ($T=120$), delayed-shock/OOD rollouts, and regimes where initial states are smooth; `uniform`/`aci_budgeted` excel when minimizing terminal error `rel_l2_final` is prioritized; `always_numerical` is best on tiny `nx=64` grids when budgets exceed `~35–40%`.
10. **What limitations prevent further improvement?** (i) On `nx=64` 1D Burgers, fast RK4 only takes `0.052 ms/step`, capping the ceiling for hybrid acceleration at high budgets (unlike `nx >= 256` where RK4 scales up and `voc_brace` maintains larger speedups: `2.77 ms` vs `4.59 ms` at `nx=256`); (ii) one-step solver correction advances from the surrogate's current state rather than true state, so past accumulated drift cannot be erased; (iii) `FastDefectCalibrator` requires one PDE `rhs` evaluation (`~0.016 ms`) per checked step.

---

## 5. Verification Status & Failed / Negative Experiments

- **Verified:** All 28 unit/regression tests pass (`pytest tests/ -v`); `0` NaNs/Infs across all `24,055` evaluation records (`8,375` main + `8,375` OOD + `2,625` $T=120$ + `4,680` AdvDiff); `0.000000` max budget deviation across all budgeted policies; causality verified (perturbing future ground truth leaves decisions bit-identical).
- **Negative / Unsuccessful findings reported honestly:**
  - `g_twopass_fast` (`0.21085` at $B=0.20$) performed *worse* than original `G_brace_budget` because sharp 1D Platt probabilities saturated at `1.0`.
  - Naive online quantile tracking (`g_online_topk`, `0.16677`) failed on decaying-error trajectories because early large scores inflate historical quantiles, starving mid-rollout steps until forced late interventions.
  - `voc_brace_conformal` did not significantly improve over `voc_brace` (`diff <= 0.00011`).
  - First `nx=512` scaling test (`dt=0.0005`) overflowed explicit RK4 stability limit (`dx^2/(2*nu) = 1.27e-4`) and was replaced by `stable_dt`-constrained scaling.
  - First Advection-Diffusion run (`tau=0.01`, 40 epochs) had `0.0%` failure rate (`AUROC=nan`), so parameters were adjusted (`a in [1.0, 2.5], D in [0.001, 0.005], tau=0.002`) in `advection_diffusion_v2`.
