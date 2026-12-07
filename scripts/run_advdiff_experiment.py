"""Secondary PDE benchmark: 1D Advection-Diffusion (u_t + a u_x = D u_xx).

Tests whether BRACE-v2 (VoC-BRACE) generalizes to a non-dissipative/advective
regime where errors do not purely decay from t=0, directly evaluating under
what conditions each policy performs best.

Generates deterministic train/val/cal/test splits (zero leakage), trains
3 seeds of NeuralSurrogate(n_params=2), fits FastDefectCalibrator, and
evaluates all competing controllers across 5 budgets.
"""

from __future__ import annotations

import json
import os
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

torch.set_num_threads(1)

from data.generation.dataset import generate_advection_diffusion_trajectory, save_trajectory
from models.surrogate import NeuralSurrogate, SurrogateConfig
from models.trainer import collect_npz_paths, collate_pairs
from brace_v2.fast_engine import FastNumpySurrogate, FastAdvectionDiffusionKernel
from brace_v2.calibrators import FastDefectCalibrator
from brace_v2.controllers import run_fast_rollout


class AdvDiffPairsDataset(Dataset):
    def __init__(self, npz_paths: List[str], stride: int = 2):
        self.samples: List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]] = []
        for path in npz_paths:
            d = np.load(path)
            states = d["states"].astype(np.float64)
            times = d["times"].astype(np.float64)
            d.close()
            meta = json.load(open(path[:-4] + ".json"))
            params = np.array([float(meta["a"]), float(meta["D"])], dtype=np.float64)
            for i in range(0, min(60, states.shape[0] - 1), stride):
                self.samples.append((states[i], params, float(times[i]), states[i + 1]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def generate_advdiff_dataset(root: str = "data/processed/advection_diffusion_v2"):
    if os.path.exists(os.path.join(root, "manifest.json")):
        return
    splits = {"train": 150, "validation": 30, "calibration": 30, "test": 30}
    counter = 0
    manifest = {"pde": "advection_diffusion", "nx": 64, "dt": 0.001, "t_end": 0.08, "partitions": {}}
    for split, count in splits.items():
        sdir = os.path.join(root, split)
        os.makedirs(sdir, exist_ok=True)
        for i in range(count):
            seed = 910000 + 1000 * counter + i
            counter += 1
            rng = np.random.default_rng(seed)
            a = float(rng.uniform(1.0, 2.5))
            D = float(rng.uniform(0.001, 0.005))
            times, states, meta = generate_advection_diffusion_trajectory(
                seed=seed, nx=64, L=1.0, a=a, D=D, t_end=0.08, dt=0.001,
                ic_type="fourier", ic_n_modes=6, ic_amplitude=1.0,
            )
            meta.partition = split
            save_trajectory(times, states, meta, sdir)
        manifest["partitions"][split] = count
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def train_advdiff_surrogate(seed: int, train_dir: str, val_dir: str, epochs: int = 40) -> NeuralSurrogate:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = SurrogateConfig(
        nx=64, n_params=2, n_time=1, hidden_layers=3, hidden_units=64,
        activation="relu", lr=2e-3, batch_size=256, epochs=epochs, seed=seed, device="cpu",
    )
    s = NeuralSurrogate(cfg)
    train_paths = collect_npz_paths(train_dir)
    val_paths = collect_npz_paths(val_dir)

    all_u, all_p, all_t, inc_pairs = [], [], [], []
    for pth in train_paths:
        d = np.load(pth); states = d["states"].astype(np.float64); times = d["times"].astype(np.float64); d.close()
        meta = json.load(open(pth[:-4] + ".json"))
        params = np.array([float(meta["a"]), float(meta["D"])], dtype=np.float64)
        idx = np.linspace(0, min(60, states.shape[0] - 1), 8, dtype=int)
        all_u.append(states[idx])
        all_p.append(np.tile(params, (len(idx), 1)))
        all_t.append(times[idx])
        for j in range(0, min(60, states.shape[0] - 1), 6):
            inc_pairs.append((states[j], states[j + 1]))

    s.fit_normalization(np.concatenate(all_u), np.concatenate(all_p), np.concatenate(all_t))
    s.fit_increment_normalization(inc_pairs)

    tr_loader = DataLoader(AdvDiffPairsDataset(train_paths, stride=1), batch_size=256, shuffle=True, collate_fn=collate_pairs)
    va_loader = DataLoader(AdvDiffPairsDataset(val_paths, stride=1), batch_size=256, shuffle=False, collate_fn=collate_pairs)

    opt = torch.optim.Adam(s.model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    inc_m = torch.from_numpy(s.inc_mean.astype(np.float32))
    inc_sd = torch.from_numpy(s.inc_std.astype(np.float32))
    best_val, best_state = float("inf"), None

    for _ in range(epochs):
        s.model.train()
        for u_t, p, t, u_next in tr_loader:
            un, pn, tn = s._normalize(u_t, p, t)
            target_n = (torch.from_numpy((u_next - u_t).astype(np.float32)) - inc_m) / inc_sd
            opt.zero_grad()
            loss = loss_fn(s.model(un, pn, tn.unsqueeze(-1)), target_n)
            loss.backward()
            opt.step()
        s.model.eval()
        vloss, vn = 0.0, 0
        with torch.no_grad():
            for u_t, p, t, u_next in va_loader:
                un, pn, tn = s._normalize(u_t, p, t)
                target_n = (torch.from_numpy((u_next - u_t).astype(np.float32)) - inc_m) / inc_sd
                vloss += float(loss_fn(s.model(un, pn, tn.unsqueeze(-1)), target_n).item())
                vn += 1
        if vloss / max(vn, 1) < best_val:
            best_val = vloss / max(vn, 1)
            best_state = {k: v.detach().clone() for k, v in s.model.state_dict().items()}
    if best_state is not None:
        s.model.load_state_dict(best_state)
    return s


def main():
    t0 = time.perf_counter()
    data_root = "data/processed/advection_diffusion_v2"
    generate_advdiff_dataset(data_root)
    cal_paths = collect_npz_paths(os.path.join(data_root, "calibration"))
    test_paths = collect_npz_paths(os.path.join(data_root, "test"))

    test_trajs = []
    for pth in test_paths:
        d = np.load(pth); states = d["states"].astype(np.float64); times = d["times"].astype(np.float64); d.close()
        meta = json.load(open(pth[:-4] + ".json"))
        test_trajs.append({
            "traj_id": meta["trajectory_id"],
            "params": np.array([float(meta["a"]), float(meta["D"])], dtype=np.float64),
            "dt": float(times[1] - times[0]),
            "t0": float(times[0]),
            "u0": states[0],
            "ref_states": states[:61],
            "n_steps": 60,
        })

    policies = [
        "early", "uniform", "g_twopass_fast", "g_online_topk",
        "anchor_ema", "aci_budgeted", "conformal_rc",
        "voc_brace", "voc_brace_2pass", "voc_brace_conformal",
    ]
    budgets = [0.05, 0.10, 0.20, 0.40, 0.60]
    records = []

    for seed in [0, 1, 2]:
        print(f"[AdvDiff Seed {seed}] training surrogate...")
        s = train_advdiff_surrogate(seed, os.path.join(data_root, "train"), os.path.join(data_root, "validation"), epochs=25)
        fast_surr = FastNumpySurrogate(s)
        kernel = FastAdvectionDiffusionKernel(nx=64, L=1.0)
        cal = FastDefectCalibrator(tau=0.002, alpha=0.10, seed=seed)
        diag = cal.fit_from_paths(fast_surr, kernel, cal_paths, stride=2, max_steps=60, pde="advection_diffusion")
        print(f"  cal AUROC={diag['cal_auroc']:.4f} ECE={diag['ece']:.4f} Brier={diag['brier']:.4f}")

        for tr in test_trajs:
            for pol, bval in [("always_neural", 0.0), ("always_numerical", 1.0)]:
                r = run_fast_rollout(pol, fast_surr, kernel, cal, tr["u0"], tr["params"],
                                     tr["t0"], tr["dt"], tr["n_steps"], bval, tr["ref_states"],
                                     pde="advection_diffusion")
                records.append({
                    "seed": seed, "traj_id": tr["traj_id"], "policy": r.policy, "budget": r.budget,
                    "rel_l2_mean": r.rel_l2_mean, "rel_l2_max": r.rel_l2_max, "rel_l2_final": r.rel_l2_final,
                    "intervention_fraction": r.intervention_fraction, "total_ms": r.cost.total_ms,
                })
            for bud in budgets:
                for pol in policies:
                    r = run_fast_rollout(pol, fast_surr, kernel, cal, tr["u0"], tr["params"],
                                         tr["t0"], tr["dt"], tr["n_steps"], bud, tr["ref_states"],
                                         pde="advection_diffusion")
                    records.append({
                        "seed": seed, "traj_id": tr["traj_id"], "policy": r.policy, "budget": r.budget,
                        "rel_l2_mean": r.rel_l2_mean, "rel_l2_max": r.rel_l2_max, "rel_l2_final": r.rel_l2_final,
                        "intervention_fraction": r.intervention_fraction, "total_ms": r.cost.total_ms,
                    })

    os.makedirs("results/brace_v2", exist_ok=True)
    with open("results/brace_v2/advdiff_records.json", "w") as f:
        json.dump(records, f)
    print(f"Advection-Diffusion experiment complete ({len(records)} records) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
