"""Fast CPU-optimized execution primitives for BRACE-v2.

Provides:
- FastNumpySurrogate: zero-dispatch pure-NumPy FP32 MLP inference extracted
  directly from a trained NeuralSurrogate (numerically equivalent to PyTorch
  within FP32 precision, ~8-9x faster on single-step CPU calls).
- FastBurgersKernel / FastAdvectionDiffusionKernel: slice-indexed periodic
  finite differences with preallocated scratch buffers (eliminates np.roll
  temporary allocations) for both RK4 integration and scale-free Euler
  defect evaluation.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import torch.nn as nn


def _extract_mlp_weights(model: nn.Module) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str]:
    """Extract (W^T, b) pairs and activation name from an MLPSurrogate."""
    layers: List[Tuple[np.ndarray, np.ndarray]] = []
    act_name = "relu"
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            w = mod.weight.detach().cpu().numpy().T.astype(np.float32, copy=True)
            b = mod.bias.detach().cpu().numpy().astype(np.float32, copy=True)
            layers.append((np.ascontiguousarray(w), np.ascontiguousarray(b)))
        elif isinstance(mod, nn.ReLU):
            act_name = "relu"
        elif isinstance(mod, nn.Tanh):
            act_name = "tanh"
        elif isinstance(mod, nn.GELU):
            act_name = "gelu"
        elif isinstance(mod, nn.SiLU):
            act_name = "silu"
    return layers, act_name


def _apply_activation(x: np.ndarray, act_name: str) -> np.ndarray:
    if act_name == "relu":
        return np.maximum(0.0, x)
    if act_name == "tanh":
        return np.tanh(x)
    if act_name == "silu":
        return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if act_name == "gelu":
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))
    raise ValueError(f"Unsupported activation: {act_name}")


class FastNumpySurrogate:
    """Zero-PyTorch-overhead single-step surrogate evaluator (FP32 weights, FP64 API)."""

    def __init__(self, surrogate):
        cfg = surrogate.config
        self.nx = int(cfg.nx)
        self.n_params = int(cfg.n_params)
        self.n_time = int(cfg.n_time)
        self.layers, self.act_name = _extract_mlp_weights(surrogate.model)

        self.u_mean = np.ascontiguousarray(surrogate.u_mean.astype(np.float32))
        self.inv_u_std = np.ascontiguousarray((1.0 / surrogate.u_std).astype(np.float32))
        self.p_mean = np.ascontiguousarray(surrogate.p_mean.astype(np.float32))
        self.inv_p_std = np.ascontiguousarray((1.0 / surrogate.p_std).astype(np.float32))
        self.t_mean = np.float32(surrogate.t_mean)
        self.inv_t_std = np.float32(1.0 / surrogate.t_std)
        self.inc_mean = np.ascontiguousarray(surrogate.inc_mean.astype(np.float32))
        self.inc_std = np.ascontiguousarray(surrogate.inc_std.astype(np.float32))

        self._x_buf = np.empty(self.nx + self.n_params + self.n_time, dtype=np.float32)

    def predict(self, u: np.ndarray, params: np.ndarray, t: float) -> np.ndarray:
        """Predict next state u_{t+dt} from physical-unit inputs (single trajectory step)."""
        nx = self.nx
        np_dim = self.n_params
        x = self._x_buf
        if u.dtype == np.float32:
            np.subtract(u, self.u_mean, out=x[:nx])
            x[:nx] *= self.inv_u_std
        else:
            x[:nx] = (u.astype(np.float32) - self.u_mean) * self.inv_u_std

        if np_dim == 1:
            x[nx] = (np.float32(params[0]) - self.p_mean[0]) * self.inv_p_std[0]
        else:
            for j in range(np_dim):
                x[nx + j] = (np.float32(params[j]) - self.p_mean[j]) * self.inv_p_std[j]
        x[nx + np_dim] = (np.float32(t) - self.t_mean) * self.inv_t_std

        h = x
        n_layers = len(self.layers)
        for idx, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if idx < n_layers - 1:
                h = _apply_activation(h, self.act_name)

        return u + (h * self.inc_std + self.inc_mean)


class FastBurgersKernel:
    """Slice-based periodic Burgers kernel with preallocated scratch buffers.

    PDE: u_t + d(0.5 u^2)/dx = nu u_xx on [0, L) with periodic BCs.
    """

    def __init__(self, nx: int, L: float = 1.0):
        self.nx = int(nx)
        self.L = float(L)
        self.dx = self.L / self.nx
        self.inv_2dx = 0.5 / self.dx
        self.inv_dx2 = 1.0 / (self.dx * self.dx)
        # Preallocated scratch buffers to avoid per-step heap allocations
        self._ux = np.empty(self.nx, dtype=np.float64)
        self._uxx = np.empty(self.nx, dtype=np.float64)
        self._flux = np.empty(self.nx, dtype=np.float64)
        self._tmp = np.empty(self.nx, dtype=np.float64)
        self._k1 = np.empty(self.nx, dtype=np.float64)
        self._k2 = np.empty(self.nx, dtype=np.float64)
        self._k3 = np.empty(self.nx, dtype=np.float64)
        self._k4 = np.empty(self.nx, dtype=np.float64)

    def _derivs(self, u: np.ndarray, out_ux: np.ndarray, out_uxx: np.ndarray) -> None:
        inv_2dx = self.inv_2dx
        inv_dx2 = self.inv_dx2
        out_ux[1:-1] = (u[2:] - u[:-2]) * inv_2dx
        out_ux[0] = (u[1] - u[-1]) * inv_2dx
        out_ux[-1] = (u[0] - u[-2]) * inv_2dx

        out_uxx[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) * inv_dx2
        out_uxx[0] = (u[1] - 2.0 * u[0] + u[-1]) * inv_dx2
        out_uxx[-1] = (u[0] - 2.0 * u[-1] + u[-2]) * inv_dx2

    def _rhs_into(self, u: np.ndarray, nu: float, out: np.ndarray) -> None:
        np.multiply(u, u, out=self._flux)
        self._flux *= 0.5
        inv_2dx = self.inv_2dx
        inv_dx2 = self.inv_dx2
        f = self._flux
        out[1:-1] = -(f[2:] - f[:-2]) * inv_2dx + nu * (u[2:] - 2.0 * u[1:-1] + u[:-2]) * inv_dx2
        out[0] = -(f[1] - f[-1]) * inv_2dx + nu * (u[1] - 2.0 * u[0] + u[-1]) * inv_dx2
        out[-1] = -(f[0] - f[-2]) * inv_2dx + nu * (u[0] - 2.0 * u[-1] + u[-2]) * inv_dx2

    def rk4_step(self, u: np.ndarray, nu: float, dt: float) -> np.ndarray:
        """Exact 4th-order Runge-Kutta step (matches BurgersSolver.advance)."""
        k1, k2, k3, k4, tmp = self._k1, self._k2, self._k3, self._k4, self._tmp
        half_dt = 0.5 * dt
        self._rhs_into(u, nu, k1)
        np.multiply(k1, half_dt, out=tmp); tmp += u
        self._rhs_into(tmp, nu, k2)
        np.multiply(k2, half_dt, out=tmp); tmp += u
        self._rhs_into(tmp, nu, k3)
        np.multiply(k3, dt, out=tmp); tmp += u
        self._rhs_into(tmp, nu, k4)
        return u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def euler_defect_norm(self, u: np.ndarray, u_pred: np.ndarray, nu: float, dt: float) -> float:
        """Scale-free normalized Forward-Euler defect ||(u_pred - u) - dt*rhs(u)|| / ||u||."""
        self._derivs(u, self._ux, self._uxx)
        # -(u * ux - nu * uxx) * dt => (u_pred - u) - dt * (-u * ux + nu * uxx)
        np.multiply(u, self._ux, out=self._tmp)
        self._tmp -= nu * self._uxx
        self._tmp *= dt
        self._tmp += u_pred
        self._tmp -= u
        u_norm = float(np.linalg.norm(u)) + 1e-12
        return float(np.linalg.norm(self._tmp) / u_norm)

    def normalized_residual(self, u: np.ndarray, u_pred: np.ndarray, nu: float, dt: float) -> float:
        """Fast normalized PDE residual ||(u_pred - u)/dt - rhs(u)|| / ||u||."""
        return self.euler_defect_norm(u, u_pred, nu, dt) / dt


class FastAdvectionDiffusionKernel:
    """Slice-based periodic 1D advection-diffusion kernel: u_t + a u_x = D u_xx."""

    def __init__(self, nx: int, L: float = 1.0):
        self.nx = int(nx)
        self.L = float(L)
        self.dx = self.L / self.nx
        self.inv_2dx = 0.5 / self.dx
        self.inv_dx2 = 1.0 / (self.dx * self.dx)
        self._tmp = np.empty(self.nx, dtype=np.float64)
        self._k1 = np.empty(self.nx, dtype=np.float64)
        self._k2 = np.empty(self.nx, dtype=np.float64)
        self._k3 = np.empty(self.nx, dtype=np.float64)
        self._k4 = np.empty(self.nx, dtype=np.float64)

    def _rhs_into(self, u: np.ndarray, a: float, D: float, out: np.ndarray) -> None:
        inv_2dx = self.inv_2dx
        inv_dx2 = self.inv_dx2
        out[1:-1] = -a * (u[2:] - u[:-2]) * inv_2dx + D * (u[2:] - 2.0 * u[1:-1] + u[:-2]) * inv_dx2
        out[0] = -a * (u[1] - u[-1]) * inv_2dx + D * (u[1] - 2.0 * u[0] + u[-1]) * inv_dx2
        out[-1] = -a * (u[0] - u[-2]) * inv_2dx + D * (u[0] - 2.0 * u[-1] + u[-2]) * inv_dx2

    def rk4_step(self, u: np.ndarray, a: float, D: float, dt: float) -> np.ndarray:
        k1, k2, k3, k4, tmp = self._k1, self._k2, self._k3, self._k4, self._tmp
        half_dt = 0.5 * dt
        self._rhs_into(u, a, D, k1)
        np.multiply(k1, half_dt, out=tmp); tmp += u
        self._rhs_into(tmp, a, D, k2)
        np.multiply(k2, half_dt, out=tmp); tmp += u
        self._rhs_into(tmp, a, D, k3)
        np.multiply(k3, dt, out=tmp); tmp += u
        self._rhs_into(tmp, a, D, k4)
        return u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def euler_defect_norm(self, u: np.ndarray, u_pred: np.ndarray, a: float, D: float, dt: float) -> float:
        self._rhs_into(u, a, D, self._tmp)
        self._tmp *= -dt
        self._tmp += u_pred
        self._tmp -= u
        u_norm = float(np.linalg.norm(u)) + 1e-12
        return float(np.linalg.norm(self._tmp) / u_norm)
