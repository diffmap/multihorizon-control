"""Conditional second moments for the market state and portfolio tracking error."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigvalsh, solve_discrete_lyapunov

from .var_process import VARMarkovState, VARProcess


def rolling_energy_limit(rate: float, drift: float, noise: float) -> float:
    """Solve the scalar RMS recurrence for uniform bounds in one common metric."""

    if not np.isfinite([rate, drift, noise]).all() or not 0 <= rate < 1 or min(drift, noise) < 0:
        raise ValueError("invalid squared rate, intercept norm or noise trace")
    root = (np.sqrt(rate) * drift + np.sqrt(drift**2 + (1 - rate) * noise)) / (1 - rate)
    return float(root**2)


@dataclass(frozen=True)
class TrackingLimits:
    """Uniform bounds on absolute conditional bias and conditional standard deviation."""

    bias: float
    sigma: float

    def __post_init__(self):
        if not np.isfinite([self.bias, self.sigma]).all() or min(self.bias, self.sigma) < 0:
            raise ValueError("tracking limits must be finite and nonnegative")

    def rms(self, initial_error: float, decay: float, blocks: int | None = None) -> float:
        """Return the finite or asymptotic RMS bound for the EWMA error."""

        if not 0 <= decay < 1 or (blocks is not None and blocks < 0):
            raise ValueError("invalid decay or block count")
        power = 0.0 if blocks is None else decay**blocks
        noise = self.sigma * np.sqrt((1 - decay) / (1 + decay) * (1 - power**2))
        return float(power * abs(initial_error) + (1 - power) * self.bias + noise)


def var_moments(model: VARProcess, state: VARMarkovState, days: int,
                common_matrix: np.ndarray | None = None) -> dict[str, float]:
    """Compute the exact block moment and a quadratic upper bound for one fit."""

    if days < 1 or not model.is_stable:
        raise ValueError("a stable VAR and a positive block length are required")
    if state.lagged_returns.shape != (model.lag_order, model.series_count):
        raise ValueError("lag dimensions differ from the fitted VAR")
    f = model.companion_matrix
    n = model.series_count
    a = np.linalg.matrix_power(f, days)
    q = np.zeros_like(f, dtype=float)
    for _ in range(days):
        q = f @ q @ f.T
        q[:n, :n] += model.innovation_covariance
    x = state.lagged_returns.ravel().copy()
    if common_matrix is None:
        x -= np.tile(model.unconditional_mean, model.lag_order)
        p = solve_discrete_lyapunov(a.T, np.eye(len(x)))
        drift = np.zeros_like(x)
    else:
        p = np.asarray(common_matrix, dtype=float)
        drift = np.zeros_like(x)
        for _ in range(days):
            drift = f @ drift
            drift[:n] += model.intercept
    p = (p + p.T) / 2
    rate = float(eigvalsh(a.T @ p @ a, p)[-1])
    if not 0 <= rate < 1:
        raise ValueError("the quadratic metric does not contract over this block")
    value = float(x @ p @ x)
    mean = a @ x + drift
    noise = float(np.trace(p @ q))
    b = np.sqrt(drift @ p @ drift)
    result = {
        "var_energy": value,
        "var_squared_rate": rate,
        "var_noise_trace": noise,
        "var_drift_norm": float(b),
        "var_expected_next_energy": float(mean @ p @ mean + noise),
        "var_next_energy_bound": float((np.sqrt(rate * value) + b)**2 + noise),
    }
    if common_matrix is None:
        result["frozen_var_energy_limit"] = noise / (1 - rate)
        result["frozen_var_stationary_energy"] = float(
            np.trace(p @ solve_discrete_lyapunov(a, q))
        )
    return result


def tracking_moments(paths, weights, benchmark_weight, cost, error, target, decay):
    """Estimate conditional moments on independent paths after selection of the action."""

    gross = 1 + paths[:, :, 0] + paths[:, :, 1:] @ weights
    benchmark = np.asarray(benchmark_weight)
    excess = (paths[:, :, 1:] @ benchmark if benchmark.ndim else benchmark * paths[:, :, 1])
    base = 1 + paths[:, :, 0] + excess
    if not 0 <= cost < 1 or np.any(gross <= 0) or np.any(base <= 0):
        raise ValueError("tracking moments require positive gross returns")
    d = (np.log(gross) - np.log(base)).sum(axis=1) + np.log1p(-cost) - target
    return {
        "forecast_block_bias": float(d.mean()),
        "forecast_block_sigma": float(d.std()),
        "forecast_ewma_mse": float(np.mean((decay * error + (1 - decay) * d)**2)),
    }
