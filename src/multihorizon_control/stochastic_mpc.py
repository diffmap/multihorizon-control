"""Finite-scenario stochastic MPC with root-action non-anticipativity."""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass(frozen=True)
class StochasticMPCSolution:
    first_trade: np.ndarray
    planned_weights: np.ndarray
    planned_trades: np.ndarray
    objective_value: float
    status: str


def solve_stochastic_mpc(
    current_weights: np.ndarray,
    betas: np.ndarray,
    asset_covariances: np.ndarray,
    target_exposure: np.ndarray,
    scenario_returns: np.ndarray,
    scenario_probabilities: np.ndarray,
    *,
    expected_returns: np.ndarray | None = None,
    exposure_weight: float = 20.0,
    risk_weights: np.ndarray | None = None,
    turnover_l2: float = 0.05,
    turnover_l1: float = 0.002,
    return_weight: float = 0.0,
    weight_upper: float = 0.45,
    trade_limit: float = 0.12,
) -> StochasticMPCSolution:
    """Solve a scenario-tree QP with shared first action.

    Scenarios share the root trade and branch after the first observation.
    Scenario returns are forecasts, not future observations available to the root.
    """

    current = np.asarray(current_weights, dtype=float)
    scenarios = np.asarray(scenario_returns, dtype=float)
    probabilities = np.asarray(scenario_probabilities, dtype=float)
    beta_array = np.asarray(betas, dtype=float)
    covariances = np.asarray(asset_covariances, dtype=float)
    target = np.asarray(target_exposure, dtype=float)
    n_scenarios, horizon, n_assets = scenarios.shape
    if current.shape != (n_assets,) or not np.isclose(current.sum(), 1.0):
        raise ValueError("current_weights has an invalid shape or budget")
    if probabilities.shape != (n_scenarios,) or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("scenario_probabilities must be nonnegative and sum to one")
    if beta_array.shape[2] != n_assets or target.size != beta_array.shape[0] * beta_array.shape[1]:
        raise ValueError("spectral inputs have invalid shapes")
    risk = np.ones(beta_array.shape[0]) if risk_weights is None else np.asarray(risk_weights, dtype=float)
    if risk.shape != (beta_array.shape[0],) or np.any(risk < 0):
        raise ValueError("risk_weights must have one nonnegative value per band")
    if expected_returns is None:
        expected = np.zeros_like(scenarios)
    else:
        expected = np.asarray(expected_returns, dtype=float)
        if expected.shape != scenarios.shape:
            raise ValueError("expected_returns must match scenario_returns")

    weights = cp.Variable((n_scenarios, horizon + 1, n_assets))
    trades = cp.Variable((n_scenarios, horizon, n_assets))
    constraints = []
    objective = 0
    for scenario in range(n_scenarios):
        constraints.append(weights[scenario, 0] == current)
        for step in range(horizon):
            constraints += [
                weights[scenario, step + 1] == weights[scenario, step] + trades[scenario, step],
                cp.sum(weights[scenario, step + 1]) == 1,
                cp.sum(trades[scenario, step]) == 0,
                weights[scenario, step + 1] >= 0,
                weights[scenario, step + 1] <= weight_upper,
                cp.norm1(trades[scenario, step]) <= trade_limit,
            ]
            exposure = cp.hstack([beta @ weights[scenario, step + 1] for beta in beta_array])
            stage = exposure_weight * cp.sum_squares(exposure - target)
            stage += sum(risk[k] * cp.quad_form(weights[scenario, step + 1], covariances[k]) for k in range(len(risk)))
            stage += turnover_l2 * cp.sum_squares(trades[scenario, step])
            stage += turnover_l1 * cp.norm1(trades[scenario, step])
            stage -= return_weight * expected[scenario, step] @ weights[scenario, step + 1]
            objective += probabilities[scenario] * stage
    constraints.append(trades[:, 0, :] == trades[0, 0, :])
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or weights.value is None:
        raise RuntimeError(f"stochastic MPC solve failed with status {problem.status}")
    return StochasticMPCSolution(
        first_trade=np.asarray(trades.value[0, 0]).ravel(),
        planned_weights=np.asarray(weights.value),
        planned_trades=np.asarray(trades.value),
        objective_value=float(problem.value),
        status=str(problem.status),
    )


def bootstrap_scenarios(
    history: np.ndarray,
    forecast_path: np.ndarray,
    *,
    scenario_count: int,
    seed: int,
) -> np.ndarray:
    """Create causal return scenarios by resampling historical innovations."""

    values = np.asarray(history, dtype=float)
    forecasts = np.asarray(forecast_path, dtype=float)
    if values.ndim != 2 or forecasts.ndim != 2 or forecasts.shape[1] != values.shape[1]:
        raise ValueError("history and forecast_path have invalid shapes")
    rng = np.random.default_rng(seed)
    residuals = values - values.mean(axis=0)
    indices = rng.integers(0, len(residuals), size=(scenario_count, len(forecasts)))
    return forecasts[None, :, :] + residuals[indices]
