"""Walk-forward execution for the synthetic spectral MPC controller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mpc import MPCConfig, ParametricMPC
from .spectral import (
    FrequencyBand,
    SpectralPath,
    estimate_spectral_factor_model,
    forecast_spectral_paths,
    make_period_bands,
)
from .state_estimators import StateEstimator, forecast_path
from .stochastic_mpc import bootstrap_scenarios, solve_stochastic_mpc
from .targets import adaptive_target_path


@dataclass(frozen=True)
class WalkForwardResult:
    weights: np.ndarray
    trades: np.ndarray
    portfolio_returns: np.ndarray
    transaction_costs: np.ndarray
    target_errors: np.ndarray
    expected_returns: np.ndarray
    forecast_paths: np.ndarray
    planned_exposure_errors: np.ndarray
    planned_band_risk: np.ndarray
    solver_statuses: tuple[str, ...]


def _drift_weights(weights: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Apply one asset-return step after the trade executes."""

    post_return_weights = weights * (1.0 + returns)
    wealth_change = float(post_return_weights.sum())
    if wealth_change <= 0:
        raise ValueError("synthetic returns caused non-positive portfolio wealth")
    return post_return_weights / wealth_change


def _exposure_error(weights: np.ndarray, betas: np.ndarray, target: np.ndarray) -> float:
    exposure = np.concatenate([beta @ weights for beta in betas])
    return float(np.linalg.norm(exposure - target))


def run_walk_forward(
    asset_returns: np.ndarray,
    factor_returns: np.ndarray,
    target_exposure: np.ndarray,
    *,
    model_asset_returns: np.ndarray | None = None,
    window_length: int = 512,
    test_steps: int = 80,
    initial_weights: np.ndarray | None = None,
    config: MPCConfig | None = None,
    bands: tuple[FrequencyBand, ...] | None = None,
    state_estimator: StateEstimator | None = None,
    transaction_cost_rate: float = 0.001,
    spectral_trend_window: int | None = None,
    adaptive_risk_budget: np.ndarray | None = None,
    spectral_path: SpectralPath | None = None,
) -> WalkForwardResult:
    """Run a causal rolling-estimation and receding-horizon controller.

    At decision time ``t``, the estimator sees only observations in
    ``[t-window_length, t)``. The controller executes only the first trade.

    The spectral forecasts depend only on the data. A caller that runs several
    controllers on the same data can compute them once with
    ``forecast_spectral_paths`` and pass them as ``spectral_path``. Without it,
    the function computes them in one batch before the loop.
    """

    assets = np.asarray(asset_returns, dtype=float)
    factors = np.asarray(factor_returns, dtype=float)
    model_assets = assets if model_asset_returns is None else np.asarray(model_asset_returns, dtype=float)
    if assets.ndim != 2 or factors.ndim != 2 or assets.shape[0] != factors.shape[0]:
        raise ValueError("asset_returns and factor_returns must have matching samples")
    if model_assets.shape != assets.shape:
        raise ValueError("model_asset_returns must match asset_returns shape")
    if test_steps < 1 or window_length + test_steps >= assets.shape[0]:
        raise ValueError("window_length and test_steps do not fit the supplied data")
    current = np.full(assets.shape[1], 1.0 / assets.shape[1]) if initial_weights is None else np.asarray(initial_weights, dtype=float)
    if not np.isclose(current.sum(), 1.0):
        raise ValueError("initial_weights must sum to one")
    active_bands = make_period_bands(window_length) if bands is None else bands
    active_config = MPCConfig() if config is None else config
    active_trend_window = max(32, window_length // 2) if spectral_trend_window is None else spectral_trend_window
    if 2 * active_trend_window > window_length or active_trend_window < 32:
        raise ValueError("spectral_trend_window must lie between 32 and window_length // 2")

    decision_times = np.arange(window_length, window_length + test_steps)
    if spectral_path is None:
        spectral_path = forecast_spectral_paths(
            model_assets, factors, active_bands, active_config.horizon,
            window_length=window_length, decision_times=decision_times, trend_window=active_trend_window,
        )
    elif (
        not np.array_equal(spectral_path.decision_times, decision_times)
        or spectral_path.window_length != window_length
        or spectral_path.trend_window != active_trend_window
        or spectral_path.horizon != active_config.horizon
        or spectral_path.latest_betas.shape[1] != len(active_bands)
    ):
        raise ValueError("spectral_path does not match the decision times, window, trend window, horizon, or bands")

    controller = ParametricMPC(assets.shape[1], len(active_bands), factors.shape[1], active_config)
    weights_history = [current.copy()]
    trades, portfolio_returns, transaction_costs, target_errors = [], [], [], []
    expected_returns, forecast_paths = [], []
    planned_exposure_errors, planned_band_risk, statuses = [], [], []
    first_decision = window_length
    for step, t in enumerate(range(first_decision, first_decision + test_steps)):
        history = model_assets[t - window_length : t]
        latest_betas = spectral_path.latest_betas[step]
        forecast = spectral_path.forecast_at(step)
        beta_path, covariance_path = forecast.betas, forecast.asset_covariances
        if adaptive_risk_budget is None:
            target_path = target_exposure
        else:
            target_path = adaptive_target_path(target_exposure, covariance_path, adaptive_risk_budget)
        expected_path = (
            np.zeros((active_config.horizon, assets.shape[1]))
            if state_estimator is None
            else forecast_path(state_estimator, history, active_config.horizon)
        )
        solution = controller.solve(
            current,
            beta_path,
            covariance_path,
            target_path,
            expected_returns=expected_path,
            factor_covariances=forecast.factor_covariances,
            residual_covariances=forecast.residual_covariances,
        )
        post_trade = current + solution.first_trade
        gross_return = float(post_trade @ assets[t])
        cost = float(transaction_cost_rate * np.abs(solution.first_trade).sum())
        realized_return = gross_return - cost
        current = _drift_weights(post_trade, assets[t])
        trades.append(solution.first_trade)
        portfolio_returns.append(realized_return)
        transaction_costs.append(cost)
        target_errors.append(_exposure_error(post_trade, latest_betas, target_exposure))
        expected_returns.append(expected_path[0])
        forecast_paths.append(expected_path)
        planned_exposure_errors.append(
            [_exposure_error(weights, beta_path[plan_step], target_exposure) for plan_step, weights in enumerate(solution.planned_weights[1:])]
        )
        planned_band_risk.append(
            [[weights @ covariance @ weights for covariance in covariance_path[plan_step]]
             for plan_step, weights in enumerate(solution.planned_weights[1:])]
        )
        statuses.append(solution.status)
        weights_history.append(current.copy())

    return WalkForwardResult(
        weights=np.asarray(weights_history),
        trades=np.asarray(trades),
        portfolio_returns=np.asarray(portfolio_returns),
        transaction_costs=np.asarray(transaction_costs),
        target_errors=np.asarray(target_errors),
        expected_returns=np.asarray(expected_returns),
        forecast_paths=np.asarray(forecast_paths),
        planned_exposure_errors=np.asarray(planned_exposure_errors),
        planned_band_risk=np.asarray(planned_band_risk),
        solver_statuses=tuple(statuses),
    )


def run_stochastic_walk_forward(
    asset_returns: np.ndarray,
    factor_returns: np.ndarray,
    target_exposure: np.ndarray,
    *,
    model_asset_returns: np.ndarray | None = None,
    window_length: int = 256,
    test_steps: int = 40,
    scenario_count: int = 4,
    initial_weights: np.ndarray | None = None,
    horizon: int = 6,
    state_estimator: StateEstimator | None = None,
    seed: int = 17,
    transaction_cost_rate: float = 0.001,
) -> WalkForwardResult:
    """Run a causal scenario-tree controller with shared root trades."""

    assets = np.asarray(asset_returns, dtype=float)
    factors = np.asarray(factor_returns, dtype=float)
    model_assets = assets if model_asset_returns is None else np.asarray(model_asset_returns, dtype=float)
    if model_assets.shape != assets.shape:
        raise ValueError("model_asset_returns must match asset_returns shape")
    if test_steps < 1 or window_length + test_steps >= assets.shape[0]:
        raise ValueError("window_length and test_steps do not fit the supplied data")
    if scenario_count < 2 or horizon < 1:
        raise ValueError("scenario_count must be at least two and horizon must be positive")
    current = np.full(assets.shape[1], 1.0 / assets.shape[1]) if initial_weights is None else np.asarray(initial_weights, dtype=float)
    bands = make_period_bands(window_length)
    weights_history = [current.copy()]
    trades, returns, transaction_costs, target_errors = [], [], [], []
    expected_returns, forecast_paths = [], []
    planned_exposure_errors, planned_band_risk, statuses = [], [], []
    for t in range(window_length, window_length + test_steps):
        history = assets[t - window_length : t]
        model_history = model_assets[t - window_length : t]
        path = np.zeros((horizon, assets.shape[1])) if state_estimator is None else forecast_path(state_estimator, history, horizon)
        scenarios = bootstrap_scenarios(history, path, scenario_count=scenario_count, seed=seed + t)
        estimate = estimate_spectral_factor_model(model_history, factors[t - window_length : t], bands)
        solution = solve_stochastic_mpc(
            current,
            estimate.betas,
            estimate.asset_covariances,
            target_exposure,
            scenarios,
            np.full(scenario_count, 1.0 / scenario_count),
            expected_returns=scenarios,
            exposure_weight=40.0,
            risk_weights=np.array([2.0, 1.0, 4.0]),
            return_weight=0.05,
        )
        post_trade = current + solution.first_trade
        gross_return = float(post_trade @ assets[t])
        cost = float(transaction_cost_rate * np.abs(solution.first_trade).sum())
        realized_return = gross_return - cost
        current = _drift_weights(post_trade, assets[t])
        planned_weights = solution.planned_weights.mean(axis=0)
        trades.append(solution.first_trade)
        returns.append(realized_return)
        transaction_costs.append(cost)
        target_errors.append(_exposure_error(post_trade, estimate.betas, target_exposure))
        expected_returns.append(path[0])
        forecast_paths.append(path)
        planned_exposure_errors.append([_exposure_error(weight, estimate.betas, target_exposure) for weight in planned_weights[1:]])
        planned_band_risk.append([[weight @ covariance @ weight for covariance in estimate.asset_covariances] for weight in planned_weights[1:]])
        statuses.append(solution.status)
        weights_history.append(current.copy())
    return WalkForwardResult(
        weights=np.asarray(weights_history),
        trades=np.asarray(trades),
        portfolio_returns=np.asarray(returns),
        transaction_costs=np.asarray(transaction_costs),
        target_errors=np.asarray(target_errors),
        expected_returns=np.asarray(expected_returns),
        forecast_paths=np.asarray(forecast_paths),
        planned_exposure_errors=np.asarray(planned_exposure_errors),
        planned_band_risk=np.asarray(planned_band_risk),
        solver_statuses=tuple(statuses),
    )
