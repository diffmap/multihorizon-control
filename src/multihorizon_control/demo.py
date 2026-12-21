"""Run the synthetic spectral MPC demonstration."""

from __future__ import annotations

import numpy as np

from .backtest import run_walk_forward
from .evaluation import band_risk, controller_diagnostics, exposure_error
from .mpc import MPCConfig, attainable_target
from .spectral import estimate_spectral_factor_model, make_period_bands
from .state_estimators import AR1Estimator, KalmanLocalLevelEstimator, RollingMeanEstimator, horizon_mse, one_step_mse
from .synthetic import generate_synthetic_process


def run_demo(seed: int = 7) -> dict[str, float]:
    """Compare causal walk-forward MPC with its attainable synthetic target."""

    process = generate_synthetic_process(observations=900, seed=seed)
    window = 512
    bands = make_period_bands(window)
    estimate = estimate_spectral_factor_model(
        process.asset_returns[-window:], process.factor_returns[-window:], bands
    )
    target = np.array([0.70, 0.30, 0.55, 0.55, 0.30, 0.75])
    oracle_weights, target_gap = attainable_target(estimate.betas, target)
    initial_weights = np.full(process.asset_returns.shape[1], 1 / process.asset_returns.shape[1])
    result = run_walk_forward(
        process.asset_returns,
        process.factor_returns,
        target,
        window_length=window,
        test_steps=80,
        initial_weights=initial_weights,
        config=MPCConfig(
            horizon=6,
            exposure_weight=40.0,
            risk_weights=np.array([2.0, 1.0, 4.0]),
            return_weight=0.05,
        ),
        state_estimator=AR1Estimator(),
    )
    final_weights = result.weights[-1]
    estimator_errors = {
        "rolling_mean_mse": one_step_mse(RollingMeanEstimator(window=32), process.factor_returns, 128),
        "ar1_mse": one_step_mse(AR1Estimator(), process.factor_returns, 128),
        "kalman_mse": one_step_mse(KalmanLocalLevelEstimator(), process.factor_returns, 128),
    }
    horizon_errors = horizon_mse(AR1Estimator(), process.factor_returns, 128, 6)
    diagnostics = controller_diagnostics(result)
    return {
        "target_projection_gap": target_gap,
        "initial_exposure_error": exposure_error(initial_weights, estimate.betas, target),
        "controller_exposure_error": float(result.target_errors.mean()),
        "oracle_exposure_error": exposure_error(oracle_weights, estimate.betas, target),
        "controller_turnover": float(np.abs(result.trades).sum(axis=1).mean()),
        "controller_total_band_risk": float(band_risk(final_weights, estimate.asset_covariances).sum()),
        "oracle_total_band_risk": float(band_risk(oracle_weights, estimate.asset_covariances).sum()),
        "mean_realized_return": float(result.portfolio_returns.mean()),
        "solver_failures": float(sum(status != "optimal" for status in result.solver_statuses)),
        "mean_planned_horizon_exposure_error": diagnostics["mean_planned_exposure_error"],
        "terminal_planned_horizon_exposure_error": diagnostics["terminal_planned_exposure_error"],
        "ar1_terminal_forecast_mse": float(horizon_errors[-1]),
        **estimator_errors,
    }


if __name__ == "__main__":
    for name, value in run_demo().items():
        print(f"{name}: {value:.8f}")
