"""Run the complete synthetic comparison and create report inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .backtest import WalkForwardResult, run_stochastic_walk_forward, run_walk_forward
from .evaluation import band_risk, controller_diagnostics, forecast_diagnostics, realized_spectral_diagnostics
from .mpc import MPCConfig, attainable_target
from .spectral import estimate_spectral_factor_model, make_period_bands, stacked_exposure
from .state_estimators import AR1Estimator, KalmanLocalLevelEstimator, RollingMeanEstimator
from .synthetic import generate_synthetic_process, population_band_betas


def _hold_portfolio(
    asset_returns: np.ndarray,
    start: int,
    steps: int,
    weights: np.ndarray,
    *,
    rebalance_every: int | None = None,
    transaction_cost_rate: float = 0.0,
) -> WalkForwardResult:
    """Hold fixed weights. With ``rebalance_every = n``, trade back to them every ``n`` steps.

    A rebalance occurs before the return of each step ``s`` with ``s % n == 0`` and
    ``s > 0``. It costs ``transaction_cost_rate * ||u||_1``. Without rebalancing, the
    weights drift with returns.
    """

    if rebalance_every is not None and rebalance_every < 1:
        raise ValueError("rebalance_every must be positive")
    target = np.asarray(weights, dtype=float)
    current = target.copy()
    weights_history, returns, trades, costs = [current.copy()], [], [], []
    for step, asset_return in enumerate(asset_returns[start : start + steps]):
        trade = np.zeros_like(current)
        if rebalance_every is not None and step > 0 and step % rebalance_every == 0:
            trade = target - current
        cost = transaction_cost_rate * float(np.abs(trade).sum())
        post_trade = current + trade
        returns.append(float(post_trade @ asset_return) - cost)
        trades.append(trade)
        costs.append(cost)
        post = post_trade * (1.0 + asset_return)
        current = post / post.sum()
        weights_history.append(current.copy())
    trade_array = np.asarray(trades)
    return WalkForwardResult(
        weights=np.asarray(weights_history),
        trades=trade_array,
        portfolio_returns=np.asarray(returns),
        target_errors=np.full(steps, np.nan),
        expected_returns=np.zeros_like(trade_array),
        forecast_paths=np.zeros((steps, 1, current.size)),
        planned_exposure_errors=np.full((steps, 1), np.nan),
        planned_band_risk=np.full((steps, 1, 1), np.nan),
        transaction_costs=np.asarray(costs),
        solver_statuses=("benchmark",) * steps,
    )


def _performance(result: WalkForwardResult, risk_free: np.ndarray | None = None) -> dict[str, float]:
    """Return annualized performance metrics.

    The Sharpe ratio uses the mean excess return ``r - rf``. The synthetic
    returns are excess returns, so their default ``risk_free`` is zero.
    """

    returns = result.portfolio_returns
    rf = np.zeros_like(returns) if risk_free is None else np.asarray(risk_free, dtype=float)
    if rf.shape != returns.shape:
        raise ValueError("risk_free must have one value for each portfolio return")
    wealth = np.cumprod(1.0 + returns)
    drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
    volatility = float(np.sqrt(252.0) * returns.std(ddof=1))
    annual_return = float(252.0 * returns.mean())
    annual_excess_return = float(252.0 * (returns - rf).mean())
    return {
        "annual_return": annual_return,
        "annual_volatility": volatility,
        "sharpe": annual_excess_return / volatility if volatility > 0 else np.nan,
        "max_drawdown": float(drawdown.min()),
        "mean_turnover": float(np.abs(result.trades).sum(axis=1).mean()),
        "mean_transaction_cost": float(result.transaction_costs.mean()),
        "total_return": float(wealth[-1] - 1.0),
    }


def _oracle_allocation_path(
    active_betas: np.ndarray,
    target_exposure: np.ndarray,
    *,
    weight_upper: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Project each true active exposure target onto the feasible allocation set.

    The oracle sees the population band betas of the generator's active
    parameters. The controller does not see
    them. The oracle is an allocation benchmark, not a wealth-maximizing policy.
    """

    weights, gaps = [], []
    for betas in np.asarray(active_betas):
        allocation, gap = attainable_target(betas, target_exposure, weight_upper=weight_upper)
        weights.append(allocation)
        gaps.append(gap)
    return np.asarray(weights), np.asarray(gaps)


def _band_power(values: np.ndarray, window: int) -> np.ndarray:
    series = np.asarray(values)[-window:]
    dft = np.fft.fft(series - series.mean())
    powers = []
    for band in make_period_bands(window):
        indices = set(band.indices)
        indices.update((-k) % window for k in band.indices if 2 * k != window)
        powers.append(float(np.abs(dft[sorted(indices)]) @ np.abs(dft[sorted(indices)]) / window**2))
    return np.asarray(powers)


def run_robustness_suite(output_dir: str | Path = ".", seed: int = 17) -> pd.DataFrame:
    """Evaluate the causal deterministic controller across process families."""

    output = Path(output_dir)
    rows = []
    families = ("multiscale_ar", "regime_switching", "stochastic_volatility", "nonlinear_factor")
    for offset, family in enumerate(families):
        process = generate_synthetic_process(
            observations=800,
            seed=seed + offset,
            process_family=family,
            regime_change_at=500 if family == "regime_switching" else None,
        )
        window_length, test_steps = 256, 48
        equal_weights = np.full(process.asset_returns.shape[1], 1.0 / process.asset_returns.shape[1])
        estimate = estimate_spectral_factor_model(
            process.asset_returns[:window_length], process.factor_returns[:window_length], make_period_bands(window_length)
        )
        target = stacked_exposure(equal_weights, estimate.betas) * 0.9
        deterministic_result = run_walk_forward(
            process.asset_returns,
            process.factor_returns,
            target,
            window_length=window_length,
            test_steps=test_steps,
            initial_weights=equal_weights,
            config=MPCConfig(horizon=4, exposure_weight=40.0, risk_weights=np.array([2.0, 1.0, 4.0]), return_weight=0.05),
            state_estimator=AR1Estimator(),
        )
        stochastic_result = run_stochastic_walk_forward(
            process.asset_returns,
            process.factor_returns,
            target,
            window_length=window_length,
            test_steps=24,
            scenario_count=3,
            horizon=4,
            initial_weights=equal_weights,
            state_estimator=AR1Estimator(),
            seed=seed + 100 + offset,
        )
        for controller, result in (("deterministic", deterministic_result), ("stochastic", stochastic_result)):
            rows.append(
                {
                    "process_family": family,
                    "controller": controller,
                    "solver_failures": sum(not status.startswith("optimal") for status in result.solver_statuses),
                    "mean_exposure_error": float(np.mean(result.target_errors)),
                    "mean_turnover": float(np.mean(np.abs(result.trades).sum(axis=1))),
                    "mean_transaction_cost": float(result.transaction_costs.mean()),
                    "annualized_volatility": float(np.sqrt(252.0) * result.portfolio_returns.std(ddof=1)),
                    "regime_fraction": float(process.regime_states.mean()),
                }
            )
    suite = pd.DataFrame(rows)
    suite.to_csv(output / "robustness.csv", index=False)
    (output / "tables").mkdir(parents=True, exist_ok=True)
    suite.to_latex(output / "tables" / "robustness.tex", index=False, escape=True, float_format="%.6f")
    return suite


def run_experiment(
    output_dir: str | Path = ".",
    seed: int = 17,
    process_family: str = "regime_switching",
) -> pd.DataFrame:
    """Run baselines and MPC variants, then write report inputs."""

    output = Path(output_dir)
    figures = output / "figures"
    tables = output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    regime_change_at = 700
    process = generate_synthetic_process(
        observations=1100,
        seed=seed,
        process_family=process_family,
        regime_change_at=regime_change_at if process_family == "regime_switching" else None,
    )
    window, test_steps = 256, 160
    start = window
    bands = make_period_bands(window)
    estimate = estimate_spectral_factor_model(
        process.asset_returns[start - window : start], process.factor_returns[start - window : start], bands
    )
    target = np.array([0.70, 0.30, 0.55, 0.55, 0.30, 0.75])
    static_weights, target_gap = attainable_target(estimate.betas, target)
    equal_weights = np.full(process.asset_returns.shape[1], 1.0 / process.asset_returns.shape[1])
    true_band_betas = population_band_betas(
        process.parameters,
        process.active_betas[start : start + test_steps],
        tuple(band.indices for band in bands),
        window,
    )
    oracle_weights, oracle_target_gaps = _oracle_allocation_path(true_band_betas, target)

    controllers = {
        "Equal weight buy-hold": None,
        "Static attainable target": None,
        "One-step spectral MPC": MPCConfig(horizon=1, exposure_weight=40.0, risk_weights=np.array([2.0, 1.0, 4.0]), return_weight=0.05),
        "Six-step spectral MPC": MPCConfig(horizon=6, exposure_weight=40.0, risk_weights=np.array([2.0, 1.0, 4.0]), return_weight=0.05),
        "Six-step high-frequency penalty": MPCConfig(horizon=6, exposure_weight=40.0, risk_weights=np.array([2.0, 1.0, 8.0]), return_weight=0.05),
        # Decomposed risk: factor variance per band and factor, residual variance per band, in normalized units.
        "Six-step factor-risk MPC": MPCConfig(
            horizon=6, exposure_weight=40.0, risk_weights=np.zeros(3), return_weight=0.05,
            factor_risk_weights=np.array([[2.0, 2.0], [1.0, 1.0], [4.0, 4.0]]),
            residual_risk_weights=np.array([2.0, 1.0, 4.0]), normalize_risk=True,
        ),
        "Six-step adaptive-target MPC": None,
        "Six-step robust MPC": MPCConfig(horizon=6, exposure_weight=40.0, risk_weights=np.array([2.0, 1.0, 4.0]), return_weight=0.05, beta_uncertainty_radius=0.05, covariance_inflation=0.25),
        "Six-step stochastic MPC": None,
    }
    results: dict[str, WalkForwardResult] = {
        "Equal weight buy-hold": _hold_portfolio(process.asset_returns, start, test_steps, equal_weights),
        "Static attainable target": _hold_portfolio(process.asset_returns, start, test_steps, static_weights),
    }
    for name, config in list(controllers.items())[2:6]:
        results[name] = run_walk_forward(
            process.asset_returns,
            process.factor_returns,
            target,
            window_length=window,
            test_steps=test_steps,
            initial_weights=equal_weights,
            config=config,
            state_estimator=AR1Estimator(),
        )
    results["Six-step adaptive-target MPC"] = run_walk_forward(
        process.asset_returns,
        process.factor_returns,
        target,
        window_length=window,
        test_steps=test_steps,
        initial_weights=equal_weights,
        config=controllers["Six-step spectral MPC"],
        state_estimator=AR1Estimator(),
        adaptive_risk_budget=np.array([2.5e-5, 2.5e-5, 2.5e-5]),
    )
    results["Six-step robust MPC"] = run_walk_forward(
        process.asset_returns,
        process.factor_returns,
        target,
        window_length=window,
        test_steps=test_steps,
        initial_weights=equal_weights,
        config=controllers["Six-step robust MPC"],
        state_estimator=AR1Estimator(),
    )
    results["Six-step stochastic MPC"] = run_stochastic_walk_forward(
        process.asset_returns,
        process.factor_returns,
        target,
        window_length=window,
        test_steps=test_steps,
        initial_weights=equal_weights,
        horizon=6,
        scenario_count=4,
        state_estimator=AR1Estimator(),
        transaction_cost_rate=0.001,
        seed=seed,
    )

    oracle_rows = []
    for decision, weights in enumerate(oracle_weights):
        oracle_rows.append(
            {
                "decision": decision,
                "target_projection_gap": oracle_target_gaps[decision],
                **{f"oracle_weight_{asset}": value for asset, value in enumerate(weights)},
            }
        )
    pd.DataFrame(oracle_rows).to_csv(output / "oracle_allocations.csv", index=False)

    rows = []
    for name, result in results.items():
        row = {"strategy": name, **_performance(result)}
        post_trade_weights = result.weights[:-1] + result.trades
        row["mean_distance_to_oracle"] = float(np.mean(np.linalg.norm(post_trade_weights - oracle_weights, axis=1)))
        row["mean_true_exposure_error"] = float(
            np.mean([
                np.linalg.norm(stacked_exposure(weights, betas) - target)
                for weights, betas in zip(post_trade_weights, true_band_betas)
            ])
        )
        row["mean_exposure_error"] = float(np.nanmean(result.target_errors)) if np.isfinite(result.target_errors).any() else np.nan
        row["high_band_power_share"] = float(_band_power(result.portfolio_returns, 128)[-1] / np.sum(_band_power(result.portfolio_returns, 128)))
        output_diagnostics = realized_spectral_diagnostics(result.portfolio_returns, window_length=128)
        row["high_band_filtered_energy_share"] = float(output_diagnostics["filtered_energy_share"][-1])
        row["fft_filtered_shape_error"] = float(output_diagnostics["fft_filtered_shape_error"])
        if name in {"Equal weight buy-hold", "Static attainable target"}:
            row["mean_band_risk"] = float(np.mean(band_risk(result.weights[-1], estimate.asset_covariances)))
        else:
            row["mean_band_risk"] = float(np.mean(result.planned_band_risk[:, 0, :]))
        rows.append(row)
    performance = pd.DataFrame(rows).set_index("strategy")
    performance.to_csv(output / "performance.csv")
    oracle_comparison = performance[["mean_distance_to_oracle", "mean_true_exposure_error"]].copy()
    oracle_comparison.loc["Oracle allocation"] = [0.0, float(oracle_target_gaps.mean())]
    oracle_comparison.to_csv(output / "oracle_comparison.csv")
    oracle_comparison.to_latex(tables / "oracle_comparison.tex", escape=True, float_format="%.6f")
    spectral_rows = []
    for name, result in results.items():
        output_diagnostics = realized_spectral_diagnostics(result.portfolio_returns, window_length=128)
        for band, fft_share, filtered_share in zip(
            output_diagnostics["bands"], output_diagnostics["fft_power_share"], output_diagnostics["filtered_energy_share"]
        ):
            spectral_rows.append(
                {
                    "strategy": name,
                    "band": band,
                    "fft_power_share": float(fft_share),
                    "filtered_energy_share": float(filtered_share),
                }
            )
    spectral_table = pd.DataFrame(spectral_rows)
    spectral_table.to_csv(output / "spectral_outputs.csv", index=False)
    spectral_table.to_latex(tables / "spectral_outputs.tex", index=False, escape=True, float_format="%.6f")
    display = performance[["annual_return", "annual_volatility", "sharpe", "max_drawdown", "mean_turnover", "mean_transaction_cost", "high_band_power_share"]].copy()
    display.index = [
        {
            "Equal weight buy-hold": "1/N buy-hold",
            "Static attainable target": "Static target",
            "One-step spectral MPC": "1-step MPC",
            "Six-step spectral MPC": "6-step MPC",
            "Six-step high-frequency penalty": "6-step high-band",
            "Six-step factor-risk MPC": "6-step factor-risk",
            "Six-step adaptive-target MPC": "6-step adaptive",
            "Six-step robust MPC": "6-step robust",
            "Six-step stochastic MPC": "6-step stochastic",
        }[name]
        for name in performance.index
    ]
    display.columns = ["Return", "Volatility", "Sharpe", "Max DD", "Turnover", "Mean cost", "High-band power"]
    display.to_latex(tables / "performance.tex", escape=True, float_format="%.4f")

    factor_estimators = {
        "Rolling mean": RollingMeanEstimator(window=32),
        "AR(1)": AR1Estimator(),
        "Local-level Kalman": KalmanLocalLevelEstimator(),
    }
    forecast_rows = []
    for name, estimator in factor_estimators.items():
        diagnostics = forecast_diagnostics(estimator, process.factor_returns, start=128, horizon=6)
        for horizon, mse in enumerate(diagnostics["mse_by_horizon"], start=1):
            forecast_rows.append({"estimator": name, "horizon": horizon, "mse": float(mse), "rmse": float(np.sqrt(mse))})
    forecast_table = pd.DataFrame(forecast_rows)
    forecast_table.to_csv(output / "forecast_errors.csv", index=False)
    forecast_table.pivot(index="horizon", columns="estimator", values="rmse").to_latex(tables / "forecast_errors.tex", float_format="%.6f")

    mpc_result = results["Six-step spectral MPC"]
    horizon_errors = pd.DataFrame({f"horizon_{i + 1}": mpc_result.planned_exposure_errors[:, i] for i in range(6)})
    horizon_errors.to_csv(output / "controller_horizon_errors.csv", index=False)
    horizon_errors.mean().to_frame("mean_error").to_latex(tables / "controller_horizon_errors.tex", escape=True, float_format="%.6f")

    plt.figure(figsize=(7, 3.8))
    for name, result in results.items():
        plt.plot(np.cumprod(1 + result.portfolio_returns), label=name)
    plt.xlabel("Test decision")
    plt.ylabel("Wealth, initial value 1")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(figures / "wealth.pdf")
    plt.close()

    plt.figure(figsize=(7, 3.8))
    for name, estimator in factor_estimators.items():
        values = forecast_diagnostics(estimator, process.factor_returns, start=128, horizon=6)["rmse_by_horizon"]
        plt.plot(np.arange(1, 7), values, marker="o", label=name)
    plt.xlabel("Forecast horizon")
    plt.ylabel("Factor-return RMSE")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(figures / "forecast_errors.pdf")
    plt.close()

    plt.figure(figsize=(7, 3.8))
    for name in ("One-step spectral MPC", "Six-step spectral MPC", "Six-step high-frequency penalty", "Six-step factor-risk MPC", "Six-step adaptive-target MPC", "Six-step robust MPC", "Six-step stochastic MPC"):
        errors = results[name].planned_exposure_errors.mean(axis=0)
        plt.plot(np.arange(1, errors.size + 1), errors, marker="o", label=name)
    plt.xlabel("Planned MPC step")
    plt.ylabel("Exposure tracking error")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(figures / "horizon_exposure_error.pdf")
    plt.close()

    robustness = run_robustness_suite(output, seed)
    pd.DataFrame({"target_projection_gap": [target_gap], "test_steps": [test_steps], "window_length": [window], "transaction_cost_rate": [0.001], "regime_change_at": [regime_change_at if process_family == "regime_switching" else None], "process_family": [process_family], "robustness_solver_failures": [int(robustness["solver_failures"].sum())]}).to_csv(output / "experiment_metadata.csv", index=False)
    return performance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--process-family", choices=("multiscale_ar", "regime_switching", "stochastic_volatility", "nonlinear_factor"), default="regime_switching")
    args = parser.parse_args()
    print(run_experiment(args.output_dir, args.seed, args.process_family).to_string())


if __name__ == "__main__":
    main()
