"""Multi-seed calibration and controller validation study."""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import run_stochastic_walk_forward, run_walk_forward
from .evaluation import realized_spectral_diagnostics
from .mpc import MPCConfig, solve_mpc
from .spectral import estimate_spectral_factor_model, forecast_spectral_path, make_period_bands, stacked_exposure
from .state_estimators import AR1Estimator
from .stochastic_mpc import bootstrap_scenarios, solve_stochastic_mpc
from .synthetic import generate_synthetic_process, population_band_betas
from .targets import adaptive_target_path


FAMILIES = ("multiscale_ar", "regime_switching", "stochastic_volatility", "nonlinear_factor")


def _relative_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(estimate - truth) / max(np.linalg.norm(truth), 1e-12))


def _population_betas(process, window: int) -> np.ndarray:
    """Return the band betas that the DFT estimator targets for the base parameters."""

    bands = make_period_bands(window)
    return population_band_betas(process.parameters, process.true_betas, tuple(band.indices for band in bands), window)


def _regime_detection_delay(process, window: int = 256) -> float:
    """Return the first causal delay with acceptable high-band beta error."""

    if process.process_family != "regime_switching":
        return np.nan
    change = 480
    bands = make_period_bands(window)
    target = population_band_betas(
        process.parameters,
        process.active_betas[min(change + 64, process.active_betas.shape[0] - 1)],
        tuple(band.indices for band in bands),
        window,
    )[2]
    for delay in range(0, 257, 32):
        end = change + delay
        if end < window or end > process.asset_returns.shape[0]:
            continue
        estimate = estimate_spectral_factor_model(
            process.asset_returns[end - window : end], process.factor_returns[end - window : end], bands
        )
        error = _relative_error(estimate.betas[2], target)
        if error < 0.75:
            return float(delay)
    return np.nan


def _controller_row(family: str, seed: int, controller: str, result, process) -> dict[str, float | int | str]:
    output = realized_spectral_diagnostics(
        result.portfolio_returns,
        window_length=min(128, result.portfolio_returns.size),
    )
    return {
        "family": family,
        "seed": seed,
        "controller": controller,
        "solver_failures": sum(not status.startswith("optimal") for status in result.solver_statuses),
        "exposure_error": float(np.mean(result.target_errors)),
        "turnover": float(np.mean(np.abs(result.trades).sum(axis=1))),
        "transaction_cost": float(result.transaction_costs.mean()),
        "annualized_return": float(252.0 * result.portfolio_returns.mean()),
        "annualized_volatility": float(np.sqrt(252.0) * result.portfolio_returns.std(ddof=1)),
        "high_band_fft_share": float(output["fft_power_share"][-1]),
        "high_band_filtered_share": float(output["filtered_energy_share"][-1]),
        "band_risk_error": float(getattr(result, "band_risk_error", np.nan)),
        "constraint_violations": int(getattr(result, "constraint_violations", 0)),
        "regime_fraction": float(process.regime_states.mean()),
        "regime_detection_delay": float(getattr(result, "regime_detection_delay", np.nan)),
    }


def run_calibration(output_dir: str | Path = ".", seed_count: int = 20, seed_start: int = 100) -> pd.DataFrame:
    """Calibrate spectral estimates with at least twenty seeds per family."""

    if seed_count < 20:
        raise ValueError("seed_count must be at least 20")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for family_index, family in enumerate(FAMILIES):
        for seed in range(seed_start + family_index * seed_count, seed_start + (family_index + 1) * seed_count):
            process = generate_synthetic_process(
                observations=720,
                seed=seed,
                process_family=family,
                regime_change_at=480 if family == "regime_switching" else None,
            )
            window = 256
            estimate = estimate_spectral_factor_model(process.asset_returns[:window], process.factor_returns[:window], make_period_bands(window))
            rows.append(
                {
                    "family": family,
                    "seed": seed,
                    "beta_relative_error": _relative_error(estimate.betas, _population_betas(process, window)),
                    "covariance_relative_error": _relative_error(estimate.asset_covariances.sum(axis=0), process.true_asset_covariances),
                    "regime_fraction": float(process.regime_states.mean()),
                    "regime_detection_delay": _regime_detection_delay(process),
                }
            )
    raw = pd.DataFrame(rows)
    summary = raw.groupby("family").agg(["mean", "std", "count"])
    for column in ("beta_relative_error", "covariance_relative_error", "regime_fraction", "regime_detection_delay"):
        summary[(column, "ci95")] = 1.96 * summary[(column, "std")] / np.sqrt(summary[(column, "count")])
    raw.to_csv(output / "calibration_raw.csv", index=False)
    summary.to_csv(output / "calibration_summary.csv")
    (output / "tables").mkdir(parents=True, exist_ok=True)
    summary.to_latex(output / "tables" / "calibration_summary.tex", escape=True, float_format="%.6f")
    return summary


def run_validation(output_dir: str | Path = ".", seed_count: int = 20, seed_start: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the multi-seed study and write raw and aggregate results."""

    if seed_count < 20:
        raise ValueError("seed_count must be at least 20")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict[str, float | int | str]] = []
    config = MPCConfig(horizon=4, exposure_weight=40.0, risk_weights=np.array([2.0, 1.0, 4.0]), return_weight=0.05)
    for family_index, family in enumerate(FAMILIES):
        for seed in range(seed_start + family_index * seed_count, seed_start + (family_index + 1) * seed_count):
            process = generate_synthetic_process(
                observations=720,
                seed=seed,
                process_family=family,
                regime_change_at=480 if family == "regime_switching" else None,
            )
            window = 256
            bands = make_period_bands(window)
            estimate = estimate_spectral_factor_model(process.asset_returns[:window], process.factor_returns[:window], bands)
            equal_weights = np.full(6, 1.0 / 6.0)
            target = stacked_exposure(equal_weights, estimate.betas) * 0.9
            raw_rows.append({
                "family": family,
                "seed": seed,
                "controller": "calibration",
                "beta_relative_error": _relative_error(estimate.betas, _population_betas(process, window)),
                "covariance_relative_error": _relative_error(estimate.asset_covariances.sum(axis=0), process.true_asset_covariances),
                "regime_fraction": float(process.regime_states.mean()),
                "solver_failures": 0,
            })
            history_assets = process.asset_returns[:window]
            history_factors = process.factor_returns[:window]
            forecast = forecast_spectral_path(history_assets, history_factors, bands, config.horizon)
            beta_path, covariance_path = forecast.betas, forecast.asset_covariances
            expected_path = AR1Estimator().forecast_path(history_assets, config.horizon)
            evaluation_returns = process.asset_returns[window : window + 128]

            def held_result(trade: np.ndarray, controller: str, status: str, model_betas: np.ndarray) -> None:
                post_trade = equal_weights + trade
                returns = evaluation_returns @ post_trade
                returns = np.asarray(returns, dtype=float)
                costs = np.zeros(returns.size)
                costs[0] = 0.001 * np.abs(trade).sum()
                band_risk = np.asarray([post_trade @ covariance @ post_trade for covariance in covariance_path[0]])
                risk_error = float(np.linalg.norm(band_risk - 2.5e-5) / max(np.linalg.norm(np.full(3, 2.5e-5)), 1e-12))
                violations = int(np.abs(trade).sum() > 0.12 + 1e-6 or np.any(post_trade < -1e-6) or np.any(post_trade > 0.45 + 1e-6))
                raw_rows.append(_controller_row(
                    family,
                    seed,
                    controller,
                    SimpleNamespace(
                        portfolio_returns=returns - costs,
                        target_errors=np.array([np.linalg.norm(stacked_exposure(post_trade, model_betas) - target)]),
                        trades=np.vstack([trade, np.zeros((returns.size - 1, trade.size))]),
                        transaction_costs=costs,
                        solver_statuses=(status,),
                        band_risk_error=risk_error,
                        constraint_violations=violations,
                        regime_detection_delay=_regime_detection_delay(process),
                    ),
                    process,
                ))

            deterministic = solve_mpc(equal_weights, beta_path, covariance_path, target, expected_returns=expected_path, config=config)
            held_result(deterministic.first_trade, "deterministic", deterministic.status, beta_path[0])
            adaptive = solve_mpc(
                equal_weights,
                beta_path,
                covariance_path,
                adaptive_target_path(target, covariance_path, np.array([2.5e-5, 2.5e-5, 2.5e-5])),
                expected_returns=expected_path,
                config=config,
            )
            held_result(adaptive.first_trade, "adaptive", adaptive.status, beta_path[0])
            robust = solve_mpc(
                equal_weights,
                beta_path,
                covariance_path,
                target,
                expected_returns=expected_path,
                config=MPCConfig(**{**config.__dict__, "beta_uncertainty_radius": 0.05, "covariance_inflation": 0.25}),
            )
            held_result(robust.first_trade, "robust", robust.status, beta_path[0])
            scenarios = bootstrap_scenarios(history_assets, expected_path, scenario_count=3, seed=seed)
            stochastic = solve_stochastic_mpc(
                equal_weights,
                estimate.betas,
                estimate.asset_covariances,
                target,
                scenarios,
                np.full(3, 1.0 / 3.0),
                expected_returns=scenarios,
                exposure_weight=40.0,
                risk_weights=np.array([2.0, 1.0, 4.0]),
                return_weight=0.05,
            )
            held_result(stochastic.first_trade, "stochastic", stochastic.status, estimate.betas)
    raw = pd.DataFrame(raw_rows)
    numeric = [column for column in raw.columns if column not in {"family", "controller"} and column != "seed"]
    grouped = raw.groupby(["family", "controller"])[numeric].agg(["mean", "std"])
    count = raw.groupby(["family", "controller"]).size().rename("sample_count")
    summary = grouped.copy()
    sample_count = count.reindex(summary.index).astype(float)
    summary[("sample_count", "value")] = sample_count
    for column in numeric:
        summary[(column, "ci95")] = 1.96 * summary[(column, "std")] / np.sqrt(sample_count)
    raw.to_csv(output / "validation_raw.csv", index=False)
    summary.to_csv(output / "validation_summary.csv")
    (output / "tables").mkdir(parents=True, exist_ok=True)
    summary.reset_index().to_latex(output / "tables" / "validation_summary.tex", index=False, escape=True, float_format="%.6f")
    return raw, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    if args.calibration_only:
        run_calibration(args.output_dir, args.seed_count, args.seed_start)
    else:
        run_validation(args.output_dir, args.seed_count, args.seed_start)


if __name__ == "__main__":
    main()
