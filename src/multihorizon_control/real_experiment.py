"""Run the causal real-data comparison for the spectral MPC controller."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .backtest import WalkForwardResult, run_walk_forward
from .evaluation import realized_spectral_diagnostics
from .experiment import _hold_portfolio, _performance
from utils.horizon_plots import plot_horizon_densities
from .mpc import MPCConfig
from .real_data import CASH_TICKER, load_real_market_data
from .spectral import estimate_spectral_factor_model, forecast_spectral_paths, make_period_bands, stacked_exposure
from .state_estimators import AR1Estimator


HORIZONS = (1, 5, 21, 63, 126, 252)
LONG_HORIZON_WEIGHTS = (5.0, 20.0, 80.0)


def _long_horizon_name(weight: float) -> str:
    return f"Long-horizon MPC, low-band weight {weight:g}"


SHORT_LABELS = {
    "60/40 buy-and-hold": "60/40 hold",
    "60/40 monthly rebalanced": "60/40 monthly",
    "Mean-variance MPC": "MV",
    "Spectral MPC": "Spectral",
    "Robust spectral MPC": "Robust",
    "Factor-risk spectral MPC": "Factor risk",
    **{_long_horizon_name(weight): f"LH {weight:g}" for weight in LONG_HORIZON_WEIGHTS},
}
# The horizon figures show these strategies. The others are almost equal to Spectral MPC.
HORIZON_FIGURE_STRATEGIES = (
    "60/40 buy-and-hold",
    "60/40 monthly rebalanced",
    "Spectral MPC",
    *(_long_horizon_name(weight) for weight in LONG_HORIZON_WEIGHTS),
)


def _benchmark_vector(columns: tuple[str, ...], weights: pd.Series) -> np.ndarray:
    return weights.reindex(columns, fill_value=0.0).to_numpy(dtype=float)


def _rolling_spectral_path(values: np.ndarray, dates: pd.DatetimeIndex, window_length: int = 128) -> pd.DataFrame:
    """Compute rolling FFT and causal-filter spectral shares over the portfolio life."""

    rows = []
    values = np.asarray(values, dtype=float)
    for end in range(window_length, values.size + 1):
        diagnostics = realized_spectral_diagnostics(values[:end], window_length=window_length)
        for band, fft_share, filtered_share in zip(
            diagnostics["bands"],
            diagnostics["fft_power_share"],
            diagnostics["filtered_energy_share"],
        ):
            rows.append(
                {
                    "date": dates[end - 1].date().isoformat(),
                    "band": band,
                    "fft_power_share": float(fft_share),
                    "filtered_energy_share": float(filtered_share),
                }
            )
    return pd.DataFrame(rows)


def _forward_return_path(
    values: np.ndarray,
    dates: pd.DatetimeIndex,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Compute the realized forward compounded return over ``h`` days from each date.

    The windows overlap, so a sample of ``n`` daily returns gives about ``n / h``
    independent ``h``-day returns.
    """

    values = np.asarray(values, dtype=float)
    wealth = np.concatenate([[1.0], np.cumprod(1.0 + values)])
    frames = []
    for horizon in horizons:
        starts = np.arange(0, values.size - horizon + 1)
        frames.append(
            pd.DataFrame(
                {
                    "date": [dates[start].date().isoformat() for start in starts],
                    "horizon_days": horizon,
                    "forward_return": wealth[starts + horizon] / wealth[starts] - 1.0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _write_weight_outputs(
    output: Path,
    results: dict[str, WalkForwardResult],
    columns: tuple[str, ...],
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Write the post-trade weights of each strategy and a stacked-area figure.

    The post-trade weight on a date is the allocation that earns that date's return.
    """

    frames = []
    for name, result in results.items():
        post_trade = result.weights[:-1] + result.trades
        frame = pd.DataFrame(post_trade, index=dates, columns=list(columns))
        frames.append(frame.assign(strategy=name).rename_axis("date").reset_index())
    weights = pd.concat(frames, ignore_index=True)
    weights.assign(date=weights["date"].dt.date.astype(str)).to_csv(output / "real_weights.csv", index=False)

    shown = [
        name for name in results
        if not name.startswith("60/40") and name not in ("Robust spectral MPC", "Factor-risk spectral MPC")
    ]
    fig, axes = plt.subplots(len(shown), 1, figsize=(8, 2.2 * len(shown)), sharex=True)
    for axis, name in zip(np.atleast_1d(axes), shown):
        frame = weights[weights["strategy"] == name]
        axis.stackplot(frame["date"], *[frame[column].clip(lower=0.0) for column in columns], labels=columns, alpha=0.85)
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel("Weight")
        axis.set_title(name, fontsize=9)
        axis.grid(alpha=0.25)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=len(columns), loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "figures" / "real_weights.pdf")
    plt.close(fig)
    return weights


def _write_real_figures(
    output: Path,
    results: dict[str, WalkForwardResult],
    spectral_path: pd.DataFrame,
    exposure_path: pd.DataFrame,
    horizon_path: pd.DataFrame,
) -> None:
    """Write time-series figures for wealth, spectral shares, and exposures."""

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    palette = (
        "#1b4f72", "#5d6d7e", "#7d3c98", "#b03a2e", "#148f77", "#b9770e",
        "#f5b041", "#e67e22", "#a04000",
    )
    if len(results) > len(palette):
        raise ValueError(f"the figures support at most {len(palette)} strategies")
    colors = dict(zip(results, palette))

    dates = pd.to_datetime(sorted(exposure_path["date"].unique()))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    wealth_paths = {}
    for name, result in results.items():
        wealth = np.cumprod(1.0 + result.portfolio_returns)
        wealth_paths[name] = wealth
        ax.plot(dates, wealth, label=name, color=colors[name], linewidth=1.4)
    wealth_values = np.concatenate(list(wealth_paths.values()))
    wealth_low, wealth_high = float(wealth_values.min()), float(wealth_values.max())
    wealth_margin = max((wealth_high - wealth_low) * 0.15, 0.005)
    ax.set_ylim(wealth_low - wealth_margin, wealth_high + wealth_margin)
    ax.set_xlabel("Rebalance date")
    ax.set_ylabel("Wealth, initial value 1")
    ax.set_title("Real-data portfolio wealth")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "real_wealth.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(8, 7.2), sharex=True)
    for axis, band in zip(axes, ("low", "medium", "high")):
        band_values = spectral_path.loc[spectral_path["band"] == band, "fft_power_share"]
        band_low, band_high = float(band_values.min()), float(band_values.max())
        band_margin = max((band_high - band_low) * 0.20, 0.002)
        for name in results:
            series = spectral_path[(spectral_path["strategy"] == name) & (spectral_path["band"] == band)]
            axis.plot(pd.to_datetime(series["date"]), series["fft_power_share"], label=name, color=colors[name], linewidth=1.8)
        axis.set_ylabel(f"{band.title()} share")
        axis.set_ylim(max(0.0, band_low - band_margin), min(1.0, band_high + band_margin))
        axis.grid(alpha=0.25)
    axes[0].set_title("Rolling portfolio return power by frequency band")
    axes[-1].set_xlabel("Rebalance date")
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "real_spectral_lifetime.pdf")
    plt.close(fig)

    exposure_plot = exposure_path.assign(date=pd.to_datetime(exposure_path["date"]))
    exposure_plot["absolute_error"] = exposure_plot["error"].abs()
    grouped = exposure_plot.groupby(["strategy", "date", "band"], as_index=False)["absolute_error"].mean()
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.2), sharex=True)
    for axis, band in zip(axes, ("low", "medium", "high")):
        for name in results:
            series = grouped[(grouped["strategy"] == name) & (grouped["band"] == band)]
            axis.plot(series["date"], series["absolute_error"], label=name, color=colors[name], linewidth=1.8)
        axis.set_ylabel(f"{band.title()} error")
        axis.grid(alpha=0.25)
    axes[0].set_title("Estimated factor-exposure error over portfolio life")
    axes[-1].set_xlabel("Rebalance date")
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "real_exposure_lifetime.pdf")
    plt.close(fig)

    labels = [name for name in HORIZON_FIGURE_STRATEGIES if name in results]
    horizons = sorted(horizon_path["horizon_days"].unique())
    plot_horizon_densities(
        {
            horizon: horizon_path[horizon_path["horizon_days"] == horizon].pivot(
                index="date", columns="strategy", values="forward_return"
            )
            for horizon in horizons
        },
        labels,
        colors,
        figures / "real_horizon_return_distributions.pdf",
        title="Densities of overlapping h-day compounded returns",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name in labels:
        subset = horizon_path[horizon_path["strategy"] == name]
        log_volatility = np.log1p(subset["forward_return"]).groupby(subset["horizon_days"]).std()
        volatility = log_volatility * np.sqrt(252.0 / log_volatility.index.to_numpy())
        axes[0].plot(volatility.index, 100 * volatility.to_numpy(), marker="o", color=colors[name],
                     label=SHORT_LABELS.get(name, name))
        axes[1].plot(volatility.index, volatility.to_numpy() / volatility.iloc[0], marker="o", color=colors[name])
    axes[0].set_ylabel("Annualized volatility (percent)")
    axes[0].set_title("Volatility of h-day log returns, scaled by sqrt(252 / h)", fontsize=9)
    axes[1].set_ylabel("Ratio to 1-day volatility")
    axes[1].set_title("Shape: annualized h-day volatility / 1-day volatility", fontsize=9)
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xticks(horizons, [str(h) for h in horizons])
        axis.set_xlabel("Horizon h (trading days)")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "real_horizon_volatility.pdf")
    plt.close(fig)


def _run_real_comparison(
    *,
    output_dir: str | Path,
    start: str,
    end: str | None,
    test_steps: int,
    window_length: int,
) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = load_real_market_data(start=start, end=end, cache_dir=output / "data" / "real_cache")
    total_returns = data.total_asset_returns.to_numpy(dtype=float)
    excess_returns = data.excess_asset_returns.to_numpy(dtype=float)
    factor_returns = data.factor_returns.to_numpy(dtype=float)
    columns = tuple(data.total_asset_returns.columns)
    initial_weights = _benchmark_vector(columns, data.benchmark_weights)
    available_steps = total_returns.shape[0] - window_length - 1
    test_steps = available_steps if test_steps <= 0 else min(test_steps, available_steps)
    if test_steps < 1:
        raise ValueError("the real-data sample does not contain one test step")

    bands = make_period_bands(window_length)
    initial_estimate = estimate_spectral_factor_model(
        excess_returns[:window_length], factor_returns[:window_length], bands
    )
    target_exposure = stacked_exposure(initial_weights, initial_estimate.betas)
    factor_names = tuple(data.factor_returns.columns)
    # One normalized weight per band and factor; low-frequency equity and rate risk cost four times more.
    factor_risk_weights = np.ones((len(bands), len(factor_names)))
    for name in ("Mkt-RF", "RATES"):
        if name in factor_names:
            factor_risk_weights[0, factor_names.index(name)] = 4.0
    # Risky assets keep the 60 percent cap. Cash can hold the full portfolio.
    weight_upper = np.where(np.asarray(columns) == CASH_TICKER, 1.0, 0.60)
    configs = {
        "Mean-variance MPC": MPCConfig(
            horizon=6,
            exposure_weight=0.0,
            risk_weights=np.ones(len(bands)),
            return_weight=0.05,
            weight_upper=weight_upper,
            normalize_risk=True,
        ),
        "Spectral MPC": MPCConfig(
            horizon=6,
            exposure_weight=40.0,
            risk_weights=np.array([2.0, 1.0, 4.0]),
            return_weight=0.05,
            weight_upper=weight_upper,
        ),
        "Robust spectral MPC": MPCConfig(
            horizon=6,
            exposure_weight=40.0,
            risk_weights=np.array([2.0, 1.0, 4.0]),
            return_weight=0.05,
            weight_upper=weight_upper,
            beta_uncertainty_radius=0.05,
            covariance_inflation=0.25,
        ),
        "Factor-risk spectral MPC": MPCConfig(
            horizon=6,
            exposure_weight=40.0,
            risk_weights=np.zeros(len(bands)),
            return_weight=0.05,
            weight_upper=weight_upper,
            factor_risk_weights=factor_risk_weights,
            residual_risk_weights=np.ones(len(bands)),
            normalize_risk=True,
        ),
    }
    # Long-horizon risk: track the high-band exposure fully and the medium band partly, release the
    # low-band target, and penalize normalized low-band factor and residual risk with weight L.
    band_exposure_weights = np.repeat(np.array([[0.0], [0.25], [1.0]]), len(factor_names), axis=1)
    for low_band_weight in LONG_HORIZON_WEIGHTS:
        low_band_risk = np.zeros((len(bands), len(factor_names)))
        low_band_risk[0] = low_band_weight
        configs[_long_horizon_name(low_band_weight)] = MPCConfig(
            horizon=6,
            exposure_weight=40.0,
            exposure_weights=band_exposure_weights,
            risk_weights=np.zeros(len(bands)),
            return_weight=0.05,
            weight_upper=weight_upper,
            factor_risk_weights=low_band_risk,
            residual_risk_weights=np.array([low_band_weight, 0.0, 0.0]),
            normalize_risk=True,
        )
    results: dict[str, WalkForwardResult] = {
        "60/40 buy-and-hold": _hold_portfolio(total_returns, window_length, test_steps, initial_weights),
        "60/40 monthly rebalanced": _hold_portfolio(
            total_returns, window_length, test_steps, initial_weights,
            rebalance_every=21, transaction_cost_rate=0.001,
        ),
    }
    horizons = {config.horizon for config in configs.values()}
    if len(horizons) != 1:
        raise ValueError("all controllers must share one horizon to share the spectral path")
    # The forecasts depend only on the data, so all controllers share one batch computation.
    spectral_path = forecast_spectral_paths(
        excess_returns, factor_returns, bands, horizons.pop(),
        window_length=window_length, decision_times=np.arange(window_length, window_length + test_steps),
    )
    for name, config in configs.items():
        results[name] = run_walk_forward(
            total_returns,
            factor_returns,
            target_exposure,
            model_asset_returns=excess_returns,
            window_length=window_length,
            test_steps=test_steps,
            initial_weights=initial_weights,
            config=config,
            state_estimator=AR1Estimator(),
            spectral_path=spectral_path,
        )

    test_risk_free = data.risk_free.to_numpy(dtype=float)[window_length : window_length + test_steps]
    rows = []
    for name, result in results.items():
        row = {"strategy": name, **_performance(result, test_risk_free)}
        row["solver_failures"] = 0 if name.startswith("60/40") else sum(
            not status.startswith("optimal") for status in result.solver_statuses
        )
        row["mean_exposure_error"] = float(np.nanmean(result.target_errors)) if np.isfinite(result.target_errors).any() else np.nan
        row["sample_start"] = str(data.total_asset_returns.index[window_length].date())
        row["sample_end"] = str(data.total_asset_returns.index[window_length + test_steps - 1].date())
        rows.append(row)
    performance = pd.DataFrame(rows).set_index("strategy")
    performance.to_csv(output / "real_performance.csv")
    (output / "tables").mkdir(parents=True, exist_ok=True)
    display = performance[
        [
            "annual_return",
            "annual_volatility",
            "sharpe",
            "max_drawdown",
            "mean_turnover",
            "mean_exposure_error",
            "solver_failures",
        ]
    ].copy()
    display.index = [name.replace("60/40", "60--40") for name in display.index]
    display.columns = ["Return", "Volatility", "Sharpe", "Max DD", "Turnover", "Exposure error", "Failures"]
    display.to_latex(output / "tables" / "real_performance.tex", escape=True, float_format="%.4f")

    spectral_rows = []
    lifetime_spectral_rows = []
    horizon_rows = []
    band_names = tuple(band.name for band in bands)
    test_dates = data.total_asset_returns.index[window_length : window_length + test_steps]
    # The model exposure of each strategy uses the full-window betas at each date: (dates, bands, factors, assets).
    latest_betas = spectral_path.latest_betas
    target = target_exposure.reshape(len(bands), len(factor_names))
    n_dates, n_bands, n_factors = len(test_dates), len(bands), len(factor_names)
    exposure_frames = []
    for name, result in results.items():
        post_trade = result.weights[:-1] + result.trades
        exposures = np.einsum("dkfa,da->dkf", latest_betas, post_trade)
        exposure_frames.append(
            pd.DataFrame(
                {
                    "strategy": name,
                    "date": np.repeat([timestamp.date().isoformat() for timestamp in test_dates], n_bands * n_factors),
                    "band": np.tile(np.repeat(band_names, n_factors), n_dates),
                    "factor": np.tile(factor_names, n_dates * n_bands),
                    "exposure": exposures.ravel(),
                    "target": np.tile(target.ravel(), n_dates),
                    "error": (exposures - target[None]).ravel(),
                }
            )
        )
    for name, result in results.items():
        output_diagnostics = realized_spectral_diagnostics(result.portfolio_returns, window_length=128)
        for band, fft_share, filtered_share in zip(
            output_diagnostics["bands"],
            output_diagnostics["fft_power_share"],
            output_diagnostics["filtered_energy_share"],
        ):
            spectral_rows.append(
                {
                    "strategy": name,
                    "band": band,
                    "fft_power_share": float(fft_share),
                    "filtered_energy_share": float(filtered_share),
                }
            )
        rolling_path = _rolling_spectral_path(result.portfolio_returns, test_dates)
        rolling_path.insert(0, "strategy", name)
        lifetime_spectral_rows.append(rolling_path)
        forward_path = _forward_return_path(result.portfolio_returns, test_dates)
        forward_path.insert(0, "strategy", name)
        horizon_rows.append(forward_path)
    exposure_path = pd.concat(exposure_frames, ignore_index=True)
    exposure_path.to_csv(output / "real_exposure_path.csv", index=False)
    lifetime_spectral = pd.concat(lifetime_spectral_rows, ignore_index=True)
    lifetime_spectral.to_csv(output / "real_lifetime_spectral.csv", index=False)
    horizon_path = pd.concat(horizon_rows, ignore_index=True)
    horizon_path.to_csv(output / "real_horizon_returns.csv", index=False)
    _write_real_figures(output, results, lifetime_spectral, exposure_path, horizon_path)
    _write_weight_outputs(output, results, columns, test_dates)
    exposure_summary = (
        exposure_path.assign(abs_error=exposure_path["error"].abs())
        .groupby(["strategy", "band"], as_index=False)["abs_error"]
        .mean()
        .rename(columns={"abs_error": "mean_absolute_error"})
    )
    exposure_summary.to_csv(output / "real_exposure_summary.csv", index=False)
    exposure_summary.pivot(index="strategy", columns="band", values="mean_absolute_error").to_latex(
        output / "tables" / "real_exposure_summary.tex", escape=True, float_format="%.4f"
    )
    spectral_summary = pd.DataFrame(spectral_rows)
    spectral_summary.to_csv(output / "real_spectral_outputs.csv", index=False)
    spectral_summary.to_latex(output / "tables" / "real_spectral_outputs.tex", index=False, escape=True, float_format="%.4f")
    pd.DataFrame(
        {
            "ticker": list(columns),
            "benchmark_weight": initial_weights,
        }
    ).to_csv(output / "real_benchmark.csv", index=False)
    pd.DataFrame(
        {
            "target_component": np.arange(target_exposure.size),
            "target_exposure": target_exposure,
        }
    ).to_csv(output / "real_target_exposure.csv", index=False)
    metadata = pd.DataFrame([{
        **data.metadata,
        "window_length": window_length,
        "test_steps": test_steps,
        "factor_columns": ",".join(data.factor_returns.columns),
        "asset_columns": ",".join(columns),
    }])
    metadata.to_csv(output / "real_metadata.csv", index=False)
    return performance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--test-steps", type=int, default=1000, help="test days; use 0 for all available days")
    parser.add_argument("--window-length", type=int, default=512)
    args = parser.parse_args()
    print(_run_real_comparison(**vars(args)).to_string())


if __name__ == "__main__":
    main()
