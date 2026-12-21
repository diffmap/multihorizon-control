"""Write compact LaTeX tables for the two reports from the experiment CSV files.

Run this module after ``experiment``, ``validation``, and ``real_experiment``.
It reads only their CSV outputs, so it does not repeat a computation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SYNTHETIC_LABELS = {
    "Equal weight buy-hold": "Equal weight, hold",
    "Static attainable target": "Static target, hold",
    "One-step spectral MPC": "1-step MPC",
    "Six-step spectral MPC": "6-step MPC",
    "Six-step high-frequency penalty": "6-step, high-band penalty",
    "Six-step factor-risk MPC": "6-step, factor risk",
    "Six-step adaptive-target MPC": "6-step, adaptive target",
    "Six-step robust MPC": "6-step, robust",
    "Six-step stochastic MPC": "6-step, stochastic",
    "Oracle allocation": "Oracle allocation",
}
REAL_LABELS = {
    "60/40 buy-and-hold": "60--40, hold",
    "60/40 monthly rebalanced": "60--40, monthly",
    "Mean-variance MPC": "Mean-variance MPC",
    "Spectral MPC": "Spectral MPC",
    "Robust spectral MPC": "Robust spectral MPC",
    "Factor-risk spectral MPC": "Factor-risk MPC",
    "Long-horizon MPC, low-band weight 5": "Long-horizon MPC, $L=5$",
    "Long-horizon MPC, low-band weight 20": "Long-horizon MPC, $L=20$",
    "Long-horizon MPC, low-band weight 80": "Long-horizon MPC, $L=80$",
}
FAMILY_LABELS = {
    "multiscale_ar": "Multiscale AR",
    "regime_switching": "Regime switching",
    "stochastic_volatility": "Stochastic volatility",
    "nonlinear_factor": "Nonlinear factor",
}
# Each stress window starts at a market peak and ends at the trough of the
# drawdown that defines the event.
STRESS_WINDOWS = {
    "2008 crisis": ("2007-10-09", "2009-03-09"),
    "2020 COVID": ("2020-02-19", "2020-03-23"),
    "2022 rates": ("2022-01-03", "2022-10-12"),
}


def _write(frame: pd.DataFrame, path: Path, *, column_format: str | None = None, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_latex(path, escape=False, index=index, column_format=column_format, na_rep="--", multirow=False)


def _mean_ci(values: pd.Series, digits: int = 3) -> str:
    clean = values.dropna()
    if clean.empty:
        return "--"
    half_width = 1.96 * clean.std(ddof=1) / np.sqrt(clean.size) if clean.size > 1 else np.nan
    return f"{clean.mean():.{digits}f} $\\pm$ {half_width:.{digits}f}"


def synthetic_tables(directory: Path) -> None:
    tables = directory / "tables"
    performance = pd.read_csv(directory / "performance.csv", index_col=0)
    oracle = pd.read_csv(directory / "oracle_comparison.csv", index_col=0)
    tracking = pd.DataFrame(
        {
            "True exposure error": oracle["mean_true_exposure_error"],
            "Distance to oracle": oracle["mean_distance_to_oracle"],
            "Model exposure error": performance["mean_exposure_error"].reindex(oracle.index),
            "Turnover": performance["mean_turnover"].reindex(oracle.index),
        }
    )
    tracking.index = [SYNTHETIC_LABELS.get(name, name) for name in tracking.index]
    _write(tracking.map(lambda value: "--" if pd.isna(value) else f"{value:.4f}"), tables / "report_synthetic_tracking.tex",
           column_format="lrrrr")

    calibration = pd.read_csv(directory / "calibration_raw.csv")
    summary = calibration.groupby("family").agg(
        beta=("beta_relative_error", _mean_ci),
        covariance=("covariance_relative_error", _mean_ci),
        seeds=("seed", "count"),
    )
    summary.index = [FAMILY_LABELS[name] for name in summary.index]
    summary.columns = ["Beta relative error", "Covariance relative error", "Seeds"]
    _write(summary, tables / "report_calibration.tex", column_format="lrrr")

    validation = pd.read_csv(directory / "validation_raw.csv")
    validation = validation[validation["controller"] != "calibration"]
    rows = validation.groupby(["family", "controller"]).agg(
        exposure=("exposure_error", _mean_ci),
        high_band=("high_band_fft_share", lambda values: f"{values.mean():.3f}"),
        violations=("constraint_violations", lambda values: int(values.sum())),
        failures=("solver_failures", lambda values: int(values.sum())),
    )
    rows.index = pd.MultiIndex.from_tuples(
        [(FAMILY_LABELS[family], controller) for family, controller in rows.index]
    )
    rows.columns = ["Exposure error", "High-band share", "Violations", "Failures"]
    _write(rows, tables / "report_validation.tex", column_format="llrrrr")

    robustness = pd.read_csv(directory / "robustness.csv")
    robust = robustness.assign(family=robustness["process_family"].map(FAMILY_LABELS)).set_index(["family", "controller"])[
        ["mean_exposure_error", "mean_turnover", "annualized_volatility", "solver_failures"]
    ]
    robust.columns = ["Exposure error", "Turnover", "Volatility", "Failures"]
    robust.index.names = [None, None]
    _spectrum_table(directory / "spectral_outputs.csv", SYNTHETIC_LABELS, tables / "report_synthetic_spectrum.tex")

    forecast = pd.read_csv(directory / "forecast_errors.csv").pivot(index="horizon", columns="estimator", values="rmse")
    forecast.index.name = "Step"
    forecast.columns.name = None
    _write(forecast.map(lambda value: f"{value:.5f}"), tables / "report_forecast_errors.tex", column_format="rrrr")
    _write(robust.map(lambda value: f"{value:.4f}" if isinstance(value, float) else str(value)),
           tables / "report_robustness.tex", column_format="llrrrr")


def _spectrum_table(path: Path, labels: dict[str, str], output: Path) -> None:
    """Pivot the realized band shares into one row per strategy."""

    spectrum = pd.read_csv(path)
    fft = spectrum.pivot(index="strategy", columns="band", values="fft_power_share")[["low", "medium", "high"]]
    filtered = spectrum.pivot(index="strategy", columns="band", values="filtered_energy_share")["high"]
    table = fft.assign(filtered_high=filtered)
    table = table.reindex([strategy for strategy in labels if strategy in table.index])
    table.index = [labels[strategy] for strategy in table.index]
    table.columns = pd.MultiIndex.from_tuples(
        [("FFT share", "Low"), ("FFT share", "Medium"), ("FFT share", "High"), ("Filtered share", "High")]
    )
    _write(table.map(lambda value: f"{value:.3f}"), output, column_format="lrrrr")


def _annualized_volatility(returns: np.ndarray, horizon: int) -> np.ndarray:
    """Annualized volatility of overlapping ``horizon``-day log returns, per column."""

    cumulative = np.cumsum(np.log1p(returns), axis=0)
    windows = cumulative[horizon:] - cumulative[:-horizon]
    return windows.std(axis=0) * np.sqrt(252.0 / horizon)


def horizon_bootstrap(
    daily: pd.DataFrame,
    benchmark: str,
    *,
    horizons: tuple[int, ...] = (1, 252),
    block: int = 504,
    resamples: int = 400,
    seed: int = 0,
) -> pd.DataFrame:
    """Circular block bootstrap of the volatility difference to a benchmark.

    Each resample joins random blocks of ``block`` consecutive days for all
    strategies at once, so it keeps the cross-strategy and serial dependence.
    The result holds the point difference and the 2.5 and 97.5 percentiles, in
    percentage points of annualized volatility.
    """

    returns = daily.to_numpy()
    n_days = returns.shape[0]
    column = list(daily.columns).index(benchmark)
    rng = np.random.default_rng(seed)
    rows = {}
    for horizon in horizons:
        point = _annualized_volatility(returns, horizon)
        draws = []
        for _ in range(resamples):
            starts = rng.integers(0, n_days, n_days // block + 1)
            index = ((starts[:, None] + np.arange(block)[None, :]).ravel()[:n_days]) % n_days
            volatility = _annualized_volatility(returns[index], horizon)
            draws.append(volatility - volatility[column])
        low, high = np.percentile(np.asarray(draws), [2.5, 97.5], axis=0)
        rows[horizon] = pd.DataFrame(
            {"difference": 100 * (point - point[column]), "low": 100 * low, "high": 100 * high},
            index=daily.columns,
        )
    return pd.concat(rows, axis=1)


def horizon_kernel_shares(horizons: tuple[int, ...] = (1, 5, 21, 63, 126, 252), grid: int = 200_000) -> pd.DataFrame:
    """Share of the h-day variance kernel in each band, for a flat spectrum.

    ``Var(r_1 + ... + r_h) = (1 / 2 pi) int f(w) K_h(w) dw`` with
    ``K_h(w) = sin^2(h w / 2) / sin^2(w / 2)``. The share of ``K_h`` in a band is
    the share of the h-day variance that comes from that band when ``f`` is flat.
    """

    omega = np.linspace(np.pi / grid, np.pi, grid)
    period = 2.0 * np.pi / omega
    bands = {"Low": period >= 64.0, "Medium": (period >= 16.0) & (period < 64.0), "High": period < 16.0}
    rows = {}
    for horizon in horizons:
        kernel = np.sin(horizon * omega / 2.0) ** 2 / np.sin(omega / 2.0) ** 2
        rows[f"{horizon} d"] = {name: kernel[mask].sum() / kernel.sum() for name, mask in bands.items()}
    return pd.DataFrame(rows)


def real_tables(directory: Path) -> None:
    tables = directory / "tables"
    performance = pd.read_csv(directory / "real_performance.csv", index_col=0)
    table = pd.DataFrame(
        {
            "Return": performance["annual_return"].map(lambda value: f"{100 * value:.2f}\\%"),
            "Volatility": performance["annual_volatility"].map(lambda value: f"{100 * value:.2f}\\%"),
            "Sharpe": performance["sharpe"].map(lambda value: f"{value:.2f}"),
            "Max DD": performance["max_drawdown"].map(lambda value: f"{100 * value:.1f}\\%"),
            "Turnover": performance["mean_turnover"].map(lambda value: f"{value:.4f}"),
            "Cost (bp/yr)": performance["mean_transaction_cost"].map(lambda value: f"{252e4 * value:.1f}"),
        }
    )
    table.index = [REAL_LABELS.get(name, name) for name in table.index]
    _write(table, tables / "report_real_performance.tex", column_format="lrrrrrr")

    exposure = pd.read_csv(directory / "real_exposure_path.csv")
    exposure["absolute_error"] = exposure["error"].abs()
    for key, name, order in (
        ("factor", "report_real_factor_tracking.tex", None),
        ("band", "report_real_band_tracking.tex", ["low", "medium", "high"]),
    ):
        pivot = exposure.pivot_table(index="strategy", columns=key, values="absolute_error", aggfunc="mean")
        if order is not None:
            pivot = pivot[order]
            pivot.columns = [column.title() for column in pivot.columns]
        pivot = pivot.reindex([strategy for strategy in REAL_LABELS if strategy in pivot.index])
        pivot.index = [REAL_LABELS[strategy] for strategy in pivot.index]
        pivot.columns = [str(column).replace("_", "\\_") for column in pivot.columns]
        _write(pivot.map(lambda value: f"{value:.3f}"), tables / name, column_format="l" + "r" * pivot.shape[1])

    _spectrum_table(directory / "real_spectral_outputs.csv", REAL_LABELS, tables / "report_real_spectrum.tex")
    _write(horizon_kernel_shares().map(lambda value: f"{value:.3f}"), tables / "report_horizon_kernel.tex",
           column_format="lrrrrrr")

    horizons = pd.read_csv(directory / "real_horizon_returns.csv", parse_dates=["date"])
    grouped = horizons.groupby(["strategy", "horizon_days"])["forward_return"]
    volatility = np.log1p(horizons["forward_return"]).groupby([horizons["strategy"], horizons["horizon_days"]]).std().unstack()
    volatility = volatility * np.sqrt(252.0 / volatility.columns.to_numpy(dtype=float))
    lower_tail = grouped.quantile(0.05).unstack()
    for frame, name, scale in (
        (volatility, "report_real_horizon_volatility.tex", 100.0),
        (lower_tail, "report_real_horizon_tail.tex", 100.0),
    ):
        frame = frame.reindex([strategy for strategy in REAL_LABELS if strategy in frame.index])
        frame.index = [REAL_LABELS[strategy] for strategy in frame.index]
        frame.columns = [f"{horizon} d" for horizon in frame.columns]
        _write(frame.map(lambda value: f"{scale * value:.1f}"), tables / name, column_format="l" + "r" * frame.shape[1])

    daily = horizons[horizons["horizon_days"] == 1].pivot(index="date", columns="strategy", values="forward_return")
    shown = [strategy for strategy in REAL_LABELS if strategy in daily.columns and not strategy.startswith("Mean")]
    bootstrap = horizon_bootstrap(daily[shown], "60/40 monthly rebalanced").drop(index="60/40 monthly rebalanced")
    formatted = pd.DataFrame(
        {
            f"{horizon} d": [
                f"{row['difference']:+.2f} [{row['low']:+.2f}, {row['high']:+.2f}]"
                for _, row in bootstrap[horizon].iterrows()
            ]
            for horizon in bootstrap.columns.levels[0]
        },
        index=[REAL_LABELS[strategy] for strategy in bootstrap.index],
    )
    _write(formatted, tables / "report_real_horizon_bootstrap.tex", column_format="lrr")
    stress = {}
    for label, (start, end) in STRESS_WINDOWS.items():
        window = daily.loc[start:end]
        if window.empty:
            continue
        wealth = (1.0 + window).cumprod()
        stress[(label, "Return")] = wealth.iloc[-1] - 1.0
        stress[(label, "Max DD")] = (wealth / wealth.cummax() - 1.0).min()
    stress_table = pd.DataFrame(stress)
    stress_table = stress_table.reindex([strategy for strategy in REAL_LABELS if strategy in stress_table.index])
    stress_table.index = [REAL_LABELS[strategy] for strategy in stress_table.index]
    formatted = stress_table.map(lambda value: f"{100 * value:.1f}\\%")
    formatted.columns = pd.MultiIndex.from_tuples(stress_table.columns)
    _write(formatted, tables / "report_real_stress.tex", column_format="l" + "r" * formatted.shape[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    synthetic_tables(args.output_dir)
    real_tables(args.output_dir)


if __name__ == "__main__":
    main()
