"""Out-of-sample test of h-day covariance forecasts for the factor assets.

At each forecast date t, every method uses only the returns before t. It
forecasts the covariance of the sum of the next h returns. The test compares
the forecast with the realized h-day sum for a fixed set of test portfolios.

The methods are:

* "i.i.d. sample": h times the sample covariance of the trailing window.
* "Periodogram": the circular h-day covariance of the trailing window.
* "Periodogram, s = 0.5": the method of the static preference portfolios.
* "GARCH i.i.d.": a GARCH volatility state and white standardized returns.
* "Modes": the mode spectrum of the raw returns, with no volatility state.
* "GARCH + modes": the full generating-process model.
* "GARCH + modes, expanding": the full model on all returns before t.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .generating_process import ProcessModelConfig, fit_process_model
from .horizon_portfolio import frequency_covariances, horizon_risk_matrix
from .real_data import load_factor_universe
from utils.report_tables import _write

HORIZONS = (1, 5, 21, 63, 126, 252)
REPORT_HORIZONS = (1, 21, 252)
WINDOW_LENGTH = 2520
FORECAST_EVERY = 21
REFIT_EVERY = 252
SPLIT_YEAR = 2001
BASELINE = "i.i.d. sample"


@dataclass(frozen=True)
class MethodSpec:
    """One covariance forecast method."""

    kind: str
    config: ProcessModelConfig | None = None
    shrinkage: float = 0.0
    expanding: bool = False
    fitter: Callable[[np.ndarray], Any] | None = None


METHODS: dict[str, MethodSpec] = {
    "i.i.d. sample": MethodSpec("sample"),
    "Periodogram": MethodSpec("periodogram"),
    "Periodogram, s = 0.5": MethodSpec("periodogram", shrinkage=0.5),
    "GARCH i.i.d.": MethodSpec("model", ProcessModelConfig(autocorrelation=False)),
    "Modes": MethodSpec("model", ProcessModelConfig(volatility=False)),
    "GARCH + modes": MethodSpec("model", ProcessModelConfig()),
    "GARCH + modes, expanding": MethodSpec("model", ProcessModelConfig(), expanding=True),
}


@dataclass(frozen=True)
class ForecastResult:
    """Forecasts and realized sums for each horizon.

    ``forecasts[name][h]`` has shape (dates, assets, assets). ``realized[h]``
    has shape (dates, assets). ``dates[h]`` holds the first day of each sum.
    """

    dates: dict[int, pd.DatetimeIndex]
    realized: dict[int, np.ndarray]
    forecasts: dict[str, dict[int, np.ndarray]]


def _window(returns: np.ndarray, time: int, window_length: int, expanding: bool) -> np.ndarray:
    return returns[: time] if expanding else returns[time - window_length : time]


def _method_forecaster(
    spec: MethodSpec, returns: np.ndarray, window_length: int, refit_every: int, first_time: int
) -> Callable[[int, tuple[int, ...]], dict[int, np.ndarray]]:
    """Return a function that maps a time t and horizons to covariance forecasts."""

    if spec.kind == "sample":

        def sample(time: int, horizons: tuple[int, ...]) -> dict[int, np.ndarray]:
            window = _window(returns, time, window_length, spec.expanding)
            covariance = np.cov(window, rowvar=False, ddof=0)
            return {h: h * covariance for h in horizons}

        return sample

    if spec.kind == "periodogram":

        def periodogram(time: int, horizons: tuple[int, ...]) -> dict[int, np.ndarray]:
            window = _window(returns, time, window_length, spec.expanding)
            parts = frequency_covariances(window)
            return {
                h: h * horizon_risk_matrix(window, {h: 1.0}, shrinkage=spec.shrinkage, contributions=parts)
                for h in horizons
            }

        return periodogram

    if spec.kind != "model" or (spec.config is None and spec.fitter is None):
        raise ValueError(f"unknown method kind {spec.kind!r}")
    # A fitted model needs a method horizon_covariance(history, horizon).
    fit = spec.fitter if spec.fitter is not None else (lambda window: fit_process_model(window, spec.config))
    cache: dict[int, Any] = {}

    def model(time: int, horizons: tuple[int, ...]) -> dict[int, np.ndarray]:
        fit_time = first_time + refit_every * ((time - first_time) // refit_every)
        if fit_time not in cache:
            cache.clear()
            cache[fit_time] = fit(_window(returns, fit_time, window_length, spec.expanding))
        fitted = cache[fit_time]
        # The volatility state uses every return before t, with the parameters of the last refit.
        history = returns[max(0, time - 2 * window_length) : time]
        return {h: fitted.horizon_covariance(history, h) for h in horizons}

    return model


def run_forecast_test(
    assets: pd.DataFrame,
    methods: dict[str, MethodSpec] = METHODS,
    *,
    horizons: tuple[int, ...] = HORIZONS,
    window_length: int = WINDOW_LENGTH,
    forecast_every: int = FORECAST_EVERY,
    refit_every: int = REFIT_EVERY,
) -> ForecastResult:
    """Run every method at the forecast dates and collect the realized h-day sums."""

    returns = assets.to_numpy(float)
    length = returns.shape[0]
    times = np.arange(window_length, length, forecast_every)
    cumulative = np.vstack([np.zeros(returns.shape[1]), np.cumsum(returns, axis=0)])
    dates, realized = {}, {}
    for h in horizons:
        valid = times[times + h <= length]
        dates[h] = assets.index[valid]
        realized[h] = cumulative[valid + h] - cumulative[valid]
    forecasts: dict[str, dict[int, np.ndarray]] = {}
    for name, spec in methods.items():
        forecaster = _method_forecaster(spec, returns, window_length, refit_every, window_length)
        collected = {h: [] for h in horizons}
        for time in times:
            wanted = tuple(h for h in horizons if time + h <= length)
            for h, matrix in forecaster(int(time), wanted).items():
                collected[h].append(matrix)
        forecasts[name] = {h: np.array(collected[h]) for h in horizons}
    return ForecastResult(dates, realized, forecasts)


def evaluation_portfolios(assets: list[str], count: int = 50, seed: int = 0) -> dict[str, np.ndarray]:
    """Return the test portfolio groups, each with shape (portfolios, assets).

    The groups are the single assets, the equal-weight portfolio, random
    long-short portfolios with normal weights, and random long-only portfolios
    with Dirichlet(1) weights.
    """

    rng = np.random.default_rng(seed)
    size = len(assets)
    return {
        "Single assets": np.eye(size),
        "Equal weight": np.full((1, size), 1.0 / size),
        "Random long-short": rng.standard_normal((count, size)),
        "Random long-only": rng.dirichlet(np.ones(size), count),
    }


def portfolio_scores(forecast: np.ndarray, realized: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the standardized squares z^2 and the QLIKE losses, each (dates, portfolios).

    For a portfolio x, f = x' H x is the forecast variance and y = x' R is the
    realized sum. Then z^2 = y^2 / f and QLIKE = log f + y^2 / f.
    """

    variance = np.einsum("pi,dij,pj->dp", weights, forecast, weights)
    variance = np.maximum(variance, 1e-14)
    squared = np.einsum("pi,di->dp", weights, realized) ** 2
    return squared / variance, np.log(variance) + squared / variance


def multivariate_score(forecast: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """Return the Gaussian loss log det H + R' H^-1 R for each date."""

    values, vectors = np.linalg.eigh(forecast)
    values = np.maximum(values, 1e-14 * values.max(axis=1, keepdims=True))
    projected = np.einsum("dji,dj->di", vectors, realized)
    return np.log(values).sum(axis=1) + (projected**2 / values).sum(axis=1)


def newey_west_t(series: np.ndarray, lags: int) -> float:
    """Return the mean of ``series`` divided by its Newey-West standard error."""

    centered = series - series.mean()
    variance = centered @ centered / len(series)
    for lag in range(1, lags + 1):
        variance += 2.0 * (1.0 - lag / (lags + 1)) * (centered[lag:] @ centered[:-lag]) / len(series)
    return float(series.mean() / np.sqrt(variance / len(series)))


def _overlap_lags(horizon: int, forecast_every: int) -> int:
    return int(np.ceil(horizon / forecast_every)) + 1


def calibration_table(result: ForecastResult, assets: list[str], forecast_every: int = FORECAST_EVERY) -> pd.DataFrame:
    """Return the volatility ratio and the QLIKE difference per method, horizon and group.

    The ratio is sqrt(mean z^2), averaged over the portfolios of a group. The
    value 1 is a calibrated forecast. The QLIKE difference is the method loss
    minus the loss of the i.i.d. sample. A negative value is a better forecast.
    """

    groups = evaluation_portfolios(assets)
    rows = []
    for h in result.realized:
        lags = _overlap_lags(h, forecast_every)
        _, base_loss = zip(*(portfolio_scores(result.forecasts[BASELINE][h], result.realized[h], w) for w in groups.values()))
        base_multi = multivariate_score(result.forecasts[BASELINE][h], result.realized[h])
        for name, by_horizon in result.forecasts.items():
            for (group, weights), base in zip(groups.items(), base_loss):
                squared, loss = portfolio_scores(by_horizon[h], result.realized[h], weights)
                difference = (loss - base).mean(axis=1)
                rows.append(
                    {
                        "method": name,
                        "horizon": h,
                        "group": group,
                        "ratio": float(np.sqrt(squared.mean(axis=0)).mean()),
                        "qlike_difference": float(difference.mean()),
                        "t": newey_west_t(difference, lags) if name != BASELINE else np.nan,
                    }
                )
            multi = multivariate_score(by_horizon[h], result.realized[h]) - base_multi
            rows.append(
                {
                    "method": name,
                    "horizon": h,
                    "group": "Multivariate",
                    "ratio": np.nan,
                    "qlike_difference": float(multi.mean()),
                    "t": newey_west_t(multi, lags) if name != BASELINE else np.nan,
                }
            )
    return pd.DataFrame(rows)


def period_ratios(result: ForecastResult, assets: list[str], split_year: int = SPLIT_YEAR) -> pd.DataFrame:
    """Return the volatility ratio of each group before and after ``split_year``."""

    groups = evaluation_portfolios(assets)
    rows = []
    for h in result.realized:
        early = result.dates[h].year < split_year
        for name, by_horizon in result.forecasts.items():
            for group, weights in groups.items():
                squared, _ = portfolio_scores(by_horizon[h], result.realized[h], weights)
                for label, mask in ((f"before {split_year}", early), (f"{split_year} on", ~early)):
                    rows.append(
                        {
                            "method": name,
                            "horizon": h,
                            "group": group,
                            "period": label,
                            "ratio": float(np.sqrt(squared[mask].mean(axis=0)).mean()),
                        }
                    )
    return pd.DataFrame(rows)


def _write_figure(output: Path, table: pd.DataFrame) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    groups = ["Single assets", "Equal weight", "Random long-short", "Random long-only"]
    names = list(dict.fromkeys(table["method"]))
    colors = dict(zip(names, plt.get_cmap("tab10").colors))
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    for axis, group in zip(axes.flat, groups):
        part = table[table["group"] == group]
        for name in names:
            series = part[part["method"] == name].set_index("horizon")["ratio"]
            axis.plot(series.index, series.to_numpy(), marker="o", markersize=3, color=colors[name], label=name)
        axis.axhline(1.0, color="black", linewidth=0.8)
        axis.set_xscale("log")
        axis.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
        axis.set_title(group, fontsize=9)
        axis.set_xlabel("Horizon (days)", fontsize=8)
        axis.set_ylabel("Realized / forecast volatility", fontsize=8)
        axis.grid(alpha=0.25)
    for axis, group in zip(axes.flat[4:], ["Random long-short", "Multivariate"]):
        part = table[(table["group"] == group) & (table["method"] != BASELINE)]
        for name in names[1:]:
            series = part[part["method"] == name].set_index("horizon")["qlike_difference"]
            axis.plot(series.index, series.to_numpy(), marker="o", markersize=3, color=colors[name])
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xscale("log")
        axis.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
        axis.set_title(f"{group}: loss minus i.i.d. sample", fontsize=9)
        axis.set_xlabel("Horizon (days)", fontsize=8)
        axis.set_ylabel("QLIKE difference (lower is better)", fontsize=8)
        axis.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    fig.savefig(figures / "process_calibration.pdf")
    plt.close(fig)


def write_outputs(output: Path, assets: pd.DataFrame, result: ForecastResult) -> None:
    """Write the calibration tables and the figure."""

    columns = list(assets.columns)
    table = calibration_table(result, columns)
    periods = period_ratios(result, columns)
    table.to_csv(output / "process_calibration.csv", index=False)
    periods.to_csv(output / "process_period_ratios.csv", index=False)
    _write_figure(output, table)
    tables = output / "tables"
    tables.mkdir(exist_ok=True)
    groups = ["Single assets", "Equal weight", "Random long-short", "Random long-only"]
    focus = table[table["horizon"].isin(REPORT_HORIZONS)]
    ratios = focus[focus["group"].isin(groups)].pivot_table(index="method", columns=["horizon", "group"], values="ratio", sort=False)
    _write(ratios.round(2), tables / "process_ratios.tex")
    loss = focus[focus["group"].isin(["Random long-short", "Multivariate"])]
    loss = loss[loss["method"] != BASELINE]
    differences = loss.pivot_table(index="method", columns=["horizon", "group"], values=["qlike_difference", "t"], sort=False)
    _write(differences.round(2), tables / "process_losses.tex")
    split = periods[periods["horizon"].isin(REPORT_HORIZONS) & (periods["group"] == "Equal weight")]
    split = split.pivot_table(index="method", columns=["horizon", "period"], values="ratio", sort=False)
    _write(split.round(2), tables / "process_period_ratios.tex")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--start", default="1963-07-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--cache-dir", default="data/real_cache")
    args = parser.parse_args()
    assets, _ = load_factor_universe(start=args.start, end=args.end, cache_dir=args.cache_dir)
    result = run_forecast_test(assets)
    write_outputs(args.output_dir, assets, result)
    table = pd.read_csv(args.output_dir / "process_calibration.csv")
    focus = table[table["horizon"].isin(REPORT_HORIZONS)]
    print(focus.pivot_table(index="method", columns=["group", "horizon"], values="ratio", sort=False).round(2).to_string())
    print(focus.pivot_table(index="method", columns=["group", "horizon"], values="qlike_difference", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
