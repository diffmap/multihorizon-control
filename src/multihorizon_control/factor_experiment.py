"""Walk-forward test of factor portfolios built from horizon risk preferences.

The assets are the Fama--French factors, momentum, and a 10-year Treasury bond
excess return. Cash holds the rest of the capital. At each rebalance date, each
strategy uses only the trailing window of returns before that date.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.horizon_plots import plot_horizon_densities
from .horizon_portfolio import (
    TRADING_DAYS,
    PreferencePortfolioConfig,
    equal_sharpe_returns,
    frequency_covariances,
    horizon_risk_matrix,
    preference_portfolio,
    scale_to_volatility,
)
from .real_data import load_factor_universe
from utils.report_tables import _write, horizon_bootstrap

HORIZONS = (1, 5, 21, 63, 126, 252)
EX_ANTE_HORIZONS = (1, 21, 252)
EVALUATION_SHRINKAGE = 0.5
ACTIVE_BUDGET_START = 2001
BANDS = {"Low": (64.0, np.inf), "Medium": (16.0, 64.0), "High": (2.0, 16.0)}


@dataclass(frozen=True)
class StrategySpec:
    """One strategy of the comparison.

    ``kind`` is ``"preference"``, ``"market"``, or ``"equal_risk"``. A benchmark
    has fixed relative weights, scaled to the risk target under the daily covariance.
    """

    kind: str
    preference: Mapping[int, float] = field(default_factory=dict)
    shrinkage: float = 0.5


STRATEGIES: dict[str, StrategySpec] = {
    "Market": StrategySpec("market"),
    "Equal risk": StrategySpec("equal_risk"),
    "Preference 1 d": StrategySpec("preference", {1: 1.0}),
    "Preference 21 d": StrategySpec("preference", {21: 1.0}),
    "Preference 252 d": StrategySpec("preference", {252: 1.0}),
    "Preference blend": StrategySpec("preference", {1: 0.2, 21: 0.3, 252: 0.5}),
    "Preference 252 d, s = 0": StrategySpec("preference", {252: 1.0}, shrinkage=0.0),
    "Preference 252 d, s = 0.75": StrategySpec("preference", {252: 1.0}, shrinkage=0.75),
}
MAIN_STRATEGIES = tuple(name for name in STRATEGIES if ", s =" not in name)


@dataclass(frozen=True)
class BacktestResult:
    excess_returns: pd.DataFrame
    weights: pd.DataFrame
    ex_ante: pd.DataFrame


def _target_weights(
    spec: StrategySpec,
    window: np.ndarray,
    contributions: tuple[np.ndarray, np.ndarray],
    current: np.ndarray,
    config: PreferencePortfolioConfig,
    market_index: int,
) -> np.ndarray:
    covariance = contributions[1].sum(axis=0)
    if spec.kind == "market":
        return scale_to_volatility(np.eye(window.shape[1])[market_index], covariance, config.risk_target)
    if spec.kind == "equal_risk":
        return scale_to_volatility(1.0 / np.sqrt(np.diag(covariance)), covariance, config.risk_target)
    if spec.kind != "preference":
        raise ValueError(f"unknown strategy kind {spec.kind!r}")
    risk = horizon_risk_matrix(window, spec.preference, shrinkage=spec.shrinkage, contributions=contributions)
    return preference_portfolio(risk, equal_sharpe_returns(covariance), config, current)


def run_preference_backtest(
    assets: pd.DataFrame,
    strategies: Mapping[str, StrategySpec] = STRATEGIES,
    *,
    window_length: int = 2520,
    rebalance_every: int = 21,
    cost_rate: float = 0.001,
    config: PreferencePortfolioConfig | None = None,
    market_column: str = "Mkt-RF",
) -> BacktestResult:
    """Run the causal walk-forward test.

    At a rebalance date ``d``, each strategy uses the returns of the days
    ``[d - window_length, d)``. It holds the new exposures from day ``d`` until the
    next rebalance date. The exposures stay constant between rebalance dates. A
    rebalance pays ``cost_rate * ||x_new - x_old||_1`` on day ``d``.
    """

    if config is None:
        config = PreferencePortfolioConfig(turnover_penalty=cost_rate / rebalance_every)
    values = assets.to_numpy(dtype=float)
    n_days, n_assets = values.shape
    if n_days <= window_length + rebalance_every:
        raise ValueError("the sample is too short for the window and the rebalance period")
    market_index = list(assets.columns).index(market_column)
    rebalance_days = range(window_length, n_days, rebalance_every)
    current = {name: np.zeros(n_assets) for name in strategies}
    returns = {name: np.zeros(n_days - window_length) for name in strategies}
    weight_rows, ex_ante_rows = [], []
    for day in rebalance_days:
        window = values[day - window_length : day]
        contributions = frequency_covariances(window)
        horizon_risks = {
            horizon: horizon_risk_matrix(window, {horizon: 1.0}, shrinkage=EVALUATION_SHRINKAGE, contributions=contributions)
            for horizon in EX_ANTE_HORIZONS
        }
        stop = min(day + rebalance_every, n_days)
        for name, spec in strategies.items():
            target = _target_weights(spec, window, contributions, current[name], config, market_index)
            cost = cost_rate * np.abs(target - current[name]).sum()
            period = values[day:stop] @ target
            period[0] -= cost
            returns[name][day - window_length : stop - window_length] = period
            current[name] = target
            weight_rows.append({"date": assets.index[day], "strategy": name, **dict(zip(assets.columns, target))})
            ex_ante_rows.append(
                {
                    "date": assets.index[day],
                    "strategy": name,
                    **{f"{h} d": float(np.sqrt(TRADING_DAYS * target @ risk @ target)) for h, risk in horizon_risks.items()},
                }
            )
    excess = pd.DataFrame(returns, index=assets.index[window_length:])
    return BacktestResult(excess, pd.DataFrame(weight_rows), pd.DataFrame(ex_ante_rows))


def horizon_statistics(excess: pd.DataFrame, horizons: tuple[int, ...] = HORIZONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the annualized volatility and the 5 percent quantile of overlapping ``h``-day sums."""

    cumulative = excess.cumsum()
    volatility, lower_tail = {}, {}
    for horizon in horizons:
        sums = (cumulative - cumulative.shift(horizon)).dropna()
        volatility[horizon] = sums.std() * np.sqrt(TRADING_DAYS / horizon)
        lower_tail[horizon] = sums.quantile(0.05)
    return pd.DataFrame(volatility), pd.DataFrame(lower_tail)


def band_shares(excess: pd.DataFrame) -> pd.DataFrame:
    """Return the share of realized variance in each band, over the full test."""

    omega, parts = frequency_covariances(excess.to_numpy())
    period = 2.0 * np.pi / omega
    variances = np.einsum("jaa->ja", parts)
    shares = {
        name: variances[(period >= low) & (period < high)].sum(axis=0) / variances.sum(axis=0)
        for name, (low, high) in BANDS.items()
    }
    return pd.DataFrame(shares, index=excess.columns)


def performance(excess: pd.DataFrame, risk_free: pd.Series) -> pd.DataFrame:
    total = excess.add(risk_free.reindex(excess.index), axis=0)
    wealth = (1.0 + total).cumprod()
    return pd.DataFrame(
        {
            "excess_return": TRADING_DAYS * excess.mean(),
            "volatility": np.sqrt(TRADING_DAYS) * excess.std(),
            "sharpe": np.sqrt(TRADING_DAYS) * excess.mean() / excess.std(),
            "max_drawdown": (wealth / wealth.cummax() - 1.0).min(),
            "worst_year": excess.rolling(252).sum().min(),
        }
    )


def factor_descriptives(assets: pd.DataFrame) -> pd.DataFrame:
    """In-sample band structure of each asset over the full sample."""

    shares = band_shares(assets)
    one_day = assets.std() * np.sqrt(TRADING_DAYS)
    year = horizon_statistics(assets, (252,))[0][252]
    omega, parts = frequency_covariances(assets.to_numpy())
    period = 2.0 * np.pi / omega
    market = list(assets.columns).index("Mkt-RF")
    correlations = {}
    for name in ("Low", "High"):
        low, high = BANDS[name]
        block = parts[(period >= low) & (period < high)].sum(axis=0)
        scale = np.sqrt(np.diag(block))
        correlations[f"Corr. with Mkt-RF, {name.lower()}"] = block[market] / (scale * scale[market])
    return pd.DataFrame(
        {
            "Volatility": one_day,
            "Low-band share": shares["Low"],
            "252 d / 1 d": year / one_day,
            **{key: pd.Series(value, index=assets.columns) for key, value in correlations.items()},
        }
    )


def _colors(names: list[str]) -> dict[str, str]:
    palette = ("#5d6d7e", "#1b4f72", "#148f77", "#b9770e", "#b03a2e", "#7d3c98", "#e67e22", "#a04000")
    return dict(zip(names, palette))


def _write_figures(output: Path, result: BacktestResult, volatility: pd.DataFrame) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    names = list(MAIN_STRATEGIES)
    colors = _colors(names)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name in names:
        row = volatility.loc[name]
        axes[0].plot(row.index, 100 * row.to_numpy(), marker="o", color=colors[name], label=name)
        axes[1].plot(row.index, row.to_numpy() / row.iloc[0], marker="o", color=colors[name])
    axes[0].set_ylabel("Annualized volatility (percent)")
    axes[0].set_title("Volatility of h-day excess returns", fontsize=9)
    axes[1].set_ylabel("Ratio to 1-day volatility")
    axes[1].set_title("Shape: h-day volatility / 1-day volatility", fontsize=9)
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
        axis.set_xlabel("Horizon h (trading days)")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "factor_horizon_volatility.pdf")
    plt.close(fig)

    cumulative = result.excess_returns[names].cumsum()
    plot_horizon_densities(
        {horizon: (cumulative - cumulative.shift(horizon)).dropna() for horizon in HORIZONS},
        names,
        colors,
        figures / "factor_horizon_distributions.pdf",
        title="Densities of overlapping h-day excess returns",
    )

    preference_names = [name for name in names if name.startswith("Preference")]
    assets = [column for column in result.weights.columns if column not in {"date", "strategy"}]
    fig, axes = plt.subplots(len(preference_names), 1, figsize=(8, 2.0 * len(preference_names)), sharex=True)
    for axis, name in zip(axes, preference_names):
        frame = result.weights[result.weights["strategy"] == name]
        axis.stackplot(pd.to_datetime(frame["date"]), *[frame[column].clip(lower=0.0) for column in assets],
                       labels=assets, alpha=0.85)
        axis.set_ylabel("Exposure")
        axis.set_title(name, fontsize=9)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7, ncol=len(assets), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures / "factor_weights.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for name in names:
        ax.plot(cumulative.index, 100 * cumulative[name], color=colors[name], label=name, linewidth=1.2)
    ax.set_ylabel("Cumulative excess return (percent, sum)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "factor_cumulative.pdf")
    plt.close(fig)


def _percent(frame: pd.DataFrame, digits: int = 1) -> pd.DataFrame:
    return frame.map(lambda value: f"{100 * value:.{digits}f}")


def write_outputs(output: Path, assets: pd.DataFrame, risk_free: pd.Series, result: BacktestResult) -> None:
    tables = output / "tables"
    output.mkdir(parents=True, exist_ok=True)
    result.excess_returns.to_csv(output / "factor_daily_excess_returns.csv")
    result.weights.to_csv(output / "factor_weights.csv", index=False)
    result.ex_ante.to_csv(output / "factor_ex_ante.csv", index=False)

    perf = performance(result.excess_returns, risk_free)
    perf.to_csv(output / "factor_performance.csv")
    volatility, lower_tail = horizon_statistics(result.excess_returns)
    volatility.to_csv(output / "factor_horizon_volatility.csv")
    lower_tail.to_csv(output / "factor_horizon_tail.csv")

    descriptives = factor_descriptives(assets)
    descriptives.to_csv(output / "factor_descriptives.csv")
    _write(descriptives.map(lambda value: f"{value:.2f}"), tables / "factor_descriptives.tex", column_format="lrrrrr")

    performance_table = pd.DataFrame(
        {
            "Excess return": perf["excess_return"].map(lambda value: f"{100 * value:.2f}"),
            "Volatility": perf["volatility"].map(lambda value: f"{100 * value:.2f}"),
            "Sharpe": perf["sharpe"].map(lambda value: f"{value:.2f}"),
            "Max DD": perf["max_drawdown"].map(lambda value: f"{100 * value:.1f}"),
            "Worst year": perf["worst_year"].map(lambda value: f"{100 * value:.1f}"),
        }
    )
    _write(performance_table, tables / "factor_performance.tex", column_format="lrrrrr")

    for frame, name in ((volatility, "factor_horizon_volatility.tex"), (lower_tail, "factor_horizon_tail.tex")):
        table = _percent(frame)
        table.columns = [f"{h} d" for h in frame.columns]
        _write(table, tables / name, column_format="l" + "r" * table.shape[1])

    shape = pd.DataFrame(
        {
            "252 d / 1 d": volatility[252] / volatility[1],
            "21 d / 1 d": volatility[21] / volatility[1],
            **{f"{name} share": value for name, value in band_shares(result.excess_returns).items()},
        }
    )
    _write(shape.map(lambda value: f"{value:.3f}"), tables / "factor_shape.tex", column_format="lrrrrr")

    ex_ante = result.ex_ante.groupby("strategy")[[f"{h} d" for h in EX_ANTE_HORIZONS]].mean()
    calibration = pd.DataFrame(
        {
            **{f"Ex ante {h} d": ex_ante[f"{h} d"] for h in EX_ANTE_HORIZONS},
            **{f"Realized {h} d": volatility[h] for h in EX_ANTE_HORIZONS},
        }
    ).reindex(result.excess_returns.columns)
    calibration.to_csv(output / "factor_ex_ante_calibration.csv")
    formatted_calibration = _percent(calibration)
    formatted_calibration.columns = pd.MultiIndex.from_tuples(
        [tuple(column.rsplit(" ", 2)[0:1]) + (" ".join(column.split(" ")[-2:]),) for column in calibration.columns]
    )
    _write(formatted_calibration, tables / "factor_ex_ante.tex", column_format="lrrrrrr")

    # horizon_bootstrap works on log1p of its input, so expm1 makes it act on the excess returns themselves.
    bootstrap = horizon_bootstrap(np.expm1(result.excess_returns), "Preference 1 d", horizons=(1, 21, 252))
    bootstrap = bootstrap.drop(index="Preference 1 d")
    bootstrap.to_csv(output / "factor_horizon_bootstrap.csv")
    formatted = pd.DataFrame(
        {
            f"{h} d": [f"{row['difference']:+.2f} [{row['low']:+.2f}, {row['high']:+.2f}]" for _, row in bootstrap[h].iterrows()]
            for h in (1, 21, 252)
        },
        index=bootstrap.index,
    )
    _write(formatted, tables / "factor_horizon_bootstrap.tex", column_format="lrrr")

    # The gross limit binds at every rebalance before 2001, so the risk budget is active only after 2000.
    gross = result.weights[list(assets.columns)].abs().sum(axis=1)
    binding = (gross >= 0.999 * PreferencePortfolioConfig().gross_limit).groupby(
        [result.weights["strategy"], pd.to_datetime(result.weights["date"]).dt.year >= ACTIVE_BUDGET_START]
    ).mean().unstack()
    regime_rows = {}
    for label, frame in (("1973--2000", result.excess_returns.loc[: str(ACTIVE_BUDGET_START - 1)]),
                         ("2001--2026", result.excess_returns.loc[str(ACTIVE_BUDGET_START):])):
        regime_volatility, regime_tail = horizon_statistics(frame, (1, 21, 252))
        regime_rows[(label, "1 d")] = regime_volatility[1]
        regime_rows[(label, "252 d")] = regime_volatility[252]
        regime_rows[(label, "Ratio")] = regime_volatility[252] / regime_volatility[1]
        regime_rows[(label, "Tail")] = regime_tail[252]
        regime_rows[(label, "Limit")] = binding[label == "2001--2026"]
    regimes = pd.DataFrame(regime_rows).reindex(list(MAIN_STRATEGIES))
    regimes.to_csv(output / "factor_regimes.csv")
    formatted_regimes = regimes.copy().astype(object)
    for column in regimes.columns:
        digits = (lambda value: f"{value:.2f}") if column[1] in {"Ratio", "Limit"} else (lambda value: f"{100 * value:.1f}")
        formatted_regimes[column] = regimes[column].map(digits)
    formatted_regimes.columns = pd.MultiIndex.from_tuples(regimes.columns)
    _write(formatted_regimes, tables / "factor_regimes.tex", column_format="l" + "r" * regimes.shape[1])

    active = np.expm1(result.excess_returns.loc[str(ACTIVE_BUDGET_START):, list(MAIN_STRATEGIES)])
    active_bootstrap = horizon_bootstrap(active, "Preference 1 d", horizons=(1, 21, 252)).drop(index="Preference 1 d")
    active_bootstrap.to_csv(output / "factor_horizon_bootstrap_active.csv")
    formatted = pd.DataFrame(
        {
            f"{h} d": [f"{row['difference']:+.2f} [{row['low']:+.2f}, {row['high']:+.2f}]" for _, row in active_bootstrap[h].iterrows()]
            for h in (1, 21, 252)
        },
        index=active_bootstrap.index,
    )
    _write(formatted, tables / "factor_horizon_bootstrap_active.tex", column_format="lrrr")

    mean_weights = result.weights.groupby("strategy")[list(assets.columns)].mean().reindex(result.excess_returns.columns)
    mean_weights.to_csv(output / "factor_mean_weights.csv")
    mean_weights["Gross"] = mean_weights.abs().sum(axis=1)
    _write(mean_weights.map(lambda value: f"{value:.2f}"), tables / "factor_mean_weights.tex",
           column_format="l" + "r" * mean_weights.shape[1])

    _write_figures(output, result, volatility)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--start", default="1963-07-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--window-length", type=int, default=2520)
    parser.add_argument("--rebalance-every", type=int, default=21)
    parser.add_argument("--cost-rate", type=float, default=0.001)
    parser.add_argument("--cache-dir", default="data/real_cache")
    args = parser.parse_args()
    assets, risk_free = load_factor_universe(start=args.start, end=args.end, cache_dir=args.cache_dir)
    result = run_preference_backtest(
        assets, window_length=args.window_length, rebalance_every=args.rebalance_every, cost_rate=args.cost_rate
    )
    write_outputs(args.output_dir, assets, risk_free, result)
    print(pd.read_csv(args.output_dir / "factor_performance.csv", index_col=0).round(4).to_string())


if __name__ == "__main__":
    main()
