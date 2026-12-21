"""Walk-forward test of the receding-horizon controller with horizon risk budgets.

At each decision date d, every strategy uses only the returns before d. The
mode model is refit every 252 days on the 2,520 days before the refit date.
The strategy trades to its new exposure on day d and pays ``cost_rate`` on the
traded gross exposure. Between decision dates, the exposures drift with the
returns of the assets.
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

from .factor_experiment import horizon_statistics, performance
from utils.horizon_plots import plot_horizon_densities
from .mode_filter import ModeFilter
from .mode_model import ModeModelConfig, fit_mode_factor_model
from utils.portfolio_behavior import SHORT_NAMES, strategy_colors, write_behavior_outputs
from .real_data import load_factor_universe
from utils.report_tables import horizon_bootstrap
from .spectral_controller import (
    TRADING_DAYS,
    ControllerConfig,
    RiskForecast,
    SpectralController,
    _stacked,
    drift,
    model_forecast,
    periodogram_forecast,
)

WINDOW_LENGTH = 2520
DECIDE_EVERY = 21
REFIT_EVERY = 252
SPLIT_YEAR = 2001
EVALUATION_HORIZONS = (1, 21, 252)
HORIZONS = (1, 5, 21, 63, 126, 252)
SHAPED = {1: 0.12, 21: 0.10, 252: 0.08}
FLAT = {1: 0.10, 21: 0.10, 252: 0.10}
EXAMPLE_DATES = ("2006-06-30", "2008-10-31")
RETURN_TARGET = 0.08
SHAPE_DAILY_BUDGET = 0.12


@dataclass(frozen=True)
class StrategySpec:
    """One strategy. ``kind`` is "controller", "market", or "fixed".

    A "fixed" strategy rebalances to ``weights`` at every decision date.
    """

    kind: str
    config: ControllerConfig | None = None
    forecast: str = "mode"
    shrinkage: float = 0.0
    weights: Mapping[str, float] | None = None
    filtered: bool = False
    filter_parts: str = "both"  # "both", "mean", or "risk"


STRATEGIES: dict[str, StrategySpec] = {
    "Market": StrategySpec("market"),
    "60/40": StrategySpec("fixed", weights={"Mkt-RF": 0.6, "Bond10": 0.4}),
    "Static, 1-day budget": StrategySpec("controller", ControllerConfig({1: 0.10}, static=True)),
    "Static flat": StrategySpec("controller", ControllerConfig(FLAT, static=True)),
    "Static shaped": StrategySpec("controller", ControllerConfig(SHAPED, static=True)),
    "MPC flat": StrategySpec("controller", ControllerConfig(FLAT)),
    "MPC shaped": StrategySpec("controller", ControllerConfig(SHAPED)),
    "Static shaped, periodogram": StrategySpec("controller", ControllerConfig(SHAPED, static=True), forecast="periodogram"),
    "Min 1-day risk": StrategySpec(
        "controller", ControllerConfig({1: SHAPE_DAILY_BUDGET}, shape_weights={1: 1.0}, return_target=RETURN_TARGET)
    ),
    "Min 252-day risk": StrategySpec(
        "controller", ControllerConfig({1: SHAPE_DAILY_BUDGET}, shape_weights={252: 1.0}, return_target=RETURN_TARGET)
    ),
    "Min 252-day risk, s = 0.5": StrategySpec(
        "controller",
        ControllerConfig({1: SHAPE_DAILY_BUDGET}, shape_weights={252: 1.0}, return_target=RETURN_TARGET),
        shrinkage=0.5,
    ),
}
# Each filtered controller is the named controller with the forecast conditional on the filtered mode states.
FILTERED_PAIRS = {
    "MPC shaped, filtered": "MPC shaped",
    "Min 1-day risk, filtered": "Min 1-day risk",
    "Min 252-day risk, filtered": "Min 252-day risk",
    "Min 1-day risk, filtered mean only": "Min 1-day risk",
    "Min 1-day risk, filtered risk only": "Min 1-day risk",
}
for _filtered, _base in FILTERED_PAIRS.items():
    _parts = "mean" if _filtered.endswith("mean only") else "risk" if _filtered.endswith("risk only") else "both"
    STRATEGIES[_filtered] = StrategySpec("controller", STRATEGIES[_base].config, filtered=True, filter_parts=_parts)
FILTERED_STRATEGIES = tuple(FILTERED_PAIRS)
BUDGET_STRATEGIES = tuple(
    name
    for name, spec in STRATEGIES.items()
    if (spec.config is None or not spec.config.shape_weights) and name not in FILTERED_STRATEGIES
)
SHAPE_STRATEGIES = tuple(name for name in STRATEGIES if name not in BUDGET_STRATEGIES and name not in FILTERED_STRATEGIES)
PREDICTION_HORIZONS = (21, 252)


@dataclass(frozen=True)
class ControlResult:
    """Daily excess returns, the decisions, and the ex-ante risk of each decision."""

    excess_returns: pd.DataFrame
    decisions: pd.DataFrame
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)


def plan_volatility(forecast: RiskForecast, plan: np.ndarray, horizons: tuple[int, ...], block_length: int) -> dict[int, float]:
    """Return the annualized model volatility of the h-day sum from now under ``plan``."""

    result = {}
    for horizon in horizons:
        if horizon == 1:
            variance = plan[0] @ forecast.next_day @ plan[0]
        else:
            count = horizon // block_length
            stacked = plan[:count].ravel()
            variance = stacked @ _stacked(forecast.block_covariance[:count, :count]) @ stacked
        result[horizon] = float(np.sqrt(max(variance, 0.0) * TRADING_DAYS / horizon))
    return result


def run_control_backtest(
    assets: pd.DataFrame,
    strategies: Mapping[str, StrategySpec] = STRATEGIES,
    *,
    window_length: int = WINDOW_LENGTH,
    decide_every: int = DECIDE_EVERY,
    refit_every: int = REFIT_EVERY,
    cost_rate: float = 0.001,
    market_column: str = "Mkt-RF",
    market_volatility: float = 0.10,
    model_config: ModeModelConfig = ModeModelConfig(),
) -> ControlResult:
    """Run the causal walk-forward test of every strategy."""

    values = assets.to_numpy(float)
    n_days, size = values.shape
    configs = [spec.config for spec in strategies.values() if spec.config is not None]
    if not configs:
        raise ValueError("the test needs at least one controller")
    base = configs[0]
    if any(c.blocks != base.blocks or c.block_length != base.block_length for c in configs):
        raise ValueError("all controllers must share the plan blocks")
    controllers = {name: SpectralController(spec.config, size) for name, spec in strategies.items() if spec.kind == "controller"}
    market = list(assets.columns).index(market_column)
    current = {name: np.zeros(size) for name in strategies}
    returns = {name: np.zeros(n_days - window_length) for name in strategies}
    rows, predictions = [], []
    model = None
    mode_filter = None
    needs_filter = any(spec.filtered for spec in strategies.values())
    for day in range(window_length, n_days, decide_every):
        if model is None or (day - window_length) % refit_every == 0:
            model = fit_mode_factor_model(values[day - window_length : day], model_config)
            mode_filter = ModeFilter.from_decomposition(model.decomposition) if needs_filter else None
        history = values[max(0, day - 2 * window_length) : day]
        forecast = model_forecast(model, history, base)
        forecasts = {(0.0, False): forecast}
        if needs_filter:
            filtered = model_forecast(model, history, base, mode_filter=mode_filter)
            forecasts[(0.0, True)] = filtered
            unconditional = forecast.means_by_block(base.blocks, base.block_length)
            for horizon in PREDICTION_HORIZONS:
                count = horizon // base.block_length
                deviation = (filtered.block_means[:count] - unconditional[:count]).sum(axis=0)
                baseline = unconditional[:count].sum(axis=0)
                end = day + horizon
                realized = values[day:end].sum(axis=0) if end <= n_days else np.full(size, np.nan)
                for column, pred, base_value, real in zip(assets.columns, deviation, baseline, realized):
                    predictions.append(
                        {"date": assets.index[day], "asset": column, "horizon": horizon, "predicted": pred, "baseline": base_value, "realized": real}
                    )
        periodogram = None
        stop = min(day + decide_every, n_days)
        for name, spec in strategies.items():
            if spec.kind == "market":
                plan = np.zeros((base.blocks, size))
                plan[:, market] = market_volatility / np.sqrt(TRADING_DAYS * forecast.next_day[market, market])
                status = "fixed"
            elif spec.kind == "fixed":
                weights = np.array([spec.weights.get(column, 0.0) for column in assets.columns])
                plan = np.tile(weights, (base.blocks, 1))
                status = "fixed"
            elif spec.forecast == "periodogram":
                if periodogram is None:
                    periodogram = periodogram_forecast(values[day - window_length : day], spec.config)
                solution = controllers[name].solve(periodogram, current[name])
                plan, status = solution.plan, solution.status
            else:
                key = (spec.shrinkage, spec.filtered) if spec.filter_parts == "both" else (spec.shrinkage, spec.filter_parts)
                if key not in forecasts:
                    forecasts[key] = model_forecast(
                        model,
                        history,
                        base,
                        shrinkage=spec.shrinkage,
                        mode_filter=mode_filter if spec.filtered else None,
                        conditional_mean=spec.filter_parts in ("both", "mean"),
                        conditional_risk=spec.filter_parts in ("both", "risk"),
                    )
                solution = controllers[name].solve(forecasts[key], current[name])
                plan, status = solution.plan, solution.status
            shortfall = solution.shortfall if spec.kind == "controller" else 0.0
            target = plan[0]
            traded = np.abs(target - current[name]).sum()
            exposure = target.copy()
            for index in range(day, stop):
                returns[name][index - window_length] = exposure @ values[index]
                exposure = drift(exposure, values[index])
            returns[name][day - window_length] -= cost_rate * traded
            current[name] = exposure
            rows.append(
                {
                    "date": assets.index[day],
                    "strategy": name,
                    "status": status,
                    "shortfall": shortfall,
                    "traded": traded,
                    "gross": float(np.abs(target).sum()),
                    "planned_gross_last": float(np.abs(plan[-1]).sum()),
                    **{f"x_{column}": value for column, value in zip(assets.columns, target)},
                    **{
                        f"ex_ante_{h}": value
                        for h, value in plan_volatility(forecast, plan, EVALUATION_HORIZONS, base.block_length).items()
                    },
                }
            )
    excess = pd.DataFrame(returns, index=assets.index[window_length:])
    return ControlResult(excess, pd.DataFrame(rows), pd.DataFrame(predictions))


def filter_period_table(excess: pd.DataFrame, split_year: int = SPLIT_YEAR) -> pd.DataFrame:
    """Return the return, Sharpe ratio, 1- and 252-day volatility, and VR(252) of the filtered pairs by period."""

    names = list(dict.fromkeys([name for pair in FILTERED_PAIRS.items() for name in pair[::-1]]))
    names = [name for name in names if name in excess.columns]
    rows = []
    for label, part in ((f"<{split_year}", excess[excess.index.year < split_year]), (f">={split_year}", excess[excess.index.year >= split_year])):
        frame = part[names]
        cumulative = frame.cumsum()
        year = (cumulative - cumulative.shift(TRADING_DAYS)).dropna()
        for name in names:
            rows.append(
                {
                    "strategy": name,
                    "period": label,
                    "Ret.": 100 * TRADING_DAYS * frame[name].mean(),
                    "SR": np.sqrt(TRADING_DAYS) * frame[name].mean() / frame[name].std(),
                    "$\\sigma$ 1": 100 * np.sqrt(TRADING_DAYS) * frame[name].std(),
                    "$\\sigma$ 252": 100 * year[name].std(),
                    "VR 252": year[name].var() / (TRADING_DAYS * frame[name].var()),
                }
            )
    return pd.DataFrame(rows)


def prediction_skill(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return the out-of-sample skill of the conditional mean of the filter, by horizon and asset.

    The benchmark is the unconditional mean (baseline). R2 is
    1 - sum (y - baseline - predicted)^2 / sum (y - baseline)^2 in percent. Slope is
    the regression slope of y - baseline on predicted; a calibrated forecast has 1.
    """

    rows = []
    frame = predictions.dropna(subset=["realized"])
    groups = [*frame.groupby(["horizon", "asset"], sort=False), *(((h, "Pooled"), g) for h, g in frame.groupby("horizon"))]
    for (horizon, asset), part in groups:
        surprise = part["realized"] - part["baseline"]
        error = surprise - part["predicted"]
        slope = np.polyfit(part["predicted"], surprise, 1)[0] if part["predicted"].std() > 0 else np.nan
        rows.append(
            {
                "horizon": horizon,
                "asset": asset,
                "R2": 100 * (1.0 - (error**2).sum() / (surprise**2).sum()),
                "Corr.": float(np.corrcoef(part["predicted"], surprise)[0, 1]),
                "Slope": slope,
                "SD pred.": 100 * part["predicted"].std(),
                "SD surprise": 100 * surprise.std(),
            }
        )
    return pd.DataFrame(rows)


def realized_forward_ratios(result: ControlResult, horizons: tuple[int, ...] = EVALUATION_HORIZONS, split_year: int = SPLIT_YEAR) -> pd.DataFrame:
    """Return sqrt(mean(R^2 / ex-ante variance)) of the h-day return after each decision date.

    The realized return includes the later decisions of the strategy. The value
    1 means that the ex-ante plan risk is calibrated.
    """

    cumulative = pd.concat([pd.DataFrame(0.0, index=[0], columns=result.excess_returns.columns), result.excess_returns.cumsum().reset_index(drop=True)])
    cumulative = cumulative.reset_index(drop=True)
    positions = {date: index for index, date in enumerate(result.excess_returns.index)}
    rows = []
    for name, group in result.decisions.groupby("strategy", sort=False):
        for horizon in horizons:
            starts = np.array([positions[date] for date in group["date"]])
            valid = starts + horizon <= len(result.excess_returns)
            realized = cumulative[name].to_numpy()[starts[valid] + horizon] - cumulative[name].to_numpy()[starts[valid]]
            variance = group[f"ex_ante_{horizon}"].to_numpy()[valid] ** 2 * horizon / TRADING_DAYS
            z = realized**2 / np.maximum(variance, 1e-14)
            years = pd.DatetimeIndex(group["date"].to_numpy()[valid]).year
            for label, mask in (("All", np.ones_like(z, dtype=bool)), (f"<{split_year}", years < split_year), (f">={split_year}", years >= split_year)):
                rows.append({"strategy": name, "horizon": horizon, "period": label, "ratio": float(np.sqrt(z[mask].mean()))})
    return pd.DataFrame(rows)


def budget_table(result: ControlResult, strategies: Mapping[str, StrategySpec], split_year: int = SPLIT_YEAR) -> pd.DataFrame:
    """Return realized volatility over the budget for each controller, horizon, and period."""

    rows = []
    excess = result.excess_returns
    periods = {"All": excess, f"<{split_year}": excess[excess.index.year < split_year], f">={split_year}": excess[excess.index.year >= split_year]}
    for label, part in periods.items():
        volatility, _ = horizon_statistics(part, EVALUATION_HORIZONS)
        for name, spec in strategies.items():
            if spec.config is None:
                continue
            for horizon, limit in spec.config.budgets.items():
                rows.append({"strategy": name, "period": label, "horizon": horizon, "ratio": float(volatility.loc[name, horizon] / limit)})
    return pd.DataFrame(rows)


def summary_table(result: ControlResult, risk_free: pd.Series) -> pd.DataFrame:
    """Return the performance, the realized volatility by horizon, and the turnover of each strategy."""

    stats = performance(result.excess_returns, risk_free)
    volatility, tail = horizon_statistics(result.excess_returns, EVALUATION_HORIZONS)
    years = len(result.excess_returns) / TRADING_DAYS
    turnover = result.decisions.groupby("strategy", sort=False)["traded"].sum() / years
    gross = result.decisions.groupby("strategy", sort=False)["gross"].mean()
    frame = pd.DataFrame(
        {
            "Return": 100 * stats["excess_return"],
            "Sharpe": stats["sharpe"],
            **{f"Vol {h} d": 100 * volatility[h] for h in EVALUATION_HORIZONS},
            "Ratio 252/1": volatility[252] / volatility[1],
            "252 d 5%": 100 * tail[252],
            "Max DD": 100 * stats["max_drawdown"],
            "Gross": gross,
            "Turnover": turnover,
        }
    )
    return frame


def example_plans(assets: pd.DataFrame, dates: tuple[str, ...] = EXAMPLE_DATES) -> pd.DataFrame:
    """Return the planned gross exposure by block for the shaped controllers on ``dates``."""

    values = assets.to_numpy(float)
    rows = []
    for date in dates:
        day = assets.index.get_indexer([pd.Timestamp(date)], method="pad")[0]
        fit_day = WINDOW_LENGTH + REFIT_EVERY * ((day - WINDOW_LENGTH) // REFIT_EVERY)
        model = fit_mode_factor_model(values[fit_day - WINDOW_LENGTH : fit_day])
        history = values[max(0, day - 2 * WINDOW_LENGTH) : day]
        for name in ("MPC shaped", "Static shaped"):
            config = STRATEGIES[name].config
            forecast = model_forecast(model, history, config)
            solution = SpectralController(config, values.shape[1]).solve(forecast, np.zeros(values.shape[1]))
            market_volatility = np.sqrt(TRADING_DAYS * forecast.block_daily[:, 0, 0])
            for block, exposure in enumerate(solution.plan):
                rows.append(
                    {
                        "date": str(assets.index[day].date()),
                        "strategy": name,
                        "block": block + 1,
                        "gross": float(np.abs(exposure).sum()),
                        "market_volatility": float(market_volatility[block]),
                    }
                )
    return pd.DataFrame(rows)


def _colors(names: list[str]) -> dict[str, str]:
    return strategy_colors(names)


def _write_figures(output: Path, result: ControlResult, plans: pd.DataFrame) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    colors = _colors(list(result.excess_returns.columns))
    names = [name for name in result.excess_returns.columns if name in BUDGET_STRATEGIES]
    _write_shape_figure(figures / "control_shape_volatility.pdf", result, colors)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, period, part in (
        (axes[0], f"before {SPLIT_YEAR}", result.excess_returns[result.excess_returns.index.year < SPLIT_YEAR]),
        (axes[1], f"from {SPLIT_YEAR}", result.excess_returns[result.excess_returns.index.year >= SPLIT_YEAR]),
    ):
        part_volatility, _ = horizon_statistics(part, HORIZONS)
        for name in names:
            axis.plot(HORIZONS, 100 * part_volatility.loc[name], marker="o", markersize=3, color=colors[name], label=name)
        for horizon, limit in SHAPED.items():
            axis.plot([horizon], [100 * limit], marker="_", markersize=14, color="black")
        axis.set_xscale("log")
        axis.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
        axis.set_xlabel("Horizon (days)")
        axis.set_ylabel("Annualized volatility (percent)")
        axis.set_title(f"Realized volatility, {period}", fontsize=9)
        axis.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    fig.savefig(figures / "control_horizon_volatility.pdf")
    plt.close(fig)

    cumulative = result.excess_returns.cumsum()
    shown = [name for name in names if name != "Static, 1-day budget"]
    plot_horizon_densities(
        {horizon: (cumulative - cumulative.shift(horizon)).dropna() for horizon in (1, 21, 252)},
        shown,
        colors,
        figures / "control_horizon_distributions.pdf",
        title="Densities of overlapping h-day excess returns, 1973 to 2026",
    )

    decisions = result.decisions
    fig, axis = plt.subplots(figsize=(10, 3.4))
    for name in ("MPC shaped", "Static shaped", "MPC flat"):
        series = decisions[decisions["strategy"] == name].set_index("date")["gross"]
        axis.plot(series.index, series.to_numpy(), color=colors[name], linewidth=1.0, label=name)
    axis.set_ylabel("Gross exposure")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(figures / "control_gross.pdf")
    plt.close(fig)

    _write_plan_figure(figures / "control_plans.pdf", plans)

    cumulative = result.excess_returns[list(SHAPE_STRATEGIES)].cumsum()
    plot_horizon_densities(
        {horizon: (cumulative - cumulative.shift(horizon)).dropna() for horizon in (1, 21, 252)},
        list(SHAPE_STRATEGIES),
        colors,
        figures / "control_shape_distributions.pdf",
        title="Densities of overlapping h-day excess returns of the shape controllers, 1973 to 2026",
    )


def _write_shape_figure(path: Path, result: ControlResult, colors: dict[str, str]) -> None:
    """Plot the realized volatility by horizon of the shape controllers before and from the split year."""

    excess = result.excess_returns[list(SHAPE_STRATEGIES)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    periods = (
        ("1973 to 2026", excess),
        (f"before {SPLIT_YEAR}", excess[excess.index.year < SPLIT_YEAR]),
        (f"from {SPLIT_YEAR}", excess[excess.index.year >= SPLIT_YEAR]),
    )
    for axis, (label, part) in zip(axes, periods):
        volatility, _ = horizon_statistics(part, HORIZONS)
        for name in SHAPE_STRATEGIES:
            axis.plot(HORIZONS, 100 * volatility.loc[name], marker="o", markersize=3, color=colors[name], label=name)
        axis.set_xscale("log")
        axis.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
        axis.set_xlabel("Horizon (days)", fontsize=8)
        axis.set_title(label, fontsize=9)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Annualized volatility (percent)", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    fig.savefig(path)
    plt.close(fig)


def _write_plan_figure(path: Path, plans: pd.DataFrame) -> None:
    """Plot the planned gross exposure and the Mkt-RF volatility forecast by block, with one legend below."""

    dates = list(dict.fromkeys(plans["date"]))
    fig, axes = plt.subplots(1, len(dates), figsize=(10, 3.7))
    handles, labels = [], []
    for axis, date in zip(np.atleast_1d(axes), dates):
        part = plans[plans["date"] == date]
        for name, style in (("MPC shaped", "-"), ("Static shaped", "--")):
            series = part[part["strategy"] == name]
            axis.plot(series["block"], series["gross"], style, marker="o", markersize=3, color="black", label=f"{name}: gross exposure")
        twin = axis.twinx()
        market = part[part["strategy"] == "MPC shaped"]
        twin.plot(market["block"], 100 * market["market_volatility"], color="#b03a2e", linewidth=1.2, label="Mkt-RF volatility forecast")
        twin.set_ylabel("Mkt-RF volatility (percent)", color="#b03a2e", fontsize=8)
        axis.set_xlabel("Plan block (21 days)")
        axis.set_ylabel("Gross exposure", fontsize=8)
        axis.set_title(f"Plan on {date}", fontsize=9)
        axis.grid(alpha=0.25)
        if not handles:
            first, second = axis.get_legend_handles_labels(), twin.get_legend_handles_labels()
            handles, labels = first[0] + second[0], first[1] + second[1]
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    fig.savefig(path)
    plt.close(fig)


def _latex(frame: pd.DataFrame, path: Path, digits: int) -> None:
    frame = frame.rename(index=SHORT_NAMES)
    frame.index.names = [None] * frame.index.nlevels
    frame.to_latex(path, escape=False, float_format=f"%.{digits}f", na_rep="--", multicolumn_format="c", multirow=False)


def write_tables(output: Path) -> None:
    """Write the LaTeX tables of the report from the CSV files in ``output``."""

    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(output / "control_summary.csv", index_col=0)
    short = {
        "Return": "Ret.",
        "Sharpe": "SR",
        "Vol 1 d": "$\\sigma$ 1",
        "Vol 21 d": "$\\sigma$ 21",
        "Vol 252 d": "$\\sigma$ 252",
        "Ratio 252/1": "252/1",
        "252 d 5%": "Q5",
        "Max DD": "DD",
        "Gross": "Gross",
        "Turnover": "Turn.",
    }
    _latex(summary.rename(columns=short), tables / "control_summary.tex", 2)
    budgets = pd.read_csv(output / "control_budgets.csv")
    _latex(budgets.pivot_table(index="strategy", columns=["horizon", "period"], values="ratio", sort=False), tables / "control_budgets.tex", 2)
    ratios = pd.read_csv(output / "control_ex_ante.csv")
    _latex(ratios.pivot_table(index="strategy", columns=["horizon", "period"], values="ratio", sort=False), tables / "control_ex_ante.tex", 2)
    for name in ("control_bootstrap_flat", "control_bootstrap_static", "control_bootstrap_shape", "control_bootstrap_filter"):
        frame = pd.read_csv(output / f"{name}.csv", header=[0, 1], index_col=0)
        compact = pd.DataFrame(
            {
                f"{h} d": [f"{row[(h, 'difference')]:+.2f} [{row[(h, 'low')]:+.2f}, {row[(h, 'high')]:+.2f}]" for _, row in frame.iterrows()]
                for h in frame.columns.get_level_values(0).unique()
            },
            index=frame.index,
        )
        compact = compact.rename(index=SHORT_NAMES)
        compact.index.name = None
        compact.to_latex(tables / f"{name}.tex", escape=False)
    status = pd.read_csv(output / "control_status.csv", index_col=0)
    _latex(status, tables / "control_status.tex", 0)
    periods = pd.read_csv(output / "control_filter_periods.csv")
    _latex(periods.pivot_table(index="strategy", columns="period", values=["$\\sigma$ 252", "VR 252", "Ret."], sort=False).swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False), tables / "control_filter_periods.tex", 2)
    skill = pd.read_csv(output / "control_prediction_skill.csv")
    _latex(skill.pivot_table(index="asset", columns="horizon", values=["R2", "Corr.", "Slope"], sort=False).swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False), tables / "control_prediction_skill.tex", 2)
    shortfall = pd.read_csv(output / "control_shortfall.csv", index_col=0)
    _latex(shortfall, tables / "control_shortfall.tex", 3)


def write_outputs(output: Path, result: ControlResult, risk_free: pd.Series, plans: pd.DataFrame) -> None:
    """Write the CSV files, the figures, and the LaTeX tables."""

    output.mkdir(parents=True, exist_ok=True)
    result.excess_returns.to_csv(output / "control_excess_returns.csv")
    result.decisions.to_csv(output / "control_decisions.csv", index=False)
    summary_table(result, risk_free).to_csv(output / "control_summary.csv")
    budget_table(result, STRATEGIES).to_csv(output / "control_budgets.csv", index=False)
    realized_forward_ratios(result).to_csv(output / "control_ex_ante.csv", index=False)
    plans.to_csv(output / "control_plans.csv", index=False)
    controllers = [name for name, spec in STRATEGIES.items() if spec.kind == "controller"]
    pairs = {
        "control_bootstrap_flat": (["MPC flat", "MPC shaped"], "MPC flat"),
        "control_bootstrap_static": (["Static shaped", "MPC shaped"], "Static shaped"),
        "control_bootstrap_shape": (list(SHAPE_STRATEGIES), "Min 1-day risk"),
    }
    for name, (columns, benchmark) in pairs.items():
        frame = horizon_bootstrap(result.excess_returns[columns], benchmark, horizons=EVALUATION_HORIZONS)
        frame.loc[[c for c in columns if c != benchmark]].to_csv(output / f"{name}.csv")
    filtered = [
        horizon_bootstrap(result.excess_returns[[base, name]], base, horizons=EVALUATION_HORIZONS).loc[[name]]
        for name, base in FILTERED_PAIRS.items()
        if name in result.excess_returns
    ]
    if filtered:
        pd.concat(filtered).to_csv(output / "control_bootstrap_filter.csv")
        filter_period_table(result.excess_returns).to_csv(output / "control_filter_periods.csv", index=False)
    if not result.predictions.empty:
        result.predictions.to_csv(output / "control_predictions.csv", index=False)
        prediction_skill(result.predictions).to_csv(output / "control_prediction_skill.csv", index=False)
    counts = result.decisions.groupby(["strategy", "status"]).size().unstack(fill_value=0).reindex(controllers)
    counts.to_csv(output / "control_status.csv")
    shape = result.decisions[result.decisions["strategy"].isin(SHAPE_STRATEGIES)]
    shortfall = shape.groupby("strategy", sort=False)["shortfall"].agg(
        share=lambda values: float((values > 1e-4).mean()), mean="mean", largest="max"
    )
    shortfall.to_csv(output / "control_shortfall.csv")
    _write_figures(output, result, plans)
    write_tables(output)
    write_behavior_outputs(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--start", default="1963-07-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--cache-dir", default="data/real_cache")
    args = parser.parse_args()
    assets, risk_free = load_factor_universe(start=args.start, end=args.end, cache_dir=args.cache_dir)
    result = run_control_backtest(assets)
    plans = example_plans(assets)
    write_outputs(args.output_dir, result, risk_free, plans)
    print(pd.read_csv(args.output_dir / "control_summary.csv", index_col=0).round(2).to_string())


if __name__ == "__main__":
    main()
