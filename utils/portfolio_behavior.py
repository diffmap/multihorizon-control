"""Descriptive statistics of the portfolio behavior of the control strategies.

The module reads the outputs of ``control_experiment`` (the daily excess returns
and the decisions) and writes tables and figures. It does not run the backtest.
An h-day return is the sum of h daily excess returns, as in the rest of the
experiment. Drawdowns use the compounded excess wealth prod(1 + r_t).

Run from the project root:

    python -m utils.portfolio_behavior --output-dir outputs/archive/comparisons
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from multihorizon_control.factor_experiment import band_shares
from utils.horizon_plots import plot_horizon_densities
from multihorizon_control.spectral_controller import TRADING_DAYS

SPLIT_YEAR = 2001
DISTRIBUTION_HORIZONS = (1, 21, 63, 252)
PROFILE_HORIZONS = (5, 21, 63, 126, 252)
ROLLING_WINDOW = 252
RATIO_WINDOW = 756
BENCHMARK = "60/40"
# Shorter row labels for the LaTeX tables. The CSV files keep the full names.
SHORT_NAMES = {
    "Static shaped, periodogram": "Static shaped, pgram",
    "Min 252-day risk, s = 0.5": "Min 252-day, $s = 0.5$",
    "Min 1-day risk, filtered mean only": "Min 1-day, filt. mean",
    "Min 1-day risk, filtered risk only": "Min 1-day, filt. risk",
}
FOCUS = (
    "60/40",
    "Market",
    "Static, 1-day budget",
    "MPC flat",
    "MPC shaped",
    "Min 1-day risk",
    "Min 252-day risk",
)
EXPOSURE_STRATEGIES = ("MPC shaped", "Min 1-day risk", "Min 252-day risk")


def horizon_sums(excess: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return the overlapping sums of ``horizon`` daily returns, dated at the last day."""

    cumulative = excess.cumsum()
    if horizon == 1:
        return excess
    return (cumulative - cumulative.shift(horizon)).dropna()


def distribution_table(excess: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return the moments, the quantiles, and the loss probability of the h-day returns in percent."""

    sums = 100 * horizon_sums(excess, horizon)
    quantiles = sums.quantile([0.01, 0.05, 0.5, 0.95, 0.99])
    return pd.DataFrame(
        {
            "Mean": sums.mean(),
            "SD": sums.std(),
            "Skew": sums.apply(lambda column: stats.skew(column.dropna())),
            "Kurt": sums.apply(lambda column: stats.kurtosis(column.dropna())),
            "Q1": quantiles.loc[0.01],
            "Q5": quantiles.loc[0.05],
            "Q50": quantiles.loc[0.5],
            "Q95": quantiles.loc[0.95],
            "Q99": quantiles.loc[0.99],
            "P(<0)": 100 * (sums < 0).mean(),
        }
    )


def drawdown(excess: pd.DataFrame) -> pd.DataFrame:
    """Return the drawdown of the compounded excess wealth, as a negative fraction."""

    wealth = (1.0 + excess).cumprod()
    return wealth / wealth.cummax() - 1.0


def longest_spell(below: pd.Series) -> int:
    """Return the length of the longest run of True values."""

    values = below.to_numpy(bool)
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def path_table(excess: pd.DataFrame) -> pd.DataFrame:
    """Return the calendar statistics and the drawdown statistics of each strategy."""

    years = excess.groupby(excess.index.year).sum()
    # The first and the last calendar year are partial, so they are excluded.
    years = years.iloc[1:-1]
    months = excess.groupby([excess.index.year, excess.index.month]).sum()
    downside = np.sqrt(TRADING_DAYS * (np.minimum(excess, 0.0) ** 2).mean())
    annual = TRADING_DAYS * excess.mean()
    losses = drawdown(excess)
    below = losses < 0.0
    return pd.DataFrame(
        {
            "Pos. yr": 100 * (years > 0).mean(),
            "Worst yr": 100 * years.min(),
            "Best yr": 100 * years.max(),
            "Pos. mo": 100 * (months > 0).mean(),
            "Sortino": annual / downside,
            "Calmar": annual / -losses.min(),
            "Long DD": below.apply(longest_spell) / TRADING_DAYS,
            "DD10": 100 * (losses < -0.10).mean(),
        }
    )


def variance_ratio(excess: pd.DataFrame, horizon: int) -> pd.Series:
    """Return Var(h-day sum) / (h Var(daily return)) of each strategy."""

    return horizon_sums(excess, horizon).var() / (horizon * excess.var())


def spectral_table(excess: pd.DataFrame) -> pd.DataFrame:
    """Return the realized variance ratios and the realized band shares of the variance in percent."""

    ratios = pd.DataFrame({f"VR {h}": variance_ratio(excess, h) for h in PROFILE_HORIZONS})
    shares = 100 * band_shares(excess)
    shares.columns = [f"{name} \\%" for name in shares.columns]
    return pd.concat([ratios, shares], axis=1)


def exposure_table(decisions: pd.DataFrame) -> pd.DataFrame:
    """Return the mean exposure per asset, the gross exposure, and the effective number of assets."""

    columns = [column for column in decisions.columns if column.startswith("x_")]
    weights = decisions[columns].abs()
    shares = weights.div(weights.sum(axis=1).replace(0.0, np.nan), axis=0)
    frame = decisions[["strategy"]].copy()
    frame[[column[2:] for column in columns]] = decisions[columns].to_numpy()
    frame["Gross"] = decisions["gross"]
    frame["Eff. N"] = 1.0 / (shares**2).sum(axis=1)
    return frame.groupby("strategy", sort=False).mean()


def rolling_frame(excess: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return the trailing 1-year return, the rolling 1-year volatility, and the rolling 3-year VR(21)."""

    sums = horizon_sums(excess, 21)
    ratio = sums.rolling(RATIO_WINDOW).var() / (21 * excess.rolling(RATIO_WINDOW).var())
    return {
        "Trailing 252-day return (percent)": 100 * excess.rolling(ROLLING_WINDOW).sum(),
        "Rolling 1-year volatility of daily returns (percent)": 100 * np.sqrt(TRADING_DAYS) * excess.rolling(ROLLING_WINDOW).std(),
        "Rolling 3-year variance ratio VR(21)": ratio,
    }


def strategy_colors(names: list[str]) -> dict[str, str]:
    """Return one color per strategy: black for the benchmark, then the tab10 and Dark2 colors in order."""

    others = [name for name in names if name != BENCHMARK]
    palette = list(plt.get_cmap("tab10").colors) + list(plt.get_cmap("Dark2").colors)
    if len(others) > len(palette):
        raise ValueError(f"at most {len(palette)} strategies have a color")
    colors = dict(zip(others, palette))
    if BENCHMARK in names:
        colors[BENCHMARK] = "black"
    return colors


_colors = strategy_colors


def scaled_to_benchmark(excess: pd.DataFrame, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """Scale each strategy by a constant so its daily volatility equals that of the benchmark.

    The scale is chosen ex post over the full sample. It does not change the
    Sharpe ratio, the skewness, the kurtosis, or the variance ratios. It only
    removes the difference in size, so the shapes of the distributions compare
    at equal daily risk.
    """

    return excess * (excess[benchmark].std() / excess.std())


def benchmark_table(excess: pd.DataFrame, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """Return the statistics of each strategy after scaling to the daily volatility of the benchmark."""

    scaled = scaled_to_benchmark(excess, benchmark)
    year = 100 * horizon_sums(scaled, 252)
    annual = 100 * TRADING_DAYS * scaled.mean()
    years = scaled.groupby(scaled.index.year).sum().iloc[1:-1]
    return pd.DataFrame(
        {
            "Scale": excess[benchmark].std() / excess.std(),
            "Ret.": annual,
            "Diff.": annual - annual[benchmark],
            "$\\sigma$ 252": year.std(),
            "Q1": year.quantile(0.01),
            "Q5": year.quantile(0.05),
            "P(<0)": 100 * (year < 0).mean(),
            "Worst yr": 100 * years.min(),
            "Max DD": 100 * drawdown(scaled).min(),
        }
    )


def _legend_below(fig: plt.Figure, axis: plt.Axes, columns: int = 3, space: float = 0.08) -> None:
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=columns, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0.0, space, 1.0, 1.0))


def write_figures(output: Path, excess: pd.DataFrame, decisions: pd.DataFrame) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    colors = _colors(list(excess.columns))
    focus = [name for name in FOCUS if name in excess.columns]
    shown = excess[focus]
    # Monthly points keep the time-series figures small.
    monthly = shown.index.to_series().groupby([shown.index.year, shown.index.month]).last().to_numpy()

    wealth = (1.0 + shown).cumprod()
    losses = drawdown(shown)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": (2, 1)})
    for name in focus:
        axes[0].plot(wealth.loc[monthly, name], color=colors[name], linewidth=1.0, label=name)
        axes[1].plot(100 * losses.loc[monthly, name], color=colors[name], linewidth=0.8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Excess wealth (log scale)")
    axes[1].set_ylabel("Drawdown (percent)")
    for axis in axes:
        axis.grid(alpha=0.25)
    _legend_below(fig, axes[0], space=0.07)
    fig.savefig(figures / "behavior_wealth.pdf")
    plt.close(fig)

    if BENCHMARK in shown.columns:
        _write_benchmark_figures(figures, shown, colors, monthly)

    rolling = rolling_frame(shown)
    fig, axes = plt.subplots(len(rolling), 1, figsize=(10, 7.2), sharex=True)
    for axis, (label, frame) in zip(axes, rolling.items()):
        for name in focus:
            axis.plot(frame.loc[monthly, name], color=colors[name], linewidth=0.8, label=name)
        axis.set_title(label, fontsize=9)
        axis.grid(alpha=0.25)
    axes[0].axhline(0.0, color="black", linewidth=0.6)
    axes[2].axhline(1.0, color="black", linewidth=0.6)
    _legend_below(fig, axes[0], space=0.06)
    fig.savefig(figures / "behavior_rolling.pdf")
    plt.close(fig)

    plot_horizon_densities(
        {horizon: horizon_sums(shown, horizon) for horizon in DISTRIBUTION_HORIZONS},
        focus,
        colors,
        figures / "behavior_densities.pdf",
        title="Densities of overlapping h-day excess returns, 1973 to 2026",
    )

    fig, axes = plt.subplots(1, len(DISTRIBUTION_HORIZONS), figsize=(10, 3.8))
    for axis, horizon in zip(axes, DISTRIBUTION_HORIZONS):
        sums = 100 * horizon_sums(shown, horizon)
        for position, name in enumerate(focus):
            q = sums[name].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy()
            axis.vlines(position, q[0], q[6], color=colors[name], linewidth=0.8)
            axis.vlines(position, q[1], q[5], color=colors[name], linewidth=2.5)
            axis.vlines(position, q[2], q[4], color=colors[name], linewidth=6.0, label=name)
            axis.plot(position, q[3], marker="o", markersize=3, color="white")
        axis.axhline(0.0, color="black", linewidth=0.6)
        axis.set_xticks([])
        axis.set_title(f"{horizon}-day return (percent)", fontsize=9)
        axis.grid(alpha=0.25, axis="y")
    _legend_below(fig, axes[0], space=0.12)
    fig.savefig(figures / "behavior_quantiles.pdf")
    plt.close(fig)

    horizons = np.unique(np.round(np.geomspace(1, 252, 30)).astype(int))
    periods = (
        ("1973 to 2026", shown),
        (f"before {SPLIT_YEAR}", shown[shown.index.year < SPLIT_YEAR]),
        (f"from {SPLIT_YEAR}", shown[shown.index.year >= SPLIT_YEAR]),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for axis, (label, part) in zip(axes, periods):
        curve = pd.DataFrame({h: variance_ratio(part, h) for h in horizons})
        for name in focus:
            axis.plot(horizons, curve.loc[name], color=colors[name], linewidth=1.1, label=name)
        axis.axhline(1.0, color="black", linewidth=0.6)
        axis.set_xscale("log")
        axis.set_xticks(PROFILE_HORIZONS, [str(h) for h in PROFILE_HORIZONS])
        axis.set_xlabel("Horizon h (days)", fontsize=8)
        axis.set_title(label, fontsize=9)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Realized VR(h)")
    _legend_below(fig, axes[0], space=0.12)
    fig.savefig(figures / "behavior_variance_ratio.pdf")
    plt.close(fig)

    years = 100 * shown.groupby(shown.index.year).sum().iloc[1:-1]
    fig, axis = plt.subplots(figsize=(10, 2.9))
    limit = np.nanpercentile(np.abs(years.to_numpy()), 98)
    image = axis.imshow(years.T.to_numpy(), aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit)
    axis.set_yticks(range(len(focus)), focus, fontsize=8)
    ticks = [index for index, year in enumerate(years.index) if year % 5 == 0]
    axis.set_xticks(ticks, [str(years.index[index]) for index in ticks], fontsize=8)
    fig.colorbar(image, ax=axis, label="Calendar-year excess return (percent)", fraction=0.025)
    fig.tight_layout()
    fig.savefig(figures / "behavior_years.pdf")
    plt.close(fig)

    columns = [column for column in decisions.columns if column.startswith("x_")]
    asset_colors = dict(zip(columns, plt.get_cmap("Set2").colors))
    fig, axes = plt.subplots(len(EXPOSURE_STRATEGIES), 1, figsize=(10, 7.0), sharex=True, sharey=True)
    for axis, name in zip(axes, EXPOSURE_STRATEGIES):
        part = decisions[decisions["strategy"] == name].set_index("date")[columns]
        axis.stackplot(part.index, part.T.to_numpy(), colors=[asset_colors[c] for c in columns], labels=[c[2:] for c in columns], linewidth=0)
        axis.set_title(name, fontsize=9)
        axis.set_ylabel("Exposure", fontsize=8)
        axis.grid(alpha=0.25)
    _legend_below(fig, axes[0], columns=len(columns), space=0.04)
    fig.savefig(figures / "behavior_exposures.pdf")
    plt.close(fig)


BENCHMARK_PERIODS = (("1973--2000", None, 2001), ("2001--2009", 2001, 2010), ("2010--2026", 2010, None))


def benchmark_periods(excess: pd.DataFrame, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """Return the annual excess return minus that of the benchmark in percent, by period, at equal daily volatility."""

    scaled = scaled_to_benchmark(excess, benchmark)
    columns = {}
    for label, first, stop in BENCHMARK_PERIODS:
        years = scaled.index.year
        mask = (years >= (first or 0)) & (years < (stop or 10_000))
        annual = 100 * TRADING_DAYS * scaled[mask].mean()
        columns[label] = annual - annual[benchmark]
    return pd.DataFrame(columns)


def benchmark_year_table(excess: pd.DataFrame, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """Return the 252-day statistics of each strategy after scaling to the 252-day volatility of the benchmark."""

    year = horizon_sums(excess, 252)
    scale = year[benchmark].std() / year.std()
    scaled = 100 * year * scale
    return pd.DataFrame(
        {
            "Scale": scale,
            "Ret.": 100 * TRADING_DAYS * excess.mean() * scale,
            "Q1": scaled.quantile(0.01),
            "Q5": scaled.quantile(0.05),
            "P(<0)": 100 * (scaled < 0).mean(),
        }
    )


def _write_benchmark_figures(figures: Path, shown: pd.DataFrame, colors: dict[str, str], monthly: np.ndarray) -> None:
    """Plot the wealth relative to the benchmark, and the densities at the daily volatility of the benchmark."""

    others = [name for name in shown.columns if name != BENCHMARK]
    scaled = scaled_to_benchmark(shown)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True)
    for axis, frame, title in (
        (axes[0], shown, "Excess wealth relative to 60/40, as traded"),
        (axes[1], scaled, "Excess wealth relative to 60/40, each strategy scaled to the daily volatility of 60/40"),
    ):
        wealth = (1.0 + frame).cumprod()
        relative = wealth[others].div(wealth[BENCHMARK], axis=0)
        for name in others:
            axis.plot(relative.loc[monthly, name], color=colors[name], linewidth=1.0, label=name)
        axis.axhline(1.0, color="black", linewidth=0.8)
        axis.set_yscale("log")
        axis.set_title(title, fontsize=9)
        axis.set_ylabel("Wealth / 60/40 wealth", fontsize=8)
        axis.grid(alpha=0.25)
    _legend_below(fig, axes[0], space=0.07)
    fig.savefig(figures / "behavior_vs_benchmark.pdf")
    plt.close(fig)

    plot_horizon_densities(
        {horizon: horizon_sums(scaled, horizon) for horizon in DISTRIBUTION_HORIZONS},
        list(shown.columns),
        colors,
        figures / "behavior_densities_scaled.pdf",
        title="Densities of h-day excess returns, each strategy scaled to the daily volatility of 60/40",
    )


def _latex(frame: pd.DataFrame, path: Path, digits: int) -> None:
    frame = frame.rename(index=SHORT_NAMES)
    frame.index.name = None
    frame.columns = [str(column).replace("%", "\\%") if "\\%" not in str(column) else column for column in frame.columns]
    frame.to_latex(path, escape=False, float_format=f"%.{digits}f", na_rep="--")


def write_behavior_outputs(output: Path) -> None:
    """Read the control outputs in ``output`` and write the behavior CSV files, tables, and figures."""

    excess = pd.read_csv(output / "control_excess_returns.csv", index_col=0, parse_dates=True)
    decisions = pd.read_csv(output / "control_decisions.csv", parse_dates=["date"])
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for horizon in DISTRIBUTION_HORIZONS:
        frame = distribution_table(excess, horizon)
        frame.to_csv(output / f"behavior_distribution_{horizon}.csv")
        _latex(frame, tables / f"behavior_distribution_{horizon}.tex", 2)
    for name, frame, digits in (
        ("behavior_path", path_table(excess), 2),
        ("behavior_spectral", spectral_table(excess), 2),
        ("behavior_exposures", exposure_table(decisions), 2),
        *(
            (
                ("behavior_benchmark", benchmark_table(excess), 2),
                ("behavior_benchmark_periods", benchmark_periods(excess), 2),
                ("behavior_benchmark_year", benchmark_year_table(excess), 2),
            )
            if BENCHMARK in excess.columns
            else ()
        ),
    ):
        frame.to_csv(output / f"{name}.csv")
        _latex(frame, tables / f"{name}.tex", digits)
    write_figures(output, excess, decisions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    write_behavior_outputs(args.output_dir)
    print(pd.read_csv(args.output_dir / "behavior_path.csv", index_col=0).round(2).to_string())


if __name__ == "__main__":
    main()
