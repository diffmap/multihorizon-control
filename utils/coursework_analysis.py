"""Summaries for the factor-control coursework report."""

from __future__ import annotations

import numpy as np
import pandas as pd

from multihorizon_control.horizon_portfolio import frequency_covariances, horizon_risk_matrix

TRADING_DAYS = 252
DEFAULT_BANDS = {
    "high": (2.0, 16.0),
    "medium": (16.0, 64.0),
    "low": (64.0, float("inf")),
}


def summarize_performance(
    daily: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    rebalance_every: int = 21,
    trading_days: int = TRADING_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return absolute strategy metrics and benchmark-relative metrics."""

    observations = len(daily)
    if observations == 0 or decisions.empty:
        raise ValueError("daily returns and controller decisions must not be empty")
    if rebalance_every < 1 or trading_days < 1:
        raise ValueError("rebalance_every and trading_days must be positive")

    risk_free = daily["risk_free_return"]
    strategies = {
        "Controller": (daily["portfolio_return"], daily["portfolio_wealth"]),
        "60/40 benchmark": (daily["benchmark_return"], daily["benchmark_wealth"]),
    }
    annualizer = np.sqrt(trading_days)
    rows = {}
    for name, (returns, wealth) in strategies.items():
        excess_returns = returns - risk_free
        ending_wealth = float(wealth.iloc[-1])
        annualized_return = ending_wealth ** (trading_days / observations) - 1.0
        annualized_volatility = float(returns.std(ddof=1) * annualizer)
        excess_volatility = float(excess_returns.std(ddof=1))
        sharpe = (
            float(excess_returns.mean() / excess_volatility * annualizer)
            if excess_volatility > 0
            else np.nan
        )
        wealth_path = pd.concat(
            [pd.Series([1.0]), wealth.reset_index(drop=True)], ignore_index=True
        )
        drawdown = wealth_path / wealth_path.cummax() - 1.0
        rows[name] = {
            "Total return": ending_wealth - 1.0,
            "Annualized return": annualized_return,
            "Annualized volatility": annualized_volatility,
            "Sharpe ratio versus RF": sharpe,
            "Maximum drawdown": float(drawdown.min()),
        }
    strategy_metrics = pd.DataFrame.from_dict(rows, orient="index")

    active = daily["active_return"]
    active_volatility = float(active.std(ddof=1))
    relative_wealth = float(daily["relative_wealth"].iloc[-1])
    relative_path = pd.concat(
        [pd.Series([1.0]), daily["relative_wealth"].reset_index(drop=True)],
        ignore_index=True,
    )
    relative_drawdown = relative_path / relative_path.cummax() - 1.0
    relative_rows = {
        "Ending relative wealth": relative_wealth,
        "Annualized relative return": relative_wealth ** (trading_days / observations) - 1.0,
        "Annualized tracking error": active_volatility * annualizer,
        "Information ratio": (
            float(active.mean() / active_volatility * annualizer)
            if active_volatility > 0
            else np.nan
        ),
        "Maximum relative drawdown": float(relative_drawdown.min()),
        "Mean factor-weight turnover per rebalance": float(decisions["turnover"].mean()),
        "Annualized factor-weight turnover": float(
            decisions["turnover"].mean() * trading_days / rebalance_every
        ),
    }
    relative_metrics = pd.Series(relative_rows, name="Value").to_frame()
    return strategy_metrics, relative_metrics


def average_causal_factor_spectrum(
    data: pd.DataFrame,
    factors: tuple[str, ...],
    *,
    window_length: int = 2520,
    rebalance_every: int = 21,
    period_bins: int = 36,
    bands: dict[str, tuple[float, float]] = DEFAULT_BANDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average factor return spectra across the controller's causal windows."""

    if window_length < 4 or rebalance_every < 1 or period_bins < 4:
        raise ValueError("window_length, rebalance_every, and period_bins are invalid")
    selected = data.loc[:, list(factors)].dropna()
    frequency_sum = None
    mean_sum = None
    frequencies = None
    window_count = 0
    for decision_index in range(window_length, len(selected), rebalance_every):
        history = selected.iloc[decision_index - window_length:decision_index]
        frequencies, contributions = frequency_covariances(history.to_numpy())
        diagonal = np.diagonal(contributions, axis1=1, axis2=2)
        frequency_sum = diagonal.copy() if frequency_sum is None else frequency_sum + diagonal
        window_mean = history.mean().to_numpy()
        mean_sum = window_mean.copy() if mean_sum is None else mean_sum + window_mean
        window_count += 1
    if window_count == 0 or frequency_sum is None or mean_sum is None or frequencies is None:
        raise ValueError("data must contain at least one complete causal window")

    average_contribution = frequency_sum / window_count
    periods = 2.0 * np.pi / frequencies
    total_variance = average_contribution.sum(axis=0)
    annualized_volatility = np.sqrt(total_variance * TRADING_DAYS)
    summary_rows = []
    for factor_index, factor in enumerate(factors):
        row = {
            "Mean excess return, annualized": mean_sum[factor_index] / window_count * TRADING_DAYS,
            "Annualized volatility": annualized_volatility[factor_index],
        }
        for band, (minimum_period, maximum_period) in bands.items():
            mask = (periods >= minimum_period) & (periods < maximum_period)
            row[f"{band.title()} variance share"] = (
                average_contribution[mask, factor_index].sum() / total_variance[factor_index]
            )
        summary_rows.append(row)
    spectral_summary = pd.DataFrame(summary_rows, index=factors)
    spectral_summary.index.name = "Factor"

    edges = np.geomspace(2.0, periods.max() * (1.0 + 1e-12), period_bins + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    profile_rows = []
    for factor_index, factor in enumerate(factors):
        binned_contribution = np.histogram(
            periods, bins=edges, weights=average_contribution[:, factor_index]
        )[0]
        shares = binned_contribution / total_variance[factor_index]
        for lower, upper, center, contribution, share in zip(
            edges[:-1], edges[1:], centers, binned_contribution, shares
        ):
            profile_rows.append(
                {
                    "factor": factor,
                    "period_start_days": lower,
                    "period_end_days": upper,
                    "period_days": center,
                    "variance_contribution": contribution,
                    "variance_share": share,
                }
            )
    spectral_profile = pd.DataFrame(profile_rows)
    spectral_profile.attrs["window_count"] = window_count
    spectral_profile.attrs["window_length"] = window_length
    return spectral_profile, spectral_summary


def average_controlled_factor_spectrum(
    data: pd.DataFrame,
    decisions: pd.DataFrame,
    factors: tuple[str, ...],
    *,
    window_length: int = 2520,
    period_bins: int = 36,
) -> pd.DataFrame:
    """Average signed factor risk contributions under the chosen weights.

    Each contribution uses the weight selected at the end of the preceding
    causal window. Cross-factor covariance is split by Euler contribution.
    The result therefore describes the chosen portfolio, not independent
    allocations to factor-frequency pairs.
    """

    if window_length < 4 or period_bins < 4:
        raise ValueError("window_length and period_bins are invalid")
    selected = data.loc[:, ["RF", *factors]].dropna()
    aligned_decisions = decisions.reindex(selected.index)
    frequency_sum = None
    frequencies = None
    window_count = 0
    for decision_index in range(window_length, len(selected)):
        date = selected.index[decision_index]
        row = aligned_decisions.loc[date, list(factors)]
        if row.isna().any():
            continue
        history = selected.iloc[decision_index - window_length:decision_index]
        frequencies, contributions = frequency_covariances(history.to_numpy())
        weights = row.to_numpy(dtype=float)
        factor_covariance = contributions[:, 1:, 1:]
        signed = weights[None, :] * np.einsum("jab,b->ja", factor_covariance, weights)
        frequency_sum = signed.copy() if frequency_sum is None else frequency_sum + signed
        window_count += 1

    if window_count == 0 or frequency_sum is None or frequencies is None:
        raise ValueError("data and decisions must contain a complete causal window")

    average_contribution = frequency_sum / window_count
    periods = 2.0 * np.pi / frequencies
    edges = np.geomspace(2.0, periods.max() * (1.0 + 1e-12), period_bins + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    binned = np.column_stack([
        np.histogram(periods, bins=edges, weights=average_contribution[:, index])[0]
        for index in range(len(factors))
    ])
    total_factor_variance = float(binned.sum())
    factor_variance = binned.sum(axis=0)
    if total_factor_variance <= 0:
        raise ValueError("average factor variance must be positive")

    rows = []
    for period_index, center in enumerate(centers):
        for factor_index, factor in enumerate(factors):
            contribution = float(binned[period_index, factor_index])
            rows.append({
                "factor": factor,
                "period_days": center,
                "variance_contribution": contribution,
                "share_of_factor_variance": contribution / total_factor_variance,
                "share_within_factor": (
                    contribution / factor_variance[factor_index]
                    if abs(factor_variance[factor_index]) > 1e-15
                    else np.nan
                ),
            })
    profile = pd.DataFrame(rows)
    profile.attrs["window_count"] = window_count
    profile.attrs["window_length"] = window_length
    return profile


def average_causal_factor_risk_matrix(
    data: pd.DataFrame,
    factors: tuple[str, ...],
    *,
    horizons: tuple[int, ...] = (1, 21, 63, 252),
    window_length: int = 2520,
    rebalance_every: int = 21,
) -> pd.DataFrame:
    """Return the mean factor block of the controller's horizon risk Hessian."""

    if window_length < 4 or rebalance_every < 1 or not horizons:
        raise ValueError("window_length, rebalance_every, and horizons are invalid")
    selected = data.loc[:, ["RF", *factors]].dropna()
    average_matrix = np.zeros((len(factors), len(factors)))
    window_count = 0
    for decision_index in range(window_length, len(selected), rebalance_every):
        history = selected.iloc[decision_index - window_length:decision_index].to_numpy()
        frequencies, contributions = frequency_covariances(history)
        horizon_matrix = sum(
            horizon_risk_matrix(
                history,
                {horizon: 1.0},
                contributions=(frequencies, contributions),
            )
            for horizon in horizons
        ) / len(horizons)
        average_matrix += horizon_matrix[1:, 1:]
        window_count += 1
    if window_count == 0:
        raise ValueError("data must contain at least one complete causal window")
    average_matrix /= window_count
    return pd.DataFrame(average_matrix, index=factors, columns=factors)
