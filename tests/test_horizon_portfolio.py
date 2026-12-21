import numpy as np
import pandas as pd
import pytest

from multihorizon_control.factor_experiment import StrategySpec, horizon_statistics, run_preference_backtest
from multihorizon_control.horizon_portfolio import (
    PreferencePortfolioConfig,
    circular_horizon_variance,
    frequency_covariances,
    frequency_weights,
    horizon_kernel,
    horizon_risk_matrix,
    preference_portfolio,
    validate_preference,
)
from multihorizon_control.real_data import bond_excess_return, par_bond_duration


def _ar1(phi: float, length: int, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(length)
    values = np.zeros(length)
    for t in range(1, length):
        values[t] = phi * values[t - 1] + noise[t]
    return values


@pytest.mark.parametrize("length", [255, 256])
def test_frequency_contributions_sum_to_sample_covariance(length):
    data = np.random.default_rng(1).standard_normal((length, 3))
    _, parts = frequency_covariances(data)
    assert np.allclose(parts.sum(axis=0), np.cov(data, rowvar=False, ddof=0))


@pytest.mark.parametrize("length,horizon", [(255, 5), (256, 21), (300, 1)])
def test_horizon_risk_matrix_equals_circular_horizon_variance(length, horizon):
    data = np.random.default_rng(2).standard_normal((length, 3)) @ np.array([[1, 0.3, 0], [0, 1, 0.5], [0, 0, 1]])
    assert np.allclose(horizon_risk_matrix(data, {horizon: 1.0}), circular_horizon_variance(data, horizon))


def test_daily_preference_is_the_sample_covariance_and_preferences_mix_linearly():
    data = np.random.default_rng(3).standard_normal((400, 2))
    assert np.allclose(horizon_risk_matrix(data, {1: 1.0}), np.cov(data, rowvar=False, ddof=0))
    blend = horizon_risk_matrix(data, {1: 1.0, 21: 3.0})
    assert np.allclose(blend, 0.25 * horizon_risk_matrix(data, {1: 1.0}) + 0.75 * horizon_risk_matrix(data, {21: 1.0}))


def test_kernel_integrates_to_one_and_concentrates_at_low_frequency():
    omega = np.linspace(-np.pi, np.pi, 400_001)
    for horizon in (1, 21, 252):
        kernel = horizon_kernel(omega, horizon)
        assert np.trapezoid(kernel, omega) / (2 * np.pi) == pytest.approx(1.0, abs=1e-4)
    low = np.abs(omega) <= 2 * np.pi / 64
    assert np.trapezoid(horizon_kernel(omega, 252) * low, omega) / (2 * np.pi) > 0.95
    assert horizon_kernel(np.array([0.0]), 21)[0] == pytest.approx(21.0)


def test_shrinkage_pulls_toward_the_daily_covariance():
    data = np.random.default_rng(4).standard_normal((500, 2))
    raw = horizon_risk_matrix(data, {252: 1.0})
    daily = horizon_risk_matrix(data, {1: 1.0})
    assert np.allclose(horizon_risk_matrix(data, {252: 1.0}, shrinkage=1.0), daily)
    assert np.allclose(horizon_risk_matrix(data, {252: 1.0}, shrinkage=0.4), 0.6 * raw + 0.4 * daily)


def test_trending_process_has_more_long_horizon_risk_than_a_mean_reverting_one():
    rng = np.random.default_rng(5)
    trending = _ar1(0.3, 20_000, rng)
    reverting = _ar1(-0.3, 20_000, rng)
    data = np.column_stack([trending / trending.std(), reverting / reverting.std()])
    ratio = np.diag(horizon_risk_matrix(data, {63: 1.0})) / np.diag(horizon_risk_matrix(data, {1: 1.0}))
    # Population ratios for AR(1): (1 + phi) / (1 - phi) = 1.857 and 0.538.
    assert ratio[0] == pytest.approx(1.857, rel=0.15)
    assert ratio[1] == pytest.approx(0.538, rel=0.15)


def test_invalid_preferences_raise():
    for bad in ({}, {0: 1.0}, {5: -1.0}, {5: 0.0}):
        with pytest.raises(ValueError):
            validate_preference(bad)
    assert validate_preference({1: 2.0, 21: 2.0}) == {1: 0.5, 21: 0.5}
    assert frequency_weights(np.array([0.0]), {1: 1.0})[0] == pytest.approx(1.0)


def test_preference_portfolio_respects_risk_gross_and_sign_constraints():
    rng = np.random.default_rng(6)
    data = rng.standard_normal((800, 4)) * np.array([0.01, 0.005, 0.008, 0.002])
    risk = horizon_risk_matrix(data, {21: 1.0})
    mu = np.array([3e-4, 1e-4, -2e-4, 1e-4])
    config = PreferencePortfolioConfig(risk_target=0.10, gross_limit=2.0)
    weights = preference_portfolio(risk, mu, config)
    assert np.sqrt(252 * weights @ risk @ weights) <= 0.10 + 1e-6
    assert np.abs(weights).sum() <= 2.0 + 1e-6
    assert weights.min() >= -1e-8
    assert weights[2] == pytest.approx(0.0, abs=1e-6)


def test_long_horizon_preference_shifts_weight_to_the_mean_reverting_asset():
    rng = np.random.default_rng(7)
    trending = _ar1(0.2, 6000, rng)
    reverting = _ar1(-0.2, 6000, rng)
    data = 0.01 * np.column_stack([trending / trending.std(), reverting / reverting.std()])
    mu = np.full(2, 2e-4)
    config = PreferencePortfolioConfig(gross_limit=10.0)
    daily = preference_portfolio(horizon_risk_matrix(data, {1: 1.0}), mu, config)
    yearly = preference_portfolio(horizon_risk_matrix(data, {63: 1.0}), mu, config)
    assert daily[1] / daily.sum() == pytest.approx(0.5, abs=0.05)
    assert yearly[1] / yearly.sum() > 0.6


def test_turnover_penalty_keeps_the_current_weights_when_the_gain_is_small():
    data = np.random.default_rng(8).standard_normal((500, 3)) * 0.01
    risk = horizon_risk_matrix(data, {1: 1.0})
    mu = np.full(3, 1e-4)
    free = preference_portfolio(risk, mu, PreferencePortfolioConfig())
    current = free * np.array([1.05, 0.95, 1.0])
    current *= 0.999 * 0.10 / np.sqrt(252 * current @ risk @ current)
    held = preference_portfolio(risk, mu, PreferencePortfolioConfig(turnover_penalty=1.0), current)
    assert np.allclose(held, current, atol=1e-6)


def test_par_bond_duration_and_bond_excess_return():
    assert par_bond_duration(np.array([0.04]))[0] == pytest.approx(8.18, abs=0.01)
    dates = pd.bdate_range("2020-01-01", periods=3)
    yields = pd.Series([4.00, 4.01, 4.01], index=dates)
    risk_free = pd.Series([0.0, 1e-4, 1e-4], index=dates)
    excess = bond_excess_return(yields, risk_free)
    duration = par_bond_duration(np.array([0.04]))[0]
    assert excess.iloc[1] == pytest.approx(0.04 / 252 - duration * 0.0001 - 1e-4)
    assert excess.iloc[2] == pytest.approx(0.0401 / 252 - 1e-4)


def _toy_assets(length: int = 700) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    values = 0.01 * rng.standard_normal((length, 3))
    return pd.DataFrame(values, index=pd.bdate_range("2000-01-03", periods=length), columns=["Mkt-RF", "A", "B"])


TOY_STRATEGIES = {
    "Market": StrategySpec("market"),
    "Equal risk": StrategySpec("equal_risk"),
    "Pref": StrategySpec("preference", {21: 1.0}),
}


def test_backtest_uses_no_future_returns():
    assets = _toy_assets()
    base = run_preference_backtest(assets, TOY_STRATEGIES, window_length=300, rebalance_every=50)
    changed = assets.copy()
    changed.iloc[500:] *= 3.0
    moved = run_preference_backtest(changed, TOY_STRATEGIES, window_length=300, rebalance_every=50)
    before = base.weights["date"] <= assets.index[500]
    columns = ["Mkt-RF", "A", "B"]
    assert np.allclose(base.weights.loc[before, columns], moved.weights.loc[before, columns])
    assert not np.allclose(base.weights.loc[~before, columns], moved.weights.loc[~before, columns])


def test_backtest_returns_apply_weights_and_costs():
    assets = _toy_assets()
    result = run_preference_backtest(assets, TOY_STRATEGIES, window_length=300, rebalance_every=50, cost_rate=0.002)
    weights = result.weights[result.weights["strategy"] == "Equal risk"].reset_index(drop=True)
    first = weights.loc[0, ["Mkt-RF", "A", "B"]].to_numpy(float)
    second = weights.loc[1, ["Mkt-RF", "A", "B"]].to_numpy(float)
    realized = result.excess_returns["Equal risk"].to_numpy()
    values = assets.to_numpy()
    assert realized[0] == pytest.approx(values[300] @ first - 0.002 * np.abs(first).sum())
    assert realized[1] == pytest.approx(values[301] @ first)
    assert realized[50] == pytest.approx(values[350] @ second - 0.002 * np.abs(second - first).sum())
    assert np.sqrt(252 * first @ np.cov(values[:300], rowvar=False, ddof=0) @ first) == pytest.approx(0.10)


def test_horizon_statistics_of_white_noise_are_flat():
    rng = np.random.default_rng(10)
    excess = pd.DataFrame({"x": 0.01 * rng.standard_normal(50_000)})
    volatility, _ = horizon_statistics(excess, (1, 21, 63))
    assert volatility.loc["x", 21] / volatility.loc["x", 1] == pytest.approx(1.0, abs=0.05)
    assert volatility.loc["x", 63] / volatility.loc["x", 1] == pytest.approx(1.0, abs=0.08)
