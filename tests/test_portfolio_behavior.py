import numpy as np
import pandas as pd
import pytest

from utils.portfolio_behavior import (
    distribution_table,
    drawdown,
    exposure_table,
    horizon_sums,
    longest_spell,
    path_table,
    variance_ratio,
)


def _frame(values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(values, index=pd.bdate_range("2000-01-03", periods=len(values)), columns=["A", "B"][: values.shape[1]])


def test_horizon_sums_are_overlapping_sums():
    excess = _frame(np.arange(10.0)[:, None])
    sums = horizon_sums(excess, 3)
    # The sums use cumsum differences, as horizon_statistics does, so the first window starts at day 1.
    assert sums["A"].tolist() == [6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0]


def test_distribution_table_matches_direct_statistics():
    rng = np.random.default_rng(0)
    excess = _frame(0.01 * rng.standard_normal((2000, 2)))
    table = distribution_table(excess, 1)
    assert table.loc["A", "SD"] == pytest.approx(100 * excess["A"].std())
    assert table.loc["A", "Q5"] == pytest.approx(100 * excess["A"].quantile(0.05))
    assert table.loc["A", "P(<0)"] == pytest.approx(100 * (excess["A"] < 0).mean())


def test_drawdown_and_longest_spell():
    excess = _frame(np.array([[0.1], [-0.5], [0.2], [1.0], [0.1]]))
    losses = drawdown(excess)["A"].to_numpy()
    assert losses[1] == pytest.approx(-0.5)
    assert losses[3] == pytest.approx(0.0)
    assert longest_spell(pd.Series([False, True, True, False, True])) == 2


def test_variance_ratio_separates_white_and_persistent_returns():
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(20000)
    persistent = np.zeros_like(noise)
    for t in range(1, len(noise)):
        persistent[t] = 0.5 * persistent[t - 1] + noise[t]
    ratios = variance_ratio(_frame(np.column_stack([noise, persistent])), 21)
    assert ratios["A"] == pytest.approx(1.0, abs=0.1)
    # For AR(1) with phi = 0.5, VR(h) tends to (1 + phi) / (1 - phi) = 3.
    assert ratios["B"] == pytest.approx(3.0, abs=0.35)


def test_path_and_exposure_tables_have_one_row_per_strategy():
    rng = np.random.default_rng(2)
    excess = _frame(0.01 * rng.standard_normal((800, 2)))
    assert list(path_table(excess).index) == ["A", "B"]
    decisions = pd.DataFrame(
        {"strategy": ["A", "A", "B"], "gross": [1.0, 1.0, 2.0], "x_X": [0.5, 1.0, 1.0], "x_Y": [0.5, 0.0, 1.0]}
    )
    table = exposure_table(decisions)
    assert table.loc["A", "Eff. N"] == pytest.approx(1.5)
    assert table.loc["B", "X"] == pytest.approx(1.0)


def test_scaling_to_the_benchmark_equalizes_daily_volatility_and_keeps_the_shape():
    from utils.portfolio_behavior import benchmark_table, scaled_to_benchmark

    rng = np.random.default_rng(3)
    excess = pd.DataFrame(
        {"60/40": 0.006 * rng.standard_normal(3000), "S": 0.02 * rng.standard_t(4, 3000) + 0.001},
        index=pd.bdate_range("2000-01-03", periods=3000),
    )
    scaled = scaled_to_benchmark(excess)
    assert scaled["S"].std() == pytest.approx(excess["60/40"].std())
    assert (scaled["S"].mean() / scaled["S"].std()) == pytest.approx(excess["S"].mean() / excess["S"].std())
    table = benchmark_table(excess)
    assert table.loc["60/40", "Scale"] == pytest.approx(1.0)
    assert table.loc["60/40", "Diff."] == pytest.approx(0.0)


def test_benchmark_period_and_year_tables():
    from utils.portfolio_behavior import benchmark_periods, benchmark_year_table, horizon_sums

    rng = np.random.default_rng(4)
    index = pd.bdate_range("1995-01-02", periods=6000)
    excess = pd.DataFrame({"60/40": 0.006 * rng.standard_normal(6000), "S": 0.01 * rng.standard_normal(6000) + 0.0005}, index=index)
    periods = benchmark_periods(excess)
    assert np.allclose(periods.loc["60/40"], 0.0)
    year = benchmark_year_table(excess)
    scaled = horizon_sums(excess, 252) * year["Scale"]
    assert scaled["S"].std() == pytest.approx(scaled["60/40"].std())
