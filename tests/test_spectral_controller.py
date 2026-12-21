import numpy as np
import pandas as pd
import pytest

from multihorizon_control.control_experiment import StrategySpec, plan_volatility, run_control_backtest
from multihorizon_control.generating_process import GarchParameters
from multihorizon_control.mode_model import (
    ModeDecomposition,
    ModeFactorModel,
    ModeModelConfig,
    ModeSpec,
    horizon_covariance,
    path_covariance,
)
from multihorizon_control.spectral_controller import (
    ControllerConfig,
    SpectralController,
    _stacked,
    block_sums,
    drift,
    model_forecast,
)

SMALL = dict(blocks=4, block_length=5)


def _model(kinds: tuple[str, ...], half_life: float = 10.0, persistence: float = 0.95) -> ModeFactorModel:
    """A model with one mode kind per asset and a white mode, unit long-run variance 1e-4."""

    size = len(kinds)
    specs = [ModeSpec("white")]
    moments = [0.5 * np.eye(size)]
    for index, kind in enumerate(kinds):
        if kind == "white":
            continue
        moment = np.zeros((size, size))
        moment[index, index] = 0.5
        specs.append(ModeSpec(kind, half_life))
        moments.append(moment)
    for index, kind in enumerate(kinds):
        if kind == "white":
            moments[0][index, index] = 1.0
    decomposition = ModeDecomposition(tuple(specs), np.array(moments), np.zeros((len(specs), size, size)))
    garch = GarchParameters(np.full(size, 0.05), np.full(size, persistence - 0.05), np.full(size, 1e-4))
    return ModeFactorModel(garch, decomposition)


def test_block_sums_match_the_brute_force_sum_and_the_horizon_covariance():
    model = _model(("persistent", "transient"))
    rng = np.random.default_rng(0)
    volatility = 0.01 * (1 + rng.random((20, 2)))
    daily = path_covariance(model.decomposition, volatility)
    blocks = block_sums(daily, 5)
    assert np.allclose(blocks[1, 2], daily[5:10, 10:15].sum(axis=(0, 1)))
    assert np.allclose(blocks.sum(axis=(0, 1)), horizon_covariance(model.decomposition, volatility, 20))
    stacked = _stacked(blocks)
    exposure = rng.standard_normal((4, 2))
    direct = sum(exposure[j] @ blocks[j, k] @ exposure[k] for j in range(4) for k in range(4))
    assert exposure.ravel() @ stacked @ exposure.ravel() == pytest.approx(direct)


def test_invalid_configs_raise():
    for budgets in ({}, {1: -0.1}, {7: 0.1}, {40: 0.1}):
        with pytest.raises(ValueError):
            ControllerConfig(budgets, **SMALL)


@pytest.mark.parametrize("static", [False, True])
def test_solution_respects_every_budget_and_the_exposure_limits(static):
    model = _model(("persistent", "transient", "white"))
    history = np.vstack([0.01 * np.random.default_rng(1).standard_normal((300, 3)), np.full((3, 3), 0.04)])
    config = ControllerConfig({1: 0.12, 5: 0.10, 20: 0.08}, static=static, gross_limit=3.0, **SMALL)
    forecast = model_forecast(model, history, config)
    solution = SpectralController(config, 3).solve(forecast, np.zeros(3))
    plan = solution.plan
    assert plan.min() >= -1e-9
    assert np.abs(plan).sum(axis=1).max() <= 3.0 + 1e-6
    for j in range(config.blocks):
        daily = forecast.next_day if j == 0 else forecast.block_daily[j]
        assert np.sqrt(252 * plan[j] @ daily @ plan[j]) <= 0.12 + 1e-5
        assert np.sqrt(252 / 5 * plan[j] @ forecast.block_covariance[j, j] @ plan[j]) <= 0.10 + 1e-5
    stacked = plan.ravel()
    assert np.sqrt(252 / 20 * stacked @ _stacked(forecast.block_covariance) @ stacked) <= 0.08 + 1e-5
    if static:
        assert np.allclose(plan, plan[0])
    assert solution.ex_ante[20] == pytest.approx(plan_volatility(forecast, plan, (20,), 5)[20])


def test_planning_controller_adds_exposure_as_the_volatility_reverts():
    model = _model(("white", "white"))
    calm = 0.01 * np.random.default_rng(2).standard_normal((300, 2))
    stressed = np.vstack([calm, np.full((5, 2), 0.05)])
    budgets = {1: 0.10, 20: 0.10}
    plan = SpectralController(ControllerConfig(budgets, cost_rate=0.0, **SMALL), 2).solve(
        model_forecast(model, stressed, ControllerConfig(budgets, **SMALL)), np.zeros(2)
    ).plan
    static = SpectralController(ControllerConfig(budgets, static=True, cost_rate=0.0, **SMALL), 2).solve(
        model_forecast(model, stressed, ControllerConfig(budgets, **SMALL)), np.zeros(2)
    ).plan
    gross = np.abs(plan).sum(axis=1)
    assert np.all(np.diff(gross) > 0)
    # The static exposure must satisfy the daily budget at the current high volatility, so it is lower on average.
    assert gross.mean() > np.abs(static[0]).sum()


def test_shaped_budget_tilts_toward_the_mean_reverting_asset():
    model = _model(("persistent", "transient"), half_life=5.0)
    history = 0.01 * np.random.default_rng(3).standard_normal((300, 2))
    flat = ControllerConfig({1: 0.10, 20: 0.10}, static=True, gross_limit=100.0, **SMALL)
    shaped = ControllerConfig({1: 0.14, 20: 0.07}, static=True, gross_limit=100.0, **SMALL)
    flat_x = SpectralController(flat, 2).solve(model_forecast(model, history, flat), np.zeros(2)).first
    shaped_x = SpectralController(shaped, 2).solve(model_forecast(model, history, shaped), np.zeros(2)).first
    assert shaped_x[1] / shaped_x.sum() > flat_x[1] / flat_x.sum() + 0.05


def test_trading_cost_keeps_a_nearly_optimal_exposure():
    model = _model(("white", "white"))
    history = 0.01 * np.random.default_rng(4).standard_normal((300, 2))
    free_config = ControllerConfig({1: 0.10}, static=True, cost_rate=0.0, **SMALL)
    forecast = model_forecast(model, history, free_config)
    free = SpectralController(free_config, 2).solve(forecast, np.zeros(2)).first
    current = 0.97 * free * np.array([1.02, 0.98])
    held = SpectralController(ControllerConfig({1: 0.10}, static=True, cost_rate=0.01, **SMALL), 2).solve(forecast, current).first
    assert np.allclose(held, current, atol=1e-6)


def test_drift_keeps_the_dollar_positions():
    exposure = np.array([0.5, -0.2])
    returns = np.array([0.02, -0.01])
    moved = drift(exposure, returns)
    wealth = 1.0 + exposure @ returns
    assert np.allclose(moved * wealth, exposure * (1 + returns))


def _toy_assets(length: int = 900) -> pd.DataFrame:
    values = 0.01 * np.random.default_rng(5).standard_normal((length, 2))
    return pd.DataFrame(values, index=pd.bdate_range("1990-01-01", periods=length), columns=["Mkt-RF", "B"])


TOY = {
    "Market": StrategySpec("market"),
    "Static": StrategySpec("controller", ControllerConfig({1: 0.10, 20: 0.10}, static=True, **SMALL)),
    "MPC": StrategySpec("controller", ControllerConfig({1: 0.10, 20: 0.10}, **SMALL)),
}
TOY_KWARGS = dict(window_length=400, decide_every=20, refit_every=200, model_config=ModeModelConfig(max_lag=40))


def test_backtest_uses_no_future_returns():
    assets = _toy_assets()
    base = run_control_backtest(assets, TOY, **TOY_KWARGS)
    changed = assets.copy()
    changed.iloc[700:] *= 3.0
    moved = run_control_backtest(changed, TOY, **TOY_KWARGS)
    cutoff = assets.index[700]
    columns = ["x_Mkt-RF", "x_B"]
    before = base.decisions["date"] <= cutoff
    assert np.allclose(base.decisions.loc[before, columns], moved.decisions.loc[before, columns])
    assert not np.allclose(base.decisions.loc[~before, columns], moved.decisions.loc[~before, columns])
    assert np.allclose(base.excess_returns.loc[: assets.index[699]], moved.excess_returns.loc[: assets.index[699]])


def test_backtest_returns_apply_drift_and_costs():
    assets = _toy_assets()
    result = run_control_backtest(assets, TOY, cost_rate=0.002, **TOY_KWARGS)
    decisions = result.decisions[result.decisions["strategy"] == "MPC"].reset_index(drop=True)
    first = decisions.loc[0, ["x_Mkt-RF", "x_B"]].to_numpy(float)
    values = assets.to_numpy()
    realized = result.excess_returns["MPC"].to_numpy()
    assert realized[0] == pytest.approx(values[400] @ first - 0.002 * np.abs(first).sum())
    assert realized[1] == pytest.approx(values[401] @ drift(first, values[400]))
    exposure = first
    for day in range(400, 420):
        exposure = drift(exposure, values[day])
    second = decisions.loc[1, ["x_Mkt-RF", "x_B"]].to_numpy(float)
    assert decisions.loc[1, "traded"] == pytest.approx(np.abs(second - exposure).sum())
    assert realized[20] == pytest.approx(values[420] @ second - 0.002 * np.abs(second - exposure).sum())


def test_shape_term_needs_a_return_target_and_positive_weights():
    with pytest.raises(ValueError):
        ControllerConfig({1: 0.1}, shape_weights={20: 1.0}, **SMALL)
    with pytest.raises(ValueError):
        ControllerConfig({1: 0.1}, return_target=0.05, **SMALL)
    with pytest.raises(ValueError):
        ControllerConfig({1: 0.1}, shape_weights={20: -1.0}, return_target=0.05, **SMALL)
    with pytest.raises(ValueError):
        ControllerConfig({1: 0.1}, shape_weights={7: 1.0}, return_target=0.05, **SMALL)


def test_shape_weight_moves_risk_from_the_long_to_the_short_horizon():
    model = _model(("persistent", "transient"), half_life=5.0)
    history = 0.01 * np.random.default_rng(6).standard_normal((300, 2))
    results = {}
    for horizon in (1, 20):
        config = ControllerConfig({1: 0.5}, shape_weights={horizon: 1.0}, return_target=0.02, gross_limit=100.0, **SMALL)
        forecast = model_forecast(model, history, config)
        solution = SpectralController(config, 2).solve(forecast, np.zeros(2))
        annual = 252 / config.plan_days * config.block_length * (solution.plan @ forecast.expected_returns).sum()
        assert solution.shortfall == pytest.approx(0.0, abs=1e-6)
        assert annual >= 0.02 - 1e-6
        results[horizon] = plan_volatility(forecast, solution.plan, (1, 20), 5)
    assert results[20][20] < results[1][20] - 1e-3
    assert results[20][1] > results[1][1] + 1e-3


def test_unreachable_return_target_reports_a_shortfall():
    model = _model(("white", "white"))
    history = 0.01 * np.random.default_rng(7).standard_normal((300, 2))
    config = ControllerConfig({1: 0.01}, shape_weights={1: 1.0}, return_target=0.5, **SMALL)
    solution = SpectralController(config, 2).solve(model_forecast(model, history, config), np.zeros(2))
    assert solution.shortfall > 0.1


def test_shrinkage_blends_toward_serially_uncorrelated_blocks():
    model = _model(("persistent", "transient"))
    history = 0.01 * np.random.default_rng(8).standard_normal((300, 2))
    config = ControllerConfig({1: 0.1}, **SMALL)
    full = model_forecast(model, history, config).block_covariance
    half = model_forecast(model, history, config, shrinkage=0.5).block_covariance
    white = model_forecast(model, history, config, shrinkage=1.0).block_covariance
    assert np.allclose(half, 0.5 * full + 0.5 * white)
    assert np.allclose(white[0, 1], 0.0)
    assert not np.allclose(full[0, 1], 0.0)
    with pytest.raises(ValueError):
        model_forecast(model, history, config, shrinkage=1.5)


def test_fixed_strategy_rebalances_to_its_weights():
    assets = _toy_assets()
    strategies = {"Fixed": StrategySpec("fixed", weights={"Mkt-RF": 0.6, "B": 0.4}), "MPC": TOY["MPC"]}
    result = run_control_backtest(assets, strategies, cost_rate=0.002, **TOY_KWARGS)
    decisions = result.decisions[result.decisions["strategy"] == "Fixed"].reset_index(drop=True)
    assert np.allclose(decisions[["x_Mkt-RF", "x_B"]].to_numpy(float), [0.6, 0.4])
    values = assets.to_numpy()
    weights = np.array([0.6, 0.4])
    realized = result.excess_returns["Fixed"].to_numpy()
    assert realized[0] == pytest.approx(values[400] @ weights - 0.002)
    exposure = weights
    for day in range(400, 420):
        exposure = drift(exposure, values[day])
    assert decisions.loc[1, "traded"] == pytest.approx(np.abs(weights - exposure).sum())


def test_backtest_with_a_filtered_controller_records_causal_predictions():
    from multihorizon_control.control_experiment import prediction_skill

    assets = _toy_assets()
    strategies = {"MPC": TOY["MPC"], "MPC, filtered": StrategySpec("controller", TOY["MPC"].config, filtered=True)}
    kwargs = dict(TOY_KWARGS, model_config=ModeModelConfig(max_lag=40))
    result = run_control_backtest(assets, strategies, **kwargs)
    predictions = result.predictions
    assert set(predictions["horizon"]) == {21, 252}
    first = predictions[(predictions["horizon"] == 21) & (predictions["asset"] == "B")].iloc[0]
    assert first["realized"] == pytest.approx(assets["B"].iloc[400:421].sum())
    skill = prediction_skill(predictions)
    assert {"R2", "Corr.", "Slope"} <= set(skill.columns)
    changed = assets.copy()
    changed.iloc[700:] *= 3.0
    moved = run_control_backtest(changed, strategies, **kwargs)
    before = result.decisions["date"] <= assets.index[700]
    assert np.allclose(result.decisions.loc[before, ["x_Mkt-RF", "x_B"]], moved.decisions.loc[before, ["x_Mkt-RF", "x_B"]])
    early = predictions["date"] <= assets.index[700]
    assert np.allclose(predictions.loc[early, "predicted"], moved.predictions.loc[early, "predicted"])
