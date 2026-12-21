import numpy as np
import pandas as pd
import pytest

from multihorizon_control.demo import run_demo
from multihorizon_control.backtest import WalkForwardResult, run_stochastic_walk_forward, run_walk_forward
from multihorizon_control.experiment import _performance
from multihorizon_control.evaluation import realized_spectral_diagnostics
from multihorizon_control.mpc import MPCConfig, ParametricMPC, asset_bounds, attainable_target, solve_mpc
from multihorizon_control.real_data import _parse_fred_csv, _parse_french_daily_csv, prepare_real_market_data, rates_factor
from multihorizon_control.spectral import (
    estimate_spectral_factor_model,
    forecast_spectral_path,
    forecast_spectral_paths,
    make_period_bands,
    stacked_exposure,
)
from multihorizon_control.synthetic import SyntheticConfig, generate_synthetic_process, population_band_betas, with_cash_asset
from multihorizon_control.stochastic_mpc import bootstrap_scenarios, solve_stochastic_mpc
from multihorizon_control.state_estimators import (
    AR1Estimator,
    KalmanLocalLevelEstimator,
    RollingMeanEstimator,
    horizon_mse,
    one_step_mse,
)
from multihorizon_control.targets import adaptive_target_path


def test_fama_french_daily_parser_reads_percent_returns_as_decimals():
    payload = b"Date,Mkt-RF,SMB,HML,RMW,CMA,RF\n20200102,1.00,2.00,3.00,4.00,5.00,0.01\n"

    frame = _parse_french_daily_csv(payload, ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"))

    assert frame.loc["2020-01-02", "Mkt-RF"] == pytest.approx(0.01)
    assert frame.loc["2020-01-02", "RF"] == pytest.approx(0.0001)


def test_real_market_data_keeps_total_and_excess_returns_separate():
    dates = np.arange("2020-01-01", "2020-11-01", dtype="datetime64[D]")
    index = np.asarray(dates, dtype="datetime64[ns]")
    prices = pd.DataFrame(
        {"SPY": 100.0 * np.cumprod(1.001 + np.zeros(index.size)), "IEF": 100.0 * np.cumprod(1.0005 + np.zeros(index.size))},
        index=index,
    )
    factors = pd.DataFrame(
        {"Mkt-RF": 0.001, "SMB": 0.0, "HML": 0.0, "RMW": 0.0, "CMA": 0.0, "Mom": 0.0, "RF": 0.0001},
        index=index,
    )

    data = prepare_real_market_data(prices, factors, {"SPY": 0.6, "IEF": 0.4})

    assert np.allclose(data.total_asset_returns["SPY"], 0.001)
    assert np.allclose(data.excess_asset_returns["SPY"], 0.0009)
    assert data.benchmark_weights.to_dict() == {"SPY": 0.6, "IEF": 0.4}


def test_spectral_estimate_has_expected_shapes_and_psd_covariances():
    process = generate_synthetic_process(observations=800, seed=4)
    bands = make_period_bands(512)
    estimate = estimate_spectral_factor_model(process.asset_returns[-512:], process.factor_returns[-512:], bands)

    assert estimate.betas.shape == (3, 2, 6)
    assert estimate.asset_covariances.shape == (3, 6, 6)
    assert np.min([np.linalg.eigvalsh(matrix).min() for matrix in estimate.asset_covariances]) >= -1e-9


def test_causal_spectral_forecast_has_one_parameter_set_per_horizon_step():
    process = generate_synthetic_process(observations=800, seed=4)
    bands = make_period_bands(256)
    forecast = forecast_spectral_path(
        process.asset_returns[-256:], process.factor_returns[-256:], bands, horizon=4
    )
    betas, covariances = forecast.betas, forecast.asset_covariances

    assert betas.shape == (4, 3, 2, 6)
    assert covariances.shape == (4, 3, 6, 6)
    assert np.min(np.linalg.eigvalsh(covariances)) >= -1e-9


def test_realized_spectral_diagnostics_compare_fft_and_causal_filter_energy():
    process = generate_synthetic_process(observations=500, seed=16, process_family="nonlinear_factor")
    diagnostics = realized_spectral_diagnostics(process.asset_returns[:, 0], window_length=128)

    assert diagnostics["fft_power"].shape == (3,)
    assert diagnostics["filtered_energy"].shape == (3,)
    assert np.all(np.isfinite(diagnostics["fft_power"]))
    assert np.all(np.isfinite(diagnostics["filtered_energy"]))
    assert np.isclose(np.sum(diagnostics["fft_power_share"]), 1.0)
    assert np.isclose(np.sum(diagnostics["filtered_energy_share"]), 1.0)


def test_adaptive_target_path_reduces_targets_in_high_trace_bands():
    covariance_path = np.asarray(
        [
            [np.eye(2), 4.0 * np.eye(2)],
            [np.eye(2), 4.0 * np.eye(2)],
        ]
    )
    target = np.ones(4)
    path = adaptive_target_path(target, covariance_path, np.ones(2))

    assert path.shape == (2, 4)
    assert path[0, 2] < path[0, 0]
    assert np.all(path > 0)


def test_walk_forward_owns_and_validates_the_spectral_trend_window():
    process = generate_synthetic_process(observations=500, seed=6)
    with pytest.raises(ValueError, match="spectral_trend_window"):
        run_walk_forward(
            process.asset_returns,
            process.factor_returns,
            np.zeros(6),
            window_length=128,
            test_steps=2,
            spectral_trend_window=256,
        )


def test_attainable_target_reports_projection_gap():
    betas = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    weights, gap = attainable_target(betas, np.array([0.2, 0.8]), weight_upper=1.0)

    assert weights == pytest.approx([0.2, 0.8], abs=1e-5)
    assert gap == pytest.approx(0.0, abs=1e-5)


def test_mpc_respects_budget_and_trade_limits():
    process = generate_synthetic_process(observations=800, seed=5)
    estimate = estimate_spectral_factor_model(process.asset_returns[-512:], process.factor_returns[-512:], make_period_bands(512))
    current = np.full(6, 1 / 6)
    target = stacked_exposure(current, estimate.betas) * 0.8
    solution = solve_mpc(
        current,
        estimate.betas,
        estimate.asset_covariances,
        target,
        config=MPCConfig(horizon=4),
    )

    assert solution.status.startswith("optimal")
    assert np.allclose(solution.planned_weights.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(solution.planned_weights >= -1e-6)
    assert np.all(solution.planned_weights <= 0.45 + 1e-6)
    assert np.all(np.abs(solution.planned_trades).sum(axis=1) <= 0.12 + 1e-5)
    assert np.abs(solution.planned_trades).sum() <= 0.50 + 1e-5


def test_mpc_uses_the_full_expected_return_path():
    betas = np.zeros((1, 1, 2))
    covariances = np.zeros((1, 2, 2))
    current = np.array([0.5, 0.5])
    config = MPCConfig(
        horizon=3,
        exposure_weight=0.0,
        turnover_l2=0.0,
        turnover_l1=0.0,
        return_weight=1.0,
        weight_upper=1.0,
    )
    repeated = solve_mpc(
        current,
        betas,
        covariances,
        np.zeros(1),
        expected_returns=np.zeros(2),
        config=config,
    )
    path = solve_mpc(
        current,
        betas,
        covariances,
        np.zeros(1),
        expected_returns=np.array([[0.0, 0.0], [0.0, 10.0], [0.0, 10.0]]),
        config=config,
    )

    assert not np.allclose(repeated.first_trade, path.first_trade, atol=1e-5)


def test_uncertainty_aware_mpc_accepts_convex_beta_and_covariance_budgets():
    process = generate_synthetic_process(observations=600, seed=18)
    estimate = estimate_spectral_factor_model(process.asset_returns[-256:], process.factor_returns[-256:], make_period_bands(256))
    current = np.full(6, 1 / 6)
    target = stacked_exposure(current, estimate.betas)
    solution = solve_mpc(
        current,
        estimate.betas,
        estimate.asset_covariances,
        target,
        config=MPCConfig(horizon=3, beta_uncertainty_radius=0.05, covariance_inflation=0.25),
    )

    assert solution.status.startswith("optimal")
    assert np.allclose(solution.planned_weights.sum(axis=1), 1.0, atol=1e-6)


def test_demo_controller_moves_toward_the_attainable_target():
    result = run_demo(seed=8)

    assert result["controller_exposure_error"] < result["initial_exposure_error"]
    assert result["solver_failures"] == 0


def test_walk_forward_uses_only_one_trade_at_each_decision():
    process = generate_synthetic_process(observations=700, seed=9)
    bands = make_period_bands(256)
    estimate = estimate_spectral_factor_model(process.asset_returns[-256:], process.factor_returns[-256:], bands)
    target = stacked_exposure(np.full(6, 1 / 6), estimate.betas)
    result = run_walk_forward(
        process.asset_returns,
        process.factor_returns,
        target,
        window_length=256,
        test_steps=12,
        config=MPCConfig(horizon=4),
    )

    assert result.weights.shape == (13, 6)
    assert result.trades.shape == (12, 6)
    assert result.forecast_paths.shape == (12, 4, 6)
    assert result.planned_exposure_errors.shape == (12, 4)
    assert result.planned_band_risk.shape == (12, 4, 3)
    assert np.allclose(result.weights.sum(axis=1), 1.0, atol=1e-6)


def test_state_estimators_return_finite_causal_forecasts():
    process = generate_synthetic_process(observations=300, seed=10)
    history = process.factor_returns[:200]
    for estimator in (RollingMeanEstimator(32), AR1Estimator(), KalmanLocalLevelEstimator()):
        forecast = estimator.forecast(history)
        path = estimator.forecast_path(history, 5)
        assert forecast.shape == (2,)
        assert path.shape == (5, 2)
        assert np.all(np.isfinite(forecast))


def test_ar1_and_kalman_forecasts_are_evaluable():
    process = generate_synthetic_process(observations=300, seed=11)
    assert one_step_mse(AR1Estimator(), process.factor_returns, 64) > 0
    assert one_step_mse(KalmanLocalLevelEstimator(), process.factor_returns, 64) > 0


def test_horizon_mse_reports_a_value_for_each_future_step():
    process = generate_synthetic_process(observations=300, seed=12)
    errors = horizon_mse(AR1Estimator(), process.factor_returns, 64, 6)

    assert errors.shape == (6,)
    assert np.all(errors >= 0)


def test_stochastic_mpc_shares_the_root_trade():
    process = generate_synthetic_process(observations=700, seed=13)
    estimate = estimate_spectral_factor_model(process.asset_returns[-256:], process.factor_returns[-256:], make_period_bands(256))
    current = np.full(6, 1 / 6)
    target = stacked_exposure(current, estimate.betas)
    path = np.zeros((4, 6))
    scenarios = bootstrap_scenarios(process.asset_returns[-256:], path, scenario_count=3, seed=3)
    solution = solve_stochastic_mpc(
        current,
        estimate.betas,
        estimate.asset_covariances,
        target,
        scenarios,
        np.full(3, 1 / 3),
        exposure_weight=40.0,
    )

    assert solution.status.startswith("optimal")
    assert np.allclose(solution.planned_trades[:, 0, :], solution.planned_trades[0, 0, :], atol=1e-5)
    assert np.abs(solution.first_trade).sum() <= 0.12 + 1e-5


def test_regime_change_changes_the_observed_spectral_covariance():
    process = generate_synthetic_process(observations=800, seed=14, regime_change_at=500)
    bands = make_period_bands(128)
    before = estimate_spectral_factor_model(process.asset_returns[300:428], process.factor_returns[300:428], bands)
    after = estimate_spectral_factor_model(process.asset_returns[550:678], process.factor_returns[550:678], bands)

    assert not np.allclose(before.asset_covariances, after.asset_covariances)


def test_process_families_expose_linear_nonlinear_and_distribution_truth():
    for family in ("multiscale_ar", "regime_switching", "stochastic_volatility", "nonlinear_factor"):
        process = generate_synthetic_process(observations=400, seed=14, process_family=family)

        assert process.asset_returns.shape == process.linear_asset_returns.shape
        assert process.asset_returns.shape == process.nonlinear_asset_returns.shape
        assert process.factor_components.shape == (400, 3, 2)
        assert process.parameters.component_covariances.shape == (3, 2, 2)
        assert np.all(np.linalg.eigvalsh(process.parameters.component_covariances) >= -1e-10)
    nonlinear = generate_synthetic_process(
        config=SyntheticConfig(observations=400, seed=14, process_family="nonlinear_factor")
    )
    assert np.any(np.abs(nonlinear.nonlinear_asset_returns) > 0)


def test_stochastic_walk_forward_executes_root_actions_repeatedly():
    process = generate_synthetic_process(observations=500, seed=15)
    target = np.zeros(6)
    result = run_stochastic_walk_forward(
        process.asset_returns,
        process.factor_returns,
        target,
        window_length=128,
        test_steps=4,
        scenario_count=3,
        horizon=3,
        state_estimator=AR1Estimator(),
    )

    assert result.trades.shape == (4, 6)
    assert result.forecast_paths.shape == (4, 3, 6)
    assert result.transaction_costs.shape == (4,)
    assert np.all(result.transaction_costs >= 0)
    assert np.allclose(result.transaction_costs, 0.001 * np.abs(result.trades).sum(axis=1))


@pytest.mark.parametrize("window_length", [128, 256, 512])
def test_period_bands_partition_the_positive_dft_indices(window_length):
    bands = make_period_bands(window_length)
    indices = [index for band in bands for index in band.indices]

    assert sorted(indices) == list(range(1, window_length // 2 + 1))


@pytest.mark.parametrize("window_length", [255, 256])
def test_band_covariances_sum_to_the_sample_covariance(window_length):
    process = generate_synthetic_process(observations=600, seed=21)
    assets = process.asset_returns[-window_length:]
    factors = process.factor_returns[-window_length:]
    estimate = estimate_spectral_factor_model(assets, factors, make_period_bands(window_length))

    assert np.allclose(estimate.factor_covariances.sum(axis=0), np.cov(factors, rowvar=False, ddof=0), rtol=1e-8)


def test_one_factor_band_beta_is_the_band_covariance_ratio():
    rng = np.random.default_rng(0)
    factor = rng.normal(size=(256, 1))
    asset = 0.7 * factor + 0.3 * rng.normal(size=(256, 1))
    bands = make_period_bands(256)
    estimate = estimate_spectral_factor_model(asset, factor, bands)
    factor_dft = np.fft.fft(factor[:, 0] - factor.mean())
    asset_dft = np.fft.fft(asset[:, 0] - asset.mean())

    for band, beta in zip(bands, estimate.betas[:, 0, 0]):
        indices = list(band.indices) + [256 - k for k in band.indices if 2 * k != 256]
        covariance = np.real(np.conj(factor_dft[indices]) @ asset_dft[indices])
        variance = np.real(np.conj(factor_dft[indices]) @ factor_dft[indices])
        assert beta == pytest.approx(covariance / variance, rel=1e-6)


def test_population_band_betas_match_long_sample_estimates():
    window = 2048
    bands = make_period_bands(window)
    errors = []
    for seed in range(3):
        process = generate_synthetic_process(observations=2400, seed=seed, randomized=False)
        estimate = estimate_spectral_factor_model(process.asset_returns[-window:], process.factor_returns[-window:], bands)
        population = population_band_betas(
            process.parameters, process.true_betas, tuple(band.indices for band in bands), window
        )
        errors.append(np.abs(estimate.betas - population).mean(axis=(1, 2)))
    mean_error = np.mean(errors, axis=0)

    assert np.all(mean_error < 0.04)
    # The component betas are not the estimator target: the high band mixes components.
    assert np.abs(population[2] - process.true_betas[2]).mean() > 3 * mean_error[2]


def test_spectral_trend_forecast_moves_toward_the_post_break_betas():
    window = 512
    bands = make_period_bands(window)
    for seed in (14, 15, 16):
        process = generate_synthetic_process(observations=1100, seed=seed, regime_change_at=600, randomized=False)
        decision = 800
        assets = process.asset_returns[decision - window : decision]
        factors = process.factor_returns[decision - window : decision]
        beta_path = forecast_spectral_path(assets, factors, bands, horizon=6).betas
        level = estimate_spectral_factor_model(assets, factors, bands).betas
        truth = population_band_betas(
            process.parameters, process.active_betas[decision], tuple(band.indices for band in bands), window
        )

        level_error = np.abs(level[2] - truth[2]).mean()
        errors = [np.abs(betas[2] - truth[2]).mean() for betas in beta_path]
        assert errors[-1] < level_error
        assert np.all(np.diff(errors) < 0)


def test_spectral_forecast_for_a_step_does_not_depend_on_the_planning_horizon():
    process = generate_synthetic_process(observations=800, seed=4)
    assets, factors = process.asset_returns[-256:], process.factor_returns[-256:]
    bands = make_period_bands(256)
    short = forecast_spectral_path(assets, factors, bands, horizon=3)
    long = forecast_spectral_path(assets, factors, bands, horizon=6)

    for field in ("betas", "asset_covariances", "factor_covariances", "residual_covariances"):
        assert np.allclose(getattr(short, field), getattr(long, field)[:3])


def test_unattainable_target_reports_a_positive_projection_gap():
    betas = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    weights, gap = attainable_target(betas, np.array([1.0, 1.0]), weight_upper=1.0)

    assert weights == pytest.approx([0.5, 0.5], abs=1e-5)
    assert gap == pytest.approx(np.sqrt(0.5), abs=1e-5)


def test_checkpoint_limit_bounds_cumulative_turnover_including_round_trips():
    current = np.array([0.4, 0.3, 0.3])
    alternating_returns = np.array([[0.0, 0.0, 10.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])
    solution = solve_mpc(
        current,
        np.zeros((1, 1, 3)),
        np.zeros((1, 3, 3)),
        np.zeros(1),
        expected_returns=alternating_returns,
        config=MPCConfig(
            horizon=4, exposure_weight=0.0, turnover_l2=0.0, turnover_l1=0.0, return_weight=1.0,
            weight_upper=1.0, trade_limit=0.4, checkpoint_turnover_limit=0.1,
        ),
    )
    turnover = np.abs(solution.planned_trades).sum(axis=1)

    assert turnover[:2].sum() <= 0.1 + 1e-6
    assert turnover.sum() <= 0.1 + 1e-6


def test_one_step_mpc_applies_the_checkpoint_limit():
    solution = solve_mpc(
        np.array([0.5, 0.5]),
        np.zeros((1, 1, 2)),
        np.zeros((1, 2, 2)),
        np.zeros(1),
        expected_returns=np.array([0.0, 10.0]),
        config=MPCConfig(
            horizon=1, exposure_weight=0.0, turnover_l2=0.0, turnover_l1=0.0, return_weight=1.0,
            weight_upper=1.0, trade_limit=1.0, checkpoint_turnover_limit=0.2,
        ),
    )

    assert np.abs(solution.first_trade).sum() == pytest.approx(0.2, abs=1e-6)


def test_robust_objective_equals_the_worst_case_exposure_cost():
    rng = np.random.default_rng(3)
    betas = rng.normal(size=(2, 2, 4))
    current = np.full(4, 0.25)
    target = rng.normal(size=4)
    radius, weight = 0.3, 5.0
    config = MPCConfig(
        horizon=1, exposure_weight=weight, risk_weights=np.zeros(2), turnover_l2=0.0, turnover_l1=0.0,
        weight_upper=1.0, trade_limit=1.0, checkpoint_turnover_limit=2.0, beta_uncertainty_radius=radius,
    )
    solution = solve_mpc(current, betas, np.zeros((2, 4, 4)), target, config=config)
    planned = solution.planned_weights[1]
    stacked = np.vstack(list(betas))
    error = stacked @ planned - target
    adversary = radius * np.outer(error / np.linalg.norm(error), planned / np.linalg.norm(planned))
    worst_case = weight * np.linalg.norm((stacked + adversary) @ planned - target) ** 2

    assert solution.objective_value == pytest.approx(worst_case, rel=1e-5)
    for _ in range(200):
        perturbation = rng.normal(size=stacked.shape)
        perturbation *= radius / np.linalg.norm(perturbation, 2)
        assert weight * np.linalg.norm((stacked + perturbation) @ planned - target) ** 2 <= worst_case + 1e-9


def test_walk_forward_executes_the_root_trade_and_then_drifts():
    process = generate_synthetic_process(observations=500, seed=19)
    result = run_walk_forward(
        process.asset_returns, process.factor_returns, np.zeros(6),
        window_length=128, test_steps=6, config=MPCConfig(horizon=3),
    )

    for step in range(6):
        post_trade = result.weights[step] + result.trades[step]
        grown = post_trade * (1.0 + process.asset_returns[128 + step])
        assert np.allclose(result.weights[step + 1], grown / grown.sum(), atol=1e-10)
        expected_return = post_trade @ process.asset_returns[128 + step] - 0.001 * np.abs(result.trades[step]).sum()
        assert result.portfolio_returns[step] == pytest.approx(expected_return, abs=1e-12)


def test_walk_forward_decisions_do_not_use_future_returns():
    process = generate_synthetic_process(observations=500, seed=20)
    window, steps, perturb_from = 128, 6, 131
    kwargs = dict(window_length=window, test_steps=steps, config=MPCConfig(horizon=3), state_estimator=AR1Estimator())
    baseline = run_walk_forward(process.asset_returns, process.factor_returns, np.zeros(6), **kwargs)
    assets = process.asset_returns.copy()
    factors = process.factor_returns.copy()
    assets[perturb_from:] *= 3.0
    factors[perturb_from:] *= -2.0
    perturbed = run_walk_forward(assets, factors, np.zeros(6), **kwargs)

    # The decision at time t sees only rows [t - window, t), so decisions t <= perturb_from are unchanged.
    unchanged = perturb_from - window + 1
    assert np.allclose(baseline.trades[:unchanged], perturbed.trades[:unchanged], atol=1e-8)
    assert not np.allclose(baseline.trades[unchanged:], perturbed.trades[unchanged:], atol=1e-6)


def _mpc_case(seed: int, horizon: int):
    """Return time-varying MPC data from a causal spectral forecast."""

    process = generate_synthetic_process(observations=700, seed=seed)
    bands = make_period_bands(256)
    assets, factors = process.asset_returns[-256:], process.factor_returns[-256:]
    forecast = forecast_spectral_path(assets, factors, bands, horizon=horizon)
    beta_path, covariance_path = forecast.betas, forecast.asset_covariances
    current = np.full(6, 1 / 6)
    base_target = 0.9 * stacked_exposure(current, beta_path[0]) + 0.05
    target_path = adaptive_target_path(base_target, covariance_path, np.full(3, 2.5e-5))
    expected = AR1Estimator().forecast_path(assets, horizon)
    components = {
        "factor_covariances": forecast.factor_covariances,
        "residual_covariances": forecast.residual_covariances,
    }
    return current, beta_path, covariance_path, target_path, expected, components


EQUIVALENCE_CONFIGS = {
    "nominal": MPCConfig(horizon=6, exposure_weight=40.0, risk_weights=np.array([2.0, 1.0, 4.0]), return_weight=0.05),
    "robust": MPCConfig(
        horizon=6, exposure_weight=40.0, risk_weights=np.array([2.0, 1.0, 4.0]), return_weight=0.05,
        beta_uncertainty_radius=0.05, covariance_inflation=0.25,
    ),
    # Band variances are near 1e-5, so the risk term needs large weights to shape the solution.
    "risk_dominated": MPCConfig(
        horizon=6, exposure_weight=0.01, risk_weights=np.array([2.0e3, 1.0e3, 4.0e3]),
        beta_uncertainty_radius=0.05, covariance_inflation=0.25,
    ),
    # Decomposed risk: no total band risk, one large low-band market weight, and residual risk.
    "factor_and_residual_risk": MPCConfig(
        horizon=6, exposure_weight=1.0, risk_weights=np.zeros(3),
        factor_risk_weights=np.array([[20.0, 1.0], [1.0, 1.0], [2.0, 2.0]]),
        residual_risk_weights=np.array([1.0, 1.0, 3.0]), normalize_risk=True,
        beta_uncertainty_radius=0.05,
    ),
    "per_asset_bounds": MPCConfig(
        horizon=6, exposure_weight=40.0, return_weight=0.05,
        weight_lower=np.array([0.0, 0.05, 0.0, 0.10, 0.0, 0.0]),
        weight_upper=np.array([0.30, 0.45, 0.60, 0.45, 0.20, 0.45]),
    ),
    "band_exposure_weights": MPCConfig(
        horizon=6, exposure_weight=40.0, exposure_weights=np.array([[0.0, 0.2], [0.5, 1.0], [1.0, 3.0]]),
        beta_uncertainty_radius=0.05, return_weight=0.05,
    ),
    "binding_turnover": MPCConfig(horizon=5, exposure_weight=40.0, trade_limit=0.05, checkpoint_turnover_limit=0.08),
    "one_step": MPCConfig(horizon=1, exposure_weight=40.0, return_weight=0.05),
}


@pytest.mark.parametrize("name", list(EQUIVALENCE_CONFIGS))
def test_parametric_mpc_matches_the_reference_solver(name):
    config = EQUIVALENCE_CONFIGS[name]
    current, betas, covariances, targets, expected, components = _mpc_case(seed=13, horizon=config.horizon)
    reference = solve_mpc(current, betas, covariances, targets, expected_returns=expected, config=config, **components)
    controller = ParametricMPC(6, 3, 2, config)
    solution = controller.solve(current, betas, covariances, targets, expected_returns=expected, **components)

    assert controller.is_dpp
    assert solution.objective_value == pytest.approx(reference.objective_value, rel=1e-6, abs=1e-9)
    assert np.allclose(solution.planned_weights, reference.planned_weights, atol=1e-5)
    assert np.allclose(solution.planned_trades, reference.planned_trades, atol=1e-5)


def test_parametric_mpc_matches_the_reference_after_reuse_with_new_data():
    config = EQUIVALENCE_CONFIGS["nominal"]
    controller = ParametricMPC(6, 3, 2, config)
    for seed in (21, 22, 23):
        current, betas, covariances, targets, expected, components = _mpc_case(seed=seed, horizon=config.horizon)
        current = np.array([0.30, 0.10, 0.20, 0.15, 0.15, 0.10]) if seed == 22 else current
        reference = solve_mpc(current, betas, covariances, targets, expected_returns=expected, config=config, **components)
        solution = controller.solve(current, betas, covariances, targets, expected_returns=expected, **components)

        assert solution.objective_value == pytest.approx(reference.objective_value, rel=1e-6, abs=1e-9)
        assert np.allclose(solution.planned_weights, reference.planned_weights, atol=1e-5)


def test_parametric_mpc_rejects_data_with_other_dimensions():
    current, betas, covariances, targets, expected, components = _mpc_case(seed=13, horizon=3)
    controller = ParametricMPC(6, 3, 1, MPCConfig(horizon=3))

    with pytest.raises(ValueError, match="bands, factors, assets"):
        controller.solve(current, betas, covariances, targets, expected_returns=expected)


def _low_band_market_risk(weights, betas, factor_covariances):
    exposure = betas[0, 0] @ weights
    return exposure**2 * factor_covariances[0, 0, 0]


def test_factor_risk_weight_reduces_the_risk_of_its_factor_and_band():
    current, betas, covariances, targets, expected, components = _mpc_case(seed=13, horizon=4)
    base = dict(horizon=4, exposure_weight=1.0, risk_weights=np.zeros(3), normalize_risk=True)
    factor_weights = np.ones((3, 2))
    risks = []
    for low_market_weight in (1.0, 50.0):
        factor_weights[0, 0] = low_market_weight
        config = MPCConfig(**base, factor_risk_weights=factor_weights.copy())
        solution = ParametricMPC(6, 3, 2, config).solve(current, betas, covariances, targets, **components)
        risks.append(_low_band_market_risk(solution.planned_weights[-1], betas[-1], components["factor_covariances"][-1]))

    assert risks[1] < 0.8 * risks[0]


def test_normalized_risk_does_not_depend_on_the_variance_unit():
    current, betas, covariances, targets, expected, components = _mpc_case(seed=13, horizon=4)
    config = MPCConfig(
        horizon=4, exposure_weight=1.0, risk_weights=np.array([1.0, 1.0, 2.0]),
        factor_risk_weights=np.ones((3, 2)), residual_risk_weights=np.ones(3), normalize_risk=True,
    )
    controller = ParametricMPC(6, 3, 2, config)
    daily = controller.solve(current, betas, covariances, targets, **components)
    scaled_components = {name: 252.0 * value for name, value in components.items()}
    annual = controller.solve(current, betas, 252.0 * covariances, targets, **scaled_components)

    assert np.allclose(daily.planned_weights, annual.planned_weights, atol=1e-5)


def test_normalized_risk_changes_the_solution_where_raw_risk_does_not():
    current, betas, covariances, targets, expected, components = _mpc_case(seed=13, horizon=4)
    solutions = {}
    for normalize in (False, True):
        config = MPCConfig(horizon=4, exposure_weight=1.0, risk_weights=np.array([2.0, 1.0, 4.0]), normalize_risk=normalize)
        solutions[normalize] = ParametricMPC(6, 3, 2, config).solve(current, betas, covariances, targets)
    no_risk = ParametricMPC(6, 3, 2, MPCConfig(horizon=4, exposure_weight=1.0, risk_weights=np.zeros(3))).solve(
        current, betas, covariances, targets
    )

    assert np.allclose(solutions[False].planned_weights, no_risk.planned_weights, atol=1e-3)
    assert not np.allclose(solutions[True].planned_weights, no_risk.planned_weights, atol=1e-2)


def test_positive_factor_risk_weights_require_factor_covariances():
    current, betas, covariances, targets, expected, components = _mpc_case(seed=13, horizon=3)
    config = MPCConfig(horizon=3, factor_risk_weights=np.ones((3, 2)))

    with pytest.raises(ValueError, match="factor_covariances is required"):
        solve_mpc(current, betas, covariances, targets, config=config)


def test_cash_asset_has_zero_estimated_betas_and_risk():
    process = with_cash_asset(generate_synthetic_process(observations=600, seed=3))
    estimate = estimate_spectral_factor_model(process.asset_returns[-256:], process.factor_returns[-256:], make_period_bands(256))

    assert process.asset_returns.shape[1] == 7
    assert np.allclose(estimate.betas[:, :, -1], 0.0)
    assert np.all(estimate.asset_covariances[:, -1, -1] < 1e-7)
    assert np.allclose(process.true_betas[:, :, -1], 0.0)


def test_cash_makes_a_de_risked_exposure_target_attainable():
    process = generate_synthetic_process(observations=600, seed=3)
    with_cash = with_cash_asset(process)
    bands = make_period_bands(256)
    indices = tuple(band.indices for band in bands)
    risky_betas = population_band_betas(process.parameters, process.true_betas, indices, 256)
    cash_betas = population_band_betas(with_cash.parameters, with_cash.true_betas, indices, 256)
    target = 0.6 * stacked_exposure(np.full(6, 1 / 6), risky_betas)

    _, risky_gap = attainable_target(risky_betas, target)
    weights, cash_gap = attainable_target(cash_betas, target)

    assert risky_gap > 0.3
    assert cash_gap == pytest.approx(0.0, abs=1e-4)
    assert weights[-1] == pytest.approx(0.4, abs=1e-3)


def test_walk_forward_controller_holds_cash_to_reach_a_de_risked_target():
    process = with_cash_asset(generate_synthetic_process(observations=500, seed=3))
    estimate = estimate_spectral_factor_model(process.asset_returns[:128], process.factor_returns[:128], make_period_bands(128))
    risky_equal = np.append(np.full(6, 1 / 6), 0.0)
    result = run_walk_forward(
        process.asset_returns, process.factor_returns, 0.6 * stacked_exposure(risky_equal, estimate.betas),
        window_length=128, test_steps=8, initial_weights=risky_equal,
        config=MPCConfig(horizon=3, trade_limit=0.2, checkpoint_turnover_limit=1.0),
    )

    assert result.weights[-1, -1] > 0.25


def _fred_payload(rows: str) -> bytes:
    return ("observation_date,DGS10\n" + rows).encode()


def test_fred_parser_drops_missing_observations():
    series = _parse_fred_csv(_fred_payload("2020-01-02,1.88\n2020-01-03,.\n2020-01-06,1.81\n"), "DGS10")

    assert list(series.index.strftime("%Y-%m-%d")) == ["2020-01-02", "2020-01-06"]
    assert series.iloc[-1] == pytest.approx(1.81)


def test_rates_factor_is_the_negative_yield_change_with_holidays_carried_forward():
    yields = _parse_fred_csv(_fred_payload("2020-10-09,0.78\n2020-10-12,.\n2020-10-13,0.73\n"), "DGS10")
    dates = pd.DatetimeIndex(["2020-10-09", "2020-10-12", "2020-10-13"])
    factor = rates_factor(yields, dates)

    assert np.isnan(factor.iloc[0])
    assert factor.iloc[1] == pytest.approx(0.0)
    assert factor.iloc[2] == pytest.approx(0.0005)


def test_real_market_data_adds_rates_factor_and_cash_asset():
    dates = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.DataFrame(
        {"SPY": 100.0 * np.cumprod(np.full(dates.size, 1.001)), "IEF": 100.0 * np.cumprod(np.full(dates.size, 1.0005))},
        index=dates,
    )
    factors = pd.DataFrame(
        {"Mkt-RF": 0.001, "SMB": 0.0, "HML": 0.0, "RMW": 0.0, "CMA": 0.0, "Mom": 0.0, "RF": 0.0001}, index=dates
    )
    yields = pd.Series(2.0 - 0.01 * np.arange(dates.size), index=dates)

    data = prepare_real_market_data(prices, factors, {"SPY": 0.6, "IEF": 0.4}, treasury_yield=yields, include_cash=True)

    assert list(data.factor_returns.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "RATES"]
    assert np.allclose(data.factor_returns["RATES"], 0.0001)
    assert list(data.total_asset_returns.columns) == ["SPY", "IEF", "CASH"]
    assert np.allclose(data.total_asset_returns["CASH"], data.risk_free)
    assert np.allclose(data.excess_asset_returns["CASH"], 0.0)
    assert data.benchmark_weights.to_dict() == {"SPY": 0.6, "IEF": 0.4, "CASH": 0.0}
    assert list(data.prices.columns) == ["SPY", "IEF", "CASH"]


def test_per_asset_bounds_let_cash_exceed_the_risky_asset_cap():
    process = with_cash_asset(generate_synthetic_process(observations=600, seed=3))
    estimate = estimate_spectral_factor_model(process.asset_returns[-256:], process.factor_returns[-256:], make_period_bands(256))
    current = np.append(np.full(6, 1 / 6), 0.0)
    upper = np.append(np.full(6, 0.45), 1.0)
    base = dict(horizon=6, exposure_weight=40.0, trade_limit=0.3, checkpoint_turnover_limit=2.0)
    capped = solve_mpc(current, estimate.betas, estimate.asset_covariances, np.zeros(6), config=MPCConfig(**base))
    per_asset = ParametricMPC(7, 3, 2, MPCConfig(**base, weight_upper=upper)).solve(
        current, estimate.betas, estimate.asset_covariances, np.zeros(6)
    )

    assert capped.planned_weights[-1, -1] == pytest.approx(0.45, abs=1e-5)
    assert per_asset.planned_weights[-1, -1] > 0.8
    assert np.all(per_asset.planned_weights <= upper + 1e-6)


def test_attainable_target_accepts_per_asset_upper_bounds():
    betas = np.array([[[1.0, 0.0, 0.0]]])
    _, scalar_gap = attainable_target(betas, np.array([0.0]), weight_upper=0.45)
    weights, gap = attainable_target(betas, np.array([0.0]), weight_upper=np.array([0.45, 0.45, 1.0]))

    # The gap is sqrt(objective), so a solver tolerance near 1e-9 on the objective gives about 1e-5 on the gap.
    assert scalar_gap == pytest.approx(0.1, abs=1e-4)
    assert gap == pytest.approx(0.0, abs=1e-4)
    assert weights[0] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize(
    ("lower", "upper", "message"),
    [
        (0.0, np.ones(2), "shape"),
        (np.array([0.5, 0.0, 0.0]), np.array([0.4, 1.0, 1.0]), "must not exceed"),
        (0.0, np.array([0.3, 0.3, 0.3]), "sum to one"),
        (np.array([0.5, 0.5, 0.5]), 1.0, "sum to one"),
    ],
)
def test_asset_bounds_reject_invalid_or_infeasible_bounds(lower, upper, message):
    with pytest.raises(ValueError, match=message):
        asset_bounds(lower, upper, 3)


def test_sharpe_ratio_subtracts_the_risk_free_rate():
    rng = np.random.default_rng(5)
    risk_free = np.full(252, 0.0002)
    returns = risk_free + rng.normal(0.0, 1e-5, size=252)
    result = WalkForwardResult(
        weights=np.ones((253, 1)), trades=np.zeros((252, 1)), portfolio_returns=returns,
        transaction_costs=np.zeros(252), target_errors=np.zeros(252), expected_returns=np.zeros((252, 1)),
        forecast_paths=np.zeros((252, 1, 1)), planned_exposure_errors=np.zeros((252, 1)),
        planned_band_risk=np.zeros((252, 1, 1)), solver_statuses=("optimal",) * 252,
    )

    assert _performance(result)["sharpe"] > 100
    assert abs(_performance(result, risk_free)["sharpe"]) < 3


def test_rebalanced_hold_portfolio_trades_back_to_target_weights():
    from multihorizon_control.experiment import _hold_portfolio

    returns = np.tile(np.array([[0.02, -0.01]]), (6, 1))
    target = np.array([0.6, 0.4])
    drift = _hold_portfolio(returns, 0, 6, target)
    monthly = _hold_portfolio(returns, 0, 6, target, rebalance_every=3, transaction_cost_rate=0.001)

    assert np.all(drift.trades == 0)
    assert drift.weights[-1, 0] > 0.6
    assert np.allclose(monthly.weights[3] + monthly.trades[3], target)
    assert np.count_nonzero(np.abs(monthly.trades).sum(axis=1)) == 1
    assert monthly.transaction_costs[3] == pytest.approx(0.001 * np.abs(monthly.trades[3]).sum())


def test_zero_band_exposure_weight_releases_that_band_target():
    current, betas, covariances, targets, expected, components = _mpc_case(seed=13, horizon=4)
    config = MPCConfig(horizon=4, exposure_weight=40.0, exposure_weights=np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]]))
    controller = ParametricMPC(6, 3, 2, config)
    moved_targets = targets.copy()
    moved_targets[:, :2] += 5.0
    original = controller.solve(current, betas, covariances, targets)
    moved = controller.solve(current, betas, covariances, moved_targets)
    uniform = ParametricMPC(6, 3, 2, MPCConfig(horizon=4, exposure_weight=40.0)).solve(current, betas, covariances, moved_targets)

    assert np.allclose(original.planned_weights, moved.planned_weights, atol=1e-6)
    assert not np.allclose(original.planned_weights, uniform.planned_weights, atol=1e-3)


def test_horizon_bootstrap_differences_are_exact_for_scaled_copies():
    from utils.report_tables import horizon_bootstrap

    rng = np.random.default_rng(3)
    base = 0.01 * rng.standard_normal(3000)
    daily = pd.DataFrame({"benchmark": base, "copy": base, "double": 2.0 * base})
    result = horizon_bootstrap(daily, "benchmark", horizons=(1, 21), block=100, resamples=50)

    for horizon in (1, 21):
        assert np.allclose(result.loc["copy", horizon].to_numpy(), 0.0)
        double = result.loc["double", horizon]
        assert double["low"] < double["difference"] < double["high"]
        assert double["difference"] > 0.0


def _loop_reference_estimate(assets, factors, bands, ridge=1e-8):
    """The original per-band loop of the estimator, kept as an independent reference."""

    length = assets.shape[0]
    asset_dft = np.fft.fft(assets - assets.mean(axis=0), axis=0)
    factor_dft = np.fft.fft(factors - factors.mean(axis=0), axis=0)

    def psd(matrix):
        values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
        return (vectors * np.maximum(values, 1e-10)) @ vectors.T

    betas, asset_covariances = [], []
    for band in bands:
        index = sorted(set(band.indices) | {(-k) % length for k in band.indices if 2 * k != length})
        factor_cov = psd(np.einsum("ti,tj->ij", factor_dft[index].conj(), factor_dft[index]).real / length**2)
        cross = np.einsum("ti,tj->ij", factor_dft[index].conj(), asset_dft[index]).real / length**2
        beta = np.linalg.solve(factor_cov + ridge * np.eye(factors.shape[1]), cross)
        residual = asset_dft[index] - factor_dft[index] @ beta
        residual_cov = np.diag(np.maximum(np.einsum("ti,ti->i", residual.conj(), residual).real / length**2, ridge))
        betas.append(beta)
        asset_covariances.append(psd(beta.T @ factor_cov @ beta + residual_cov))
    return np.asarray(betas), np.asarray(asset_covariances)


def test_batched_estimator_matches_the_loop_reference():
    process = generate_synthetic_process(observations=400, seed=21)
    bands = make_period_bands(256)
    estimate = estimate_spectral_factor_model(process.asset_returns[-256:], process.factor_returns[-256:], bands)
    betas, asset_covariances = _loop_reference_estimate(process.asset_returns[-256:], process.factor_returns[-256:], bands)
    assert np.allclose(estimate.betas, betas, rtol=1e-12, atol=1e-15)
    assert np.allclose(estimate.asset_covariances, asset_covariances, rtol=1e-12, atol=1e-18)


def test_spectral_path_matches_per_date_forecasts_across_chunks():
    process = generate_synthetic_process(observations=420, seed=22)
    bands = make_period_bands(128)
    times = np.arange(128, 151)
    path = forecast_spectral_paths(
        process.asset_returns, process.factor_returns, bands, 4, window_length=128, decision_times=times, chunk_size=7
    )
    for index, t in enumerate(times):
        window = slice(t - 128, t)
        forecast = forecast_spectral_path(process.asset_returns[window], process.factor_returns[window], bands, 4)
        estimate = estimate_spectral_factor_model(process.asset_returns[window], process.factor_returns[window], bands)
        assert np.array_equal(path.latest_betas[index], estimate.betas)
        for field in ("betas", "asset_covariances", "factor_covariances", "residual_covariances"):
            assert np.array_equal(getattr(path.forecast, field)[index], getattr(forecast, field))
    with pytest.raises(ValueError):
        forecast_spectral_paths(process.asset_returns, process.factor_returns, bands, 4, window_length=128,
                                decision_times=np.array([127]))


def test_walk_forward_with_a_shared_spectral_path_is_identical():
    process = generate_synthetic_process(observations=360, seed=23)
    target = stacked_exposure(np.full(6, 1 / 6), estimate_spectral_factor_model(
        process.asset_returns[:256], process.factor_returns[:256], make_period_bands(256)).betas)
    config = MPCConfig(horizon=4, exposure_weight=40.0)
    kwargs = dict(window_length=256, test_steps=20, config=config)
    own = run_walk_forward(process.asset_returns, process.factor_returns, target, **kwargs)
    path = forecast_spectral_paths(
        process.asset_returns, process.factor_returns, make_period_bands(256), 4,
        window_length=256, decision_times=np.arange(256, 276),
    )
    shared = run_walk_forward(process.asset_returns, process.factor_returns, target, spectral_path=path, **kwargs)
    assert np.array_equal(own.weights, shared.weights)
    assert np.array_equal(own.target_errors, shared.target_errors)
    wrong = forecast_spectral_paths(
        process.asset_returns, process.factor_returns, make_period_bands(256), 3,
        window_length=256, decision_times=np.arange(256, 276),
    )
    with pytest.raises(ValueError):
        run_walk_forward(process.asset_returns, process.factor_returns, target, spectral_path=wrong, **kwargs)
