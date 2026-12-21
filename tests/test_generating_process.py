import numpy as np
import pandas as pd
import pytest

from multihorizon_control.generating_process import (
    GarchParameters,
    ModeSpectrum,
    ProcessModelConfig,
    fit_garch,
    fit_mode_spectrum,
    fit_process_model,
    garch_variances,
    garch_volatility_path,
    half_life_coefficients,
    horizon_covariance,
    path_covariance,
    sample_autocovariance,
    white_spectrum,
)
from multihorizon_control.process_experiment import (
    MethodSpec,
    evaluation_portfolios,
    multivariate_score,
    newey_west_t,
    portfolio_scores,
    run_forecast_test,
)


def _simulate_garch(alpha: float, beta: float, length: int, rng: np.random.Generator) -> np.ndarray:
    long_run = 1e-4
    omega = long_run * (1 - alpha - beta)
    variance = long_run
    values = np.empty(length)
    for t in range(length):
        values[t] = np.sqrt(variance) * rng.standard_normal()
        variance = omega + alpha * values[t] ** 2 + beta * variance
    return values


def _simulate_modes(length: int, rng: np.random.Generator) -> tuple[np.ndarray, ModeSpectrum]:
    """White noise plus a slow AR(1) component that loads on both assets."""

    phi = half_life_coefficients((63.0,))[0]
    loading = np.array([0.4, 0.25])
    slow = np.zeros(length)
    shocks = rng.standard_normal(length) * np.sqrt(1 - phi**2)
    for t in range(1, length):
        slow[t] = phi * slow[t - 1] + shocks[t]
    mixing = np.array([[1.0, 0.0], [0.3, 0.9]])
    values = rng.standard_normal((length, 2)) @ mixing + slow[:, None] * loading[None, :]
    truth = ModeSpectrum(np.array([phi]), mixing.T @ mixing, np.outer(loading, loading)[None], np.zeros((2, 2)))
    return values, truth


def test_garch_recursion_matches_a_loop():
    rng = np.random.default_rng(0)
    returns = 0.01 * rng.standard_normal((300, 2))
    params = GarchParameters(np.array([0.05, 0.1]), np.array([0.9, 0.8]), np.array([1e-4, 2e-4]))
    variances = garch_variances(returns, params)
    omega = params.long_run_variance * (1 - params.persistence)
    expected = np.empty((301, 2))
    expected[0] = params.long_run_variance
    for t in range(300):
        expected[t + 1] = omega + params.alpha * returns[t] ** 2 + params.beta * expected[t]
    assert np.allclose(variances, expected)


def test_garch_fit_recovers_the_parameters():
    values = _simulate_garch(0.08, 0.90, 20_000, np.random.default_rng(1))
    params = fit_garch(values[:, None])
    assert params.alpha[0] == pytest.approx(0.08, abs=0.02)
    assert params.beta[0] == pytest.approx(0.90, abs=0.03)


def test_garch_volatility_path_reverts_to_the_long_run_level():
    params = GarchParameters(np.array([0.1]), np.array([0.85]), np.array([1e-4]))
    path = garch_volatility_path(np.array([4e-4]), params, 400)
    assert path[0, 0] ** 2 == pytest.approx(4e-4)
    assert path[1, 0] ** 2 == pytest.approx(1e-4 + 0.95 * 3e-4)
    assert path[-1, 0] ** 2 == pytest.approx(1e-4, rel=1e-6)


def test_sample_autocovariance_matches_the_direct_sum():
    values = np.random.default_rng(2).standard_normal((200, 2))
    centered = values - values.mean(axis=0)
    gamma = sample_autocovariance(values, 5)
    for lag in range(6):
        direct = centered[lag:].T @ centered[: 200 - lag] / 200
        assert np.allclose(gamma[lag], direct)


def test_mode_autocovariance_is_the_inverse_transform_of_the_spectrum():
    spectrum = ModeSpectrum(
        np.array([0.9, 0.3]),
        np.array([[1.0, 0.2], [0.2, 0.8]]),
        np.array([[[0.3, 0.1], [0.1, 0.2]], [[-0.1, 0.0], [0.0, 0.05]]]),
        np.array([[0.05, 0.01], [0.01, -0.02]]),
    )
    omega = 2 * np.pi * np.arange(4096) / 4096
    density = spectrum.spectrum(omega)
    for lag in range(4):
        integral = np.mean(density * np.cos(omega * lag)[:, None, None], axis=0)
        assert np.allclose(integral, spectrum.autocovariance(np.array([lag]))[0], atol=1e-6)


def test_horizon_covariance_matches_the_brute_force_double_sum():
    rng = np.random.default_rng(3)
    spectrum = ModeSpectrum(
        np.array([0.95, 0.5]),
        np.array([[1.0, 0.3], [0.3, 1.0]]),
        np.array([[[0.2, 0.05], [0.05, 0.1]], [[0.1, 0.0], [0.0, -0.05]]]),
        np.array([[0.02, 0.0], [0.0, 0.01]]),
    )
    volatility = 0.01 * (1 + rng.random((12, 2)))
    blocks = path_covariance(spectrum, volatility)
    brute = blocks.sum(axis=(0, 1))
    assert np.allclose(horizon_covariance(spectrum, volatility, 12), brute)
    for k in range(12):
        for l in range(12):
            gamma = spectrum.autocovariance(np.array([k - l]))[0]
            assert np.allclose(blocks[k, l], np.diag(volatility[k]) @ gamma @ np.diag(volatility[l]))


def test_white_spectrum_horizon_covariance_is_h_times_the_covariance():
    values = np.random.default_rng(4).standard_normal((500, 3))
    spectrum = white_spectrum(values)
    covariance = np.cov(values, rowvar=False, ddof=0)
    assert np.allclose(horizon_covariance(spectrum, np.ones((21, 3)), 21), 21 * covariance)


def test_mode_fit_recovers_the_slow_component_and_keeps_the_spectrum_positive():
    values, truth = _simulate_modes(40_000, np.random.default_rng(5))
    fitted = fit_mode_spectrum(values, (1.0, 5.0, 21.0, 63.0, 252.0))
    assert np.allclose(fitted.autocovariance(np.array([0]))[0], np.cov(values, rowvar=False, ddof=0))
    ones = np.ones((252, 2))
    for h in (21, 63, 252):
        fit = horizon_covariance(fitted, ones, h)
        true = horizon_covariance(truth, ones, h)
        assert np.allclose(fit, true, rtol=0.25, atol=0.1 * h)
    dense = np.linspace(0, np.pi, 5001)
    assert np.linalg.eigvalsh(fitted.spectrum(dense)).min() > -1e-3


def test_mode_fit_of_white_noise_has_variance_ratios_near_one():
    values = np.random.default_rng(6).standard_normal((20_000, 3))
    fitted = fit_mode_spectrum(values)
    ratio = np.diag(horizon_covariance(fitted, np.ones((252, 3)), 252)) / (252 * values.var(axis=0))
    assert np.all(np.abs(ratio - 1) < 0.35)


def test_ridge_shrinks_the_fit_toward_white_noise():
    values, _ = _simulate_modes(5000, np.random.default_rng(7))
    free = fit_mode_spectrum(values)
    shrunk = fit_mode_spectrum(values, ridge=1e6)
    assert np.abs(shrunk.modes).max() < 0.05 * np.abs(free.modes).max()


def test_process_model_uses_the_volatility_state_in_the_horizon_forecast():
    rng = np.random.default_rng(8)
    returns = np.column_stack([_simulate_garch(0.1, 0.85, 4000, rng), _simulate_garch(0.05, 0.9, 4000, rng)])
    model = fit_process_model(returns, ProcessModelConfig(autocorrelation=False))
    calm = np.vstack([returns, np.zeros((50, 2))])
    stressed = np.vstack([returns, np.full((5, 2), 0.05)])
    assert np.all(np.diag(model.horizon_covariance(stressed, 5)) > np.diag(model.horizon_covariance(calm, 5)))
    # Mean reversion of the variance: the 252-day ratio of the stressed forecast is closer to the long run.
    long_run = 252 * model.garch.long_run_variance
    stressed_252 = np.diag(model.horizon_covariance(stressed, 252))
    assert np.all(stressed_252 / long_run < 252 * np.diag(model.horizon_covariance(stressed, 1)) / long_run)


def test_scores_of_a_calibrated_forecast():
    rng = np.random.default_rng(9)
    covariance = np.array([[2.0, 0.5], [0.5, 1.0]])
    realized = rng.multivariate_normal(np.zeros(2), covariance, 20_000)
    forecast = np.repeat(covariance[None], 20_000, axis=0)
    squared, _ = portfolio_scores(forecast, realized, np.array([[1.0, 0.0], [1.0, -1.0]]))
    assert np.allclose(squared.mean(axis=0), 1.0, atol=0.05)
    wrong = multivariate_score(2.0 * forecast, realized).mean()
    assert multivariate_score(forecast, realized).mean() < wrong


def test_newey_west_t_is_large_for_a_shifted_series():
    rng = np.random.default_rng(10)
    assert abs(newey_west_t(rng.standard_normal(2000), 3)) < 3
    assert newey_west_t(rng.standard_normal(2000) + 0.3, 3) > 5


def _toy_assets(length: int = 1400) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    values = 0.01 * rng.standard_normal((length, 3))
    return pd.DataFrame(values, index=pd.bdate_range("1990-01-01", periods=length), columns=["A", "B", "C"])


TOY_METHODS = {
    "i.i.d. sample": MethodSpec("sample"),
    "GARCH i.i.d.": MethodSpec("model", ProcessModelConfig(autocorrelation=False)),
    "Modes": MethodSpec("model", ProcessModelConfig(volatility=False, max_lag=60, half_lives=(5.0, 21.0))),
}


def test_forecast_test_uses_no_future_returns():
    assets = _toy_assets()
    kwargs = dict(horizons=(1, 21), window_length=500, forecast_every=50, refit_every=200)
    base = run_forecast_test(assets, TOY_METHODS, **kwargs)
    changed = assets.copy()
    changed.iloc[900:] *= 3.0
    moved = run_forecast_test(changed, TOY_METHODS, **kwargs)
    before = base.dates[21] <= assets.index[900]
    for name in TOY_METHODS:
        assert np.allclose(base.forecasts[name][21][before], moved.forecasts[name][21][before])
        assert not np.allclose(base.forecasts[name][21][~before], moved.forecasts[name][21][~before])
    first = base.dates[21][0]
    position = assets.index.get_loc(first)
    assert position == 500
    assert np.allclose(base.realized[21][0], assets.iloc[500:521].sum().to_numpy())


def test_evaluation_portfolios_have_the_expected_groups():
    groups = evaluation_portfolios(["A", "B", "C"], count=4)
    assert groups["Single assets"].shape == (3, 3)
    assert np.allclose(groups["Equal weight"].sum(), 1.0)
    assert groups["Random long-short"].shape == (4, 3)
    assert np.allclose(groups["Random long-only"].sum(axis=1), 1.0)
