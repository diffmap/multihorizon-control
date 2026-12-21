import numpy as np
import pytest

from multihorizon_control.mode_model import (
    DEFAULT_MODES,
    ModeDecomposition,
    ModeModelConfig,
    ModeSpec,
    fit_mode_decomposition,
    fit_mode_factor_model,
    horizon_covariance,
    path_covariance,
)

OMEGA = 2 * np.pi * np.arange(8192) / 8192


def _random_decomposition(rng: np.random.Generator, size: int = 3) -> ModeDecomposition:
    specs = (
        ModeSpec("white", lead_lag=True),
        ModeSpec("persistent", 1.0, lead_lag=True),
        ModeSpec("persistent", 21.0),
        ModeSpec("transient", 21.0),
    )
    moments, lags = [], []
    for spec in specs:
        if spec.lead_lag:
            root = rng.standard_normal((2 * size, 2 * size))
            joint = root @ root.T / (2 * size)
            moments.append(joint[:size, :size] + joint[size:, size:])
            lags.append(joint[:size, size:])
        else:
            root = rng.standard_normal((size, size))
            moments.append(root @ root.T / size)
            lags.append(np.zeros((size, size)))
    return ModeDecomposition(specs, np.array(moments), np.array(lags))


@pytest.mark.parametrize(
    "spec", [ModeSpec("white"), ModeSpec("persistent", 5.0), ModeSpec("transient", 3.0), ModeSpec("transient", 63.0)]
)
def test_mode_shape_is_the_transform_of_the_scalar_autocovariance(spec):
    shape = spec.shape(OMEGA)
    assert shape.min() >= 0.0
    for lag in range(5):
        assert np.mean(shape * np.cos(OMEGA * lag)) == pytest.approx(spec.scalar_autocovariance(np.array([lag]))[0], abs=1e-6)


def test_transient_mode_has_no_power_at_frequency_zero():
    spec = ModeSpec("transient", 21.0)
    assert spec.shape(np.array([0.0]))[0] == pytest.approx(0.0)
    lags = np.arange(-5000, 5001)
    assert spec.scalar_autocovariance(lags).sum() == pytest.approx(0.0, abs=1e-9)


def test_invalid_mode_specs_raise():
    for kind, half_life in (("white", 5.0), ("persistent", None), ("transient", -1.0), ("other", 1.0)):
        with pytest.raises(ValueError):
            ModeSpec(kind, half_life)


def test_decomposition_autocovariance_is_the_inverse_transform_and_has_lead_lag_symmetry():
    decomposition = _random_decomposition(np.random.default_rng(0))
    density = decomposition.spectrum(OMEGA)
    for lag in (-2, -1, 0, 1, 3):
        integral = np.mean(density * np.exp(1j * OMEGA * lag)[:, None, None], axis=0)
        assert np.allclose(integral.real, decomposition.autocovariance(np.array([lag]))[0], atol=1e-6)
    gamma = decomposition.autocovariance(np.array([2, -2]))
    assert np.allclose(gamma[1], gamma[0].T)
    assert not np.allclose(decomposition.autocovariance(np.array([1]))[0], decomposition.autocovariance(np.array([1]))[0].T)


def test_every_mode_spectrum_is_positive_semidefinite():
    decomposition = _random_decomposition(np.random.default_rng(1))
    eigenvalues = np.linalg.eigvalsh(decomposition.mode_spectrum(np.linspace(0, np.pi, 2001)))
    assert eigenvalues.min() > -1e-10
    assert np.linalg.eigvalsh(decomposition.mode_covariances()).min() > -1e-10


def test_bands_sum_to_the_lag_zero_covariance_and_energies_sum_to_the_variance():
    decomposition = _random_decomposition(np.random.default_rng(2))
    total = sum(decomposition.band_matrix(*band) for band in ((64.0, np.inf), (16.0, 64.0), (2.0, 16.0)))
    covariance = decomposition.autocovariance(np.array([0]))[0]
    assert np.allclose(total, covariance, atol=1e-5)
    weights = np.array([0.5, -1.0, 2.0])
    energies = decomposition.mode_energies(weights)
    assert energies.min() >= -1e-12
    assert energies.sum() == pytest.approx(weights @ covariance @ weights)


def test_persistent_band_share_matches_the_closed_form():
    phi = 0.5 ** (1 / 21)
    decomposition = ModeDecomposition((ModeSpec("persistent", 21.0),), np.eye(1)[None], np.zeros((1, 1, 1)))
    share = decomposition.band_matrix(64.0, np.inf)[0, 0]
    # (1/pi) int_0^a (1 - phi^2) / (1 - 2 phi cos w + phi^2) dw = (2/pi) arctan((1 + phi) / (1 - phi) tan(a / 2)).
    closed = 2 / np.pi * np.arctan((1 + phi) / (1 - phi) * np.tan(np.pi / 64))
    assert share == pytest.approx(closed, rel=1e-6)


def test_horizon_covariance_matches_the_brute_force_double_sum_with_lead_lag():
    rng = np.random.default_rng(3)
    decomposition = _random_decomposition(rng)
    volatility = 0.01 * (1 + rng.random((10, 3)))
    blocks = path_covariance(decomposition, volatility)
    assert np.allclose(horizon_covariance(decomposition, volatility, 10), blocks.sum(axis=(0, 1)))
    gamma = decomposition.autocovariance(np.array([2]))[0]
    assert np.allclose(blocks[3, 1], np.diag(volatility[3]) @ gamma @ np.diag(volatility[1]))
    assert np.allclose(blocks[1, 3], blocks[3, 1].T)


def _simulate(length: int, rng: np.random.Generator) -> np.ndarray:
    """White noise, a lead-lag MA(1) term, a slow persistent mode, and a transient price component."""

    phi_slow, phi_price = 0.5 ** (1 / 63), 0.5 ** (1 / 21)
    shocks = rng.standard_normal((length + 1, 2))
    lead = shocks[1:] + shocks[:-1] @ np.array([[0.0, 0.5], [0.0, 0.0]])
    slow = np.zeros(length)
    price = np.zeros(length + 1)
    slow_noise = rng.standard_normal(length) * np.sqrt(1 - phi_slow**2)
    price_noise = rng.standard_normal(length + 1) * np.sqrt(1 - phi_price**2)
    for t in range(1, length):
        slow[t] = phi_slow * slow[t - 1] + slow_noise[t]
    for t in range(1, length + 1):
        price[t] = phi_price * price[t - 1] + price_noise[t]
    # Asset 1 has slow persistent risk. Asset 2 has a transient price component, which is mean reversion.
    return lead + np.outer(slow, [0.3, 0.0]) + np.outer(np.diff(price), [0.0, 3.0])


def test_fit_recovers_lead_lag_slow_risk_and_mean_reversion():
    values = _simulate(60_000, np.random.default_rng(4))
    fitted = fit_mode_decomposition(values)
    assert np.allclose(fitted.autocovariance(np.array([0]))[0], np.cov(values, rowvar=False, ddof=0))
    # The second asset at t+1 loads 0.5 on the shock of the first asset at t, and not the reverse.
    lag_one = fitted.autocovariance(np.array([1]))[0]
    assert lag_one[1, 0] == pytest.approx(0.5, abs=0.03)
    assert lag_one[0, 1] == pytest.approx(0.0, abs=0.03)
    ratio = np.diag(fitted.horizon_matrix(252)) / (252 * values.var(axis=0))
    centered = values - values.mean(axis=0)
    sums = np.add.reduceat(centered, np.arange(0, len(values) - 251, 252))[:-1]
    sample_ratio = sums.var(axis=0) / (252 * values.var(axis=0))
    assert ratio[0] > 1.5
    assert ratio[1] < 1.0
    assert np.allclose(ratio, sample_ratio, rtol=0.3)
    assert np.linalg.eigvalsh(fitted.mode_covariances()).min() > -1e-7


def test_fit_of_white_noise_is_close_to_white():
    values = np.random.default_rng(5).standard_normal((20_000, 3))
    fitted = fit_mode_decomposition(values)
    ratio = np.diag(fitted.horizon_matrix(252)) / (252 * values.var(axis=0))
    assert np.all(np.abs(ratio - 1) < 0.35)


def test_ridge_moves_the_fit_toward_white_noise():
    values = _simulate(5000, np.random.default_rng(6))
    free = fit_mode_decomposition(values)
    shrunk = fit_mode_decomposition(values, ridge=1e7)
    white = [i for i, spec in enumerate(DEFAULT_MODES) if spec.kind == "white"][0]
    others = np.delete(np.arange(len(DEFAULT_MODES)), white)
    assert np.abs(shrunk.moments[others]).max() < 0.05 * np.abs(free.moments[others]).max()


def test_factor_model_scales_the_standardized_band_matrix_by_the_volatility_gain():
    rng = np.random.default_rng(7)
    returns = 0.01 * _simulate(3000, rng)
    model = fit_mode_factor_model(returns, ModeModelConfig(max_lag=100))
    gain = np.sqrt(model.next_variance(returns))
    band = model.band_matrix(returns, 16.0, 64.0)
    assert np.allclose(band, np.outer(gain, gain) * model.decomposition.band_matrix(16.0, 64.0))
    assert np.allclose(model.horizon_covariance(returns, 5), model.path_covariance(returns, 5).sum(axis=(0, 1)))


def test_forecast_test_with_the_mode_model_uses_no_future_returns():
    import pandas as pd

    from multihorizon_control.process_experiment import MethodSpec, run_forecast_test

    rng = np.random.default_rng(8)
    values = 0.01 * rng.standard_normal((1400, 2))
    assets = pd.DataFrame(values, index=pd.bdate_range("1990-01-01", periods=1400), columns=["A", "B"])
    methods = {"Mode model": MethodSpec("model", fitter=lambda window: fit_mode_factor_model(window, ModeModelConfig(max_lag=60)))}
    kwargs = dict(horizons=(1, 21), window_length=500, forecast_every=50, refit_every=200)
    base = run_forecast_test(assets, methods, **kwargs)
    changed = assets.copy()
    changed.iloc[900:] *= 3.0
    moved = run_forecast_test(changed, methods, **kwargs)
    before = base.dates[21] <= assets.index[900]
    assert np.allclose(base.forecasts["Mode model"][21][before], moved.forecasts["Mode model"][21][before])
    assert not np.allclose(base.forecasts["Mode model"][21][~before], moved.forecasts["Mode model"][21][~before])
