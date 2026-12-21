import numpy as np
import pytest

from multihorizon_control.generating_process import GarchParameters
from multihorizon_control.mode_filter import ModeFilter, joint_moments, mode_state_space
from multihorizon_control.mode_model import ModeDecomposition, ModeFactorModel, ModeSpec
from multihorizon_control.spectral_controller import ControllerConfig, model_forecast

SPECS = (
    ModeSpec("white", lead_lag=True),
    ModeSpec("persistent", 1.0, lead_lag=True),
    ModeSpec("persistent", 10.0),
    ModeSpec("transient", 5.0),
    ModeSpec("transient", 8.0, lead_lag=True),
)


def _random_decomposition(size: int = 2, seed: int = 0) -> ModeDecomposition:
    rng = np.random.default_rng(seed)
    moments, lags, joints = [], [], []
    for spec in SPECS:
        root = rng.standard_normal((2 * size, 2 * size)) * 0.3
        joint = root @ root.T
        if not spec.lead_lag:
            joint[size:, :] = 0.0
            joint[:, size:] = 0.0
        moments.append(joint[:size, :size] + joint[size:, size:])
        lags.append(joint[:size, size:])
        joints.append(joint)
    return ModeDecomposition(SPECS, np.array(moments), np.array(lags), (), np.array(joints))


def _simulate(space, days: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    root = np.linalg.cholesky(space.noise + 1e-12 * np.eye(space.dimension))
    state = np.linalg.cholesky(space.stationary_covariance() + 1e-12 * np.eye(space.dimension)) @ rng.standard_normal(space.dimension)
    values = []
    for _ in range(days):
        state = space.transition @ state + root @ rng.standard_normal(space.dimension)
        values.append(space.observation @ state)
    return np.array(values)


def test_state_space_reproduces_the_mode_autocovariance():
    decomposition = _random_decomposition()
    space = mode_state_space(decomposition)
    lags = np.arange(0, 30)
    assert np.allclose(space.autocovariance(lags), decomposition.autocovariance(lags), atol=1e-10)


def test_joint_moments_fallback_and_error():
    decomposition = _random_decomposition()
    bare = ModeDecomposition(decomposition.specs, decomposition.moments, decomposition.lag_moments)
    with pytest.raises(ValueError):
        joint_moments(bare)
    no_lag = ModeDecomposition(decomposition.specs, decomposition.moments, np.zeros_like(decomposition.lag_moments))
    assert joint_moments(no_lag).shape == (len(SPECS), 4, 4)


def test_fully_observed_ar1_forecast_is_phi_power_times_the_last_value():
    spec = ModeSpec("persistent", 5.0)
    decomposition = ModeDecomposition((ModeSpec("white"), spec), np.array([[[1e-8]], [[1.0]]]), np.zeros((2, 1, 1)))
    mode_filter = ModeFilter.from_decomposition(decomposition, observation_noise=1e-8)
    values = _simulate(mode_filter.space, 200, seed=1)
    state = mode_filter.states(values)
    forecast = mode_filter.loadings(5) @ state
    assert np.allclose(forecast[:, 0], spec.coefficient ** np.arange(1, 6) * values[-1, 0], rtol=1e-3, atol=1e-4)


def test_conditional_forecast_is_unbiased_and_has_the_predicted_variance():
    decomposition = _random_decomposition(seed=2)
    mode_filter = ModeFilter.from_decomposition(decomposition)
    values = _simulate(mode_filter.space, 30000, seed=3)
    horizon = 10
    loadings = mode_filter.loadings(horizon)
    summed = loadings.sum(axis=0)
    gamma = decomposition.autocovariance(np.arange(-(horizon - 1), horizon))
    unconditional = sum((horizon - abs(lag)) * gamma[lag + horizon - 1] for lag in range(-(horizon - 1), horizon))
    explained = summed @ mode_filter.explained_root
    conditional = unconditional - explained @ explained.T
    state = np.zeros(mode_filter.space.dimension)
    predicted, realized = [], []
    for day, row in enumerate(values[:-horizon]):
        state = mode_filter.update @ state + mode_filter.gain @ row
        if day > 500 and day % 5 == 0:
            predicted.append(summed @ state)
            realized.append(values[day + 1 : day + 1 + horizon].sum(axis=0))
    predicted, realized = np.array(predicted), np.array(realized)
    for asset in range(2):
        slope = np.polyfit(predicted[:, asset], realized[:, asset], 1)[0]
        assert slope == pytest.approx(1.0, abs=0.2)
        ratio = np.var(realized[:, asset] - predicted[:, asset]) / conditional[asset, asset]
        assert ratio == pytest.approx(1.0, abs=0.15)
    assert np.all(np.diag(conditional) < np.diag(unconditional))


def test_filtered_forecast_lowers_the_covariance_and_adds_a_mean():
    decomposition = _random_decomposition(seed=4)
    garch = GarchParameters(np.full(2, 0.05), np.full(2, 0.9), np.full(2, 1e-4))
    model = ModeFactorModel(garch, decomposition)
    history = 0.01 * _simulate(mode_state_space(decomposition), 600, seed=5)
    config = ControllerConfig({1: 0.1}, blocks=4, block_length=5)
    plain = model_forecast(model, history, config)
    filtered = model_forecast(model, history, config, mode_filter=ModeFilter.from_decomposition(decomposition))
    stacked = lambda block: block.transpose(0, 2, 1, 3).reshape(8, 8)
    difference = stacked(plain.block_covariance) - stacked(filtered.block_covariance)
    assert np.linalg.eigvalsh(difference).min() > -1e-12
    assert np.linalg.eigvalsh(stacked(filtered.block_covariance)).min() > -1e-12
    assert filtered.block_means.shape == (4, 2)
    assert not np.allclose(filtered.block_means, plain.means_by_block(4, 5))


def test_filter_parts_switch_the_mean_and_the_risk_separately():
    decomposition = _random_decomposition(seed=6)
    garch = GarchParameters(np.full(2, 0.05), np.full(2, 0.9), np.full(2, 1e-4))
    model = ModeFactorModel(garch, decomposition)
    history = 0.01 * _simulate(mode_state_space(decomposition), 600, seed=7)
    config = ControllerConfig({1: 0.1}, blocks=4, block_length=5)
    mode_filter = ModeFilter.from_decomposition(decomposition)
    plain = model_forecast(model, history, config)
    both = model_forecast(model, history, config, mode_filter=mode_filter)
    mean = model_forecast(model, history, config, mode_filter=mode_filter, conditional_risk=False)
    risk = model_forecast(model, history, config, mode_filter=mode_filter, conditional_mean=False)
    assert np.allclose(mean.block_covariance, plain.block_covariance)
    assert np.allclose(mean.block_means, both.block_means)
    assert risk.block_means is None
    assert np.allclose(risk.block_covariance, both.block_covariance)
