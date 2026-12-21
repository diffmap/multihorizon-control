"""Check the uncertainty envelope and certificate rejection paths."""

import numpy as np
import pytest

from multihorizon_control.stability_certificate import build_certificate
from multihorizon_control.var_process import VARProcess
from main.controller import StochasticMPCConfig, invariant_benchmark_action


def model(transition=0.2):
    return VARProcess(
        names=("RF", "market"), intercept=np.zeros(2),
        coefficients=np.eye(2)[None] * transition, residuals=np.zeros((20, 2)),
        innovation_covariance=np.eye(2) * 1e-8,
        companion_matrix=np.eye(2) * transition, observation_count=20,
    )


def test_certificate_bounds_and_rejects_innovations():
    vertex = model()
    certificate = build_certificate(
        [vertex, model(0.3)], innovation_radius=0.001,
        initial_companion_state=np.zeros(2), daily_contraction=0.5,
    )
    certificate.check_model(model(0.25))
    certificate.check_observations(vertex, np.zeros((1, 2)), np.array([[0.0005, 0.0]]))
    with pytest.raises(ValueError, match="innovation"):
        certificate.check_observations(vertex, np.zeros((1, 2)), np.array([[0.01, 0.0]]))
    with pytest.raises(ValueError, match="contraction"):
        certificate.check_model(model(0.9))
    assert certificate.block_return_deviation_bound > 0.0


def test_rejects_envelope_without_log_return_domain():
    with pytest.raises(ValueError, match="nonpositive gross returns"):
        build_certificate([model()], innovation_radius=1.0,
                          initial_companion_state=np.zeros(2), daily_contraction=0.5)


def test_invariant_action_and_conflicting_limits():
    config = StochasticMPCConfig(horizon_risk_budget_ratios=((63, 1.1), (252, 1.0)))
    action = invariant_benchmark_action(config, 6)
    np.testing.assert_array_equal(action, [0.6, 0, 0, 0, 0, 0])
    for incompatible in (
        StochasticMPCConfig(horizon_risk_budget_ratios=((252, 0.9),)),
        StochasticMPCConfig(maximum_one_way_turnover=0.1),
        StochasticMPCConfig(minimum_expected_first_block_relative_log_growth=0.0),
    ):
        with pytest.raises(ValueError):
            invariant_benchmark_action(incompatible, 6)


def test_block_moment_includes_every_daily_shock_and_affine_drift():
    from dataclasses import replace
    from multihorizon_control.mean_square import var_moments
    from multihorizon_control.var_process import VARMarkovState

    fit = replace(model(0.5), intercept=np.array([0.1, 0.0]))
    state = VARMarkovState(np.array([[0.2, 0.0]]))
    result = var_moments(fit, state, 2, np.eye(2))
    assert result["var_expected_next_energy"] == pytest.approx(0.04 + 2.5e-8, abs=1e-12)
    centered = var_moments(fit, state, 2)
    assert centered["var_energy"] == pytest.approx(0)
    assert centered["frozen_var_stationary_energy"] == pytest.approx(2e-8 / 0.75 / 0.9375)


def test_rolling_limit_handles_persistent_intercepts_and_noise():
    from multihorizon_control.mean_square import rolling_energy_limit

    assert rolling_energy_limit(0.25, 1, 0) == pytest.approx(4)
    assert rolling_energy_limit(0.25, 0, 3) == pytest.approx(4)
    with pytest.raises(ValueError):
        rolling_energy_limit(1, 0, 1)


def test_tracking_bias_survives_smoothing_and_cost_changes_the_mean():
    from multihorizon_control.mean_square import TrackingLimits, tracking_moments

    limits = TrackingLimits(0.01, 0.03)
    assert limits.rms(0.2, 0.8, 0) == 0.2
    assert limits.rms(0.2, 0.8) == pytest.approx(0.02)
    paths = np.zeros((2, 1, 2))
    paths[:, 0, 1] = [-0.1, 0.1]
    result = tracking_moments(paths, np.array([0.6]), 0.6, 0.001, 0, 0, 0.8)
    assert result["forecast_ewma_mse"] == pytest.approx((0.2 * np.log1p(-0.001))**2)


def test_analytical_mix_respects_binding_variance_and_contraction():
    from main.controller import PortfolioControlState, analytical_target

    state = PortfolioControlState(0, 0, np.zeros(1))
    paths = np.array([[[0, 0.2]], [[0, 0.1]]])
    cfg = StochasticMPCConfig(block_length=1, horizon_risk_budget_ratios=((1, 1.44),))
    cov = {1: np.diag([0.0, 1.0])}
    target = analytical_target(paths, state, [1], cov, effort=0.01, config=cfg)
    np.testing.assert_allclose(target, [0.72])
    near = PortfolioControlState(0, 0, np.array([0.59]))
    target = analytical_target(paths, near, [1], cov, effort=0.01, config=cfg)
    np.testing.assert_allclose(target, [0.6095])


def test_analytical_mix_matches_direct_quadratic_minimum():
    from main.controller import PortfolioControlState, analytical_target

    cfg = StochasticMPCConfig(block_length=1, ewma_half_life_days=1, shortfall_penalty=5)
    state = PortfolioControlState(0, -0.02, np.array([0.4]))
    paths = np.array([[[0, 0.08]], [[0, -0.02]]])
    target = analytical_target(paths, state, [1], {}, effort=0.1, config=cfg)
    grid = np.linspace(0.6, 0.79, 10001)
    returns = (grid[:, None] - 0.6) * paths[:, 0, 1]
    loss = (0.05 * (grid - 0.4)**2 - returns.mean(axis=1)
            + 2.5 * np.mean((-0.01 + 0.5 * returns)**2, axis=1))
    assert target[0] == pytest.approx(grid[loss.argmin()], abs=1e-5)
