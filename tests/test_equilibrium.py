"""Check the horizon utility, reference update and benchmark accounting."""

import numpy as np
import pandas as pd
import pytest

from main.controller import StochasticMPCConfig
from main.equilibrium import EquilibriumConfig
from main.experiment import FACTORS
from main.var_experiment import run_var_mpc


def test_rf_covariance_and_horizon_scaling():
    policy = EquilibriumConfig(((2, 1), (4, 2)), anchor=1)
    daily = np.array([[1, 0.1], [0.1, 1]])
    optimum = policy.target([0.5], {2: 2*daily, 4: 4*daily}, [0.6], 1)
    assert optimum[0] == pytest.approx(0.2)


def test_metric_projection_and_motion_cap():
    policy = EquilibriumConfig(((1, 1),), anchor=1, smoothing=0.5, max_motion=0.03)
    target = policy.target([1, 2], {1: np.diag([0, 0, 1])}, [0, 0], 1)
    np.testing.assert_allclose(target, [1/3, 2/3], atol=1e-6)
    start = np.array([0.6, 0.4])
    assert np.linalg.norm(policy.advance(start, target) - start) == pytest.approx(0.03)


def test_rf_reference_is_causal_and_distinct_from_performance_benchmark():
    rng = np.random.default_rng(111)
    data = pd.DataFrame(rng.normal(0, 0.003, (242, 7)), columns=[*FACTORS, "RF"])
    cfg = StochasticMPCConfig(prediction_blocks=1,
                              horizon_risk_budget_ratios=((21, 1.3),))
    kwargs = dict(config=cfg, equilibrium=EquilibriumConfig(((21, 2),)), window_length=200,
                  scenario_count=4, moment_scenarios=8, bands={"all": (2, np.inf)})
    result = run_var_mpc(data, **kwargs)
    expected = data.RF + 0.6 * data["Mkt-RF"]
    np.testing.assert_allclose(result.daily.benchmark_return, expected.iloc[200:])
    d = result.decisions
    np.testing.assert_allclose(d.filter(like="reference_after_").iloc[0],
                               d.filter(like="reference_before_").iloc[1])
    assert (d.stability_reference_distance_after <=
            0.95*d.stability_reference_distance_before + d.reference_motion + 1e-10).all()
    data.loc[200:, "RF"] += 0.01
    other = run_var_mpc(data.iloc[:221], **kwargs)
    np.testing.assert_allclose(other.decisions.filter(like="equilibrium_").iloc[0],
                               d.filter(like="equilibrium_").iloc[0])
