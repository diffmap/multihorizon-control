"""Choose nonnegative weights on factor return proxies from return and risk."""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from main.model import SpectralRiskProfile
from multihorizon_control.var_process import VARMarkovState, VARProcess


@dataclass(frozen=True)
class ControllerConfig:
    """Settings for one causal factor-weight decision."""

    benchmark_market_weight: float = 0.60
    risk_aversion: float = 4.0
    turnover_penalty: float = 0.001
    max_weight: float = 1.0
    max_total_weight: float = 1.0

    def __post_init__(self) -> None:
        """Reject settings that violate the unit-simplex exposure convention."""

        if not 0.0 <= self.benchmark_market_weight <= 1.0:
            raise ValueError("benchmark_market_weight must be in [0, 1]")
        scalars = (
            self.benchmark_market_weight,
            self.risk_aversion,
            self.turnover_penalty,
            self.max_weight,
            self.max_total_weight,
        )
        if not np.isfinite(scalars).all():
            raise ValueError("controller settings must be finite")
        if self.risk_aversion < 0.0 or self.turnover_penalty < 0.0:
            raise ValueError("risk_aversion and turnover_penalty must be nonnegative")
        if self.max_weight < 0.0 or not 0.0 <= self.max_total_weight <= 1.0:
            raise ValueError("weight limits must preserve the unit-simplex exposure constraints")


def choose_weights(
    profile: SpectralRiskProfile,
    current: np.ndarray | None = None,
    config: ControllerConfig = ControllerConfig(),
    *,
    holding_period: int = 21,
) -> np.ndarray:
    """Maximize holding-block return and risk utility after one turnover cost."""

    if holding_period < 1:
        raise ValueError("holding_period must be a positive number of days")
    count = len(profile.factors)
    previous = np.zeros(count) if current is None else np.asarray(current, dtype=float)
    if previous.shape != (count,):
        raise ValueError("current weights must match the factor count")
    weights = cp.Variable(count)
    augmented = cp.hstack([1.0, weights])
    average_risk = sum(
        cp.quad_form(augmented, cp.psd_wrap(profile.horizon_covariances[horizon] / horizon))
        for horizon in profile.horizons
    ) / len(profile.horizons)
    expected_active = profile.factor_mean @ weights
    # The benchmark mean is constant in x, so it does not change the optimum.
    block_return = holding_period * expected_active
    block_risk = holding_period * config.risk_aversion * average_risk
    weight_change = weights - previous
    one_way_turnover = 0.5 * (
        cp.norm1(weight_change) + cp.abs(cp.sum(weight_change))
    )
    objective = cp.Maximize(
        block_return - block_risk - config.turnover_penalty * one_way_turnover
    )
    constraints = [
        weights >= 0.0,
        weights <= config.max_weight,
        cp.sum(weights) <= config.max_total_weight,
    ]
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or weights.value is None:
        raise RuntimeError(f"controller solve failed with status {problem.status}")
    return np.asarray(weights.value, dtype=float)


@dataclass(frozen=True)
class StochasticMPCConfig:
    """Settings for the three-block stochastic factor controller."""

    benchmark_market_weight: float = 0.60
    block_length: int = 21
    prediction_blocks: int = 3
    ewma_half_life_days: float = 63.0
    risk_penalty: float = 1.0
    shortfall_penalty: float = 1.0
    ewma_target: float = 0.0
    transaction_cost_bps: float = 10.0
    maximum_total_factor_weight: float = 1.0
    stability_reference_weights: tuple[float, ...] | None = None
    next_stability_reference_weights: tuple[float, ...] | None = None
    stability_contraction: float = 0.95
    stability_reference_motion_bound: float = 0.0
    ewma_input_bound: float | None = None
    horizon_risk_budget_ratios: tuple[tuple[int, float], ...] = ()
    enforce_common_var_lyapunov: bool = False
    maximum_one_way_turnover: float | None = None
    minimum_expected_first_block_relative_log_growth: float | None = None

    def benchmark(self, count: int) -> np.ndarray:
        """Allocate the residual weight to RF."""
        weights = np.zeros(count)
        weights[0] = self.benchmark_market_weight
        return weights

    def __post_init__(self) -> None:
        """Reject invalid horizons, targets, and penalty weights."""

        if not 0.0 <= self.benchmark_market_weight <= 1.0:
            raise ValueError("benchmark_market_weight must be in [0, 1]")
        if self.block_length < 1 or self.prediction_blocks < 1:
            raise ValueError("block_length and prediction_blocks must be positive")
        if self.ewma_half_life_days <= 0.0:
            raise ValueError("ewma_half_life_days must be positive")
        if self.risk_penalty < 0.0 or self.shortfall_penalty < 0.0:
            raise ValueError("penalties must be nonnegative")
        if not 0.0 <= self.transaction_cost_bps < 10_000.0:
            raise ValueError("transaction_cost_bps must be in [0, 10000)")
        if not 0.0 <= self.maximum_total_factor_weight <= 1.0:
            raise ValueError("maximum_total_factor_weight must be in [0, 1]")
        if (
            self.stability_reference_weights is None
            and self.benchmark_market_weight > self.maximum_total_factor_weight
        ):
            raise ValueError("the default stability reference must satisfy the exposure budget")
        if not 0.0 <= self.stability_contraction < 1.0:
            raise ValueError("stability_contraction must be in [0, 1)")
        if self.stability_reference_motion_bound < 0.0 or not np.isfinite(
            self.stability_reference_motion_bound
        ):
            raise ValueError("stability_reference_motion_bound must be finite and nonnegative")
        if self.ewma_input_bound is not None and (
            self.ewma_input_bound < 0.0 or not np.isfinite(self.ewma_input_bound)
        ):
            raise ValueError("ewma_input_bound must be finite and nonnegative")
        if self.maximum_one_way_turnover is not None and (
            self.maximum_one_way_turnover < 0.0
            or not np.isfinite(self.maximum_one_way_turnover)
        ):
            raise ValueError("maximum_one_way_turnover must be finite and nonnegative")
        if self.minimum_expected_first_block_relative_log_growth is not None and not np.isfinite(
            self.minimum_expected_first_block_relative_log_growth
        ):
            raise ValueError("minimum expected relative growth must be finite")
        for reference_values in (
            self.stability_reference_weights,
            self.next_stability_reference_weights,
        ):
            if reference_values is None:
                continue
            reference = np.asarray(reference_values, dtype=float)
            if reference.ndim != 1 or not np.all(np.isfinite(reference)):
                raise ValueError("stability references must be finite vectors")
            if np.any(reference < 0.0) or reference.sum() > self.maximum_total_factor_weight + 1e-12:
                raise ValueError("stability references must satisfy the exposure limits")
        horizons = [horizon for horizon, _ in self.horizon_risk_budget_ratios]
        ratios = [ratio for _, ratio in self.horizon_risk_budget_ratios]
        if any(horizon < 1 for horizon in horizons) or len(set(horizons)) != len(horizons):
            raise ValueError("horizon risk budgets need unique positive horizons")
        if any(ratio < 0.0 or not np.isfinite(ratio) for ratio in ratios):
            raise ValueError("horizon risk budget ratios must be finite and nonnegative")
        scalars = (
            self.benchmark_market_weight,
            self.ewma_half_life_days,
            self.risk_penalty,
            self.shortfall_penalty,
            self.ewma_target,
            self.transaction_cost_bps,
            self.maximum_total_factor_weight,
            self.stability_contraction,
            self.stability_reference_motion_bound,
        )
        if not np.isfinite(scalars).all():
            raise ValueError("controller settings must be finite")


@dataclass(frozen=True)
class PortfolioControlState:
    """Portfolio state and optional joint-return VAR lag state."""

    relative_log_wealth: float
    ewma_relative_log_return: float
    factor_weights: np.ndarray
    var_markov_state: VARMarkovState | None = None
    var_estimation_window: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate the scalar states and the current factor proxy weights."""

        weights = np.asarray(self.factor_weights, dtype=float)
        if weights.ndim != 1 or not np.all(np.isfinite(weights)):
            raise ValueError("factor_weights must be a finite vector")
        if np.any(weights < -1e-10) or weights.sum() > 1.0 + 1e-10:
            raise ValueError("factor_weights must be nonnegative and sum to at most one")
        if self.var_markov_state is not None and (
            self.var_markov_state.lagged_returns.shape[1] != weights.size + 1
        ):
            raise ValueError("VARMarkovState must include RF and every factor return")
        if self.var_estimation_window is not None:
            history = np.asarray(self.var_estimation_window, dtype=float)
            if (
                history.ndim != 2
                or history.shape[0] < 1
                or history.shape[1] != weights.size + 1
            ):
                raise ValueError("var_estimation_window must include RF and every factor return")
            if not np.all(np.isfinite(history)):
                raise ValueError("var_estimation_window must contain only finite values")
            if self.var_markov_state is not None:
                lag_order = self.var_markov_state.lagged_returns.shape[0]
                if history.shape[0] < lag_order or not np.allclose(
                    history[-lag_order:][::-1],
                    self.var_markov_state.lagged_returns,
                    rtol=0.0,
                    atol=1e-12,
                ):
                    raise ValueError("VARMarkovState must match the tail of its estimation window")
            object.__setattr__(self, "var_estimation_window", history.copy())
        if not np.isfinite([self.relative_log_wealth, self.ewma_relative_log_return]).all():
            raise ValueError("portfolio state values must be finite")


def advance_portfolio_state(
    state: PortfolioControlState,
    control_input: np.ndarray,
    joint_returns: np.ndarray,
    *,
    benchmark_market_weight: float,
    ewma_decay: float,
    transaction_cost_bps: float = 0.0,
) -> tuple[PortfolioControlState, np.ndarray, np.ndarray, np.ndarray, float]:
    """Apply one target-weight input and advance block wealth states.

    ``joint_returns`` has RF in column zero, followed by factor excess returns.
    The input is the change in factor weights. The new target applies to every
    row in the block. The function charges one-way turnover at block start.
    It returns the next state, realized returns, and transaction cost fraction.
    """

    returns = np.asarray(joint_returns, dtype=float)
    change = np.asarray(control_input, dtype=float)
    current = np.asarray(state.factor_weights, dtype=float)
    if returns.ndim != 2 or returns.shape[1] != current.size + 1 or returns.shape[0] < 1:
        raise ValueError("joint_returns must contain RF and all factors for at least one day")
    if change.shape != current.shape or not np.all(np.isfinite(change)):
        raise ValueError("control_input must be a finite vector matching factor_weights")
    if not np.all(np.isfinite(returns)):
        raise ValueError("joint_returns must contain only finite values")
    if not 0.0 <= benchmark_market_weight <= 1.0:
        raise ValueError("benchmark_market_weight must be in [0, 1]")
    if not 0.0 <= ewma_decay < 1.0:
        raise ValueError("ewma_decay must be in [0, 1)")
    if not 0.0 <= transaction_cost_bps < 10_000.0:
        raise ValueError("transaction_cost_bps must be in [0, 10000)")

    target = current + change
    if np.any(target < -1e-10) or target.sum() > 1.0 + 1e-10:
        raise ValueError("control_input must produce feasible nonnegative factor proxy weights")
    target = np.maximum(target, 0.0)
    one_way_turnover = 0.5 * (
        np.abs(change).sum() + abs(float(change.sum()))
    )
    transaction_cost_fraction = transaction_cost_bps / 10_000.0 * float(one_way_turnover)
    risk_free = returns[:, 0]
    factors = returns[:, 1:]
    portfolio_returns = risk_free + factors @ target
    benchmark_returns = risk_free + benchmark_market_weight * factors[:, 0]
    portfolio_returns[0] = (
        (1.0 - transaction_cost_fraction) * (1.0 + portfolio_returns[0]) - 1.0
    )
    if np.any(portfolio_returns <= -1.0) or np.any(benchmark_returns <= -1.0):
        raise ValueError("portfolio and benchmark returns must exceed -100 percent")

    relative_log_returns = np.log1p(portfolio_returns) - np.log1p(benchmark_returns)
    block_relative_log_return = float(relative_log_returns.sum())
    next_state = PortfolioControlState(
        relative_log_wealth=state.relative_log_wealth + block_relative_log_return,
        ewma_relative_log_return=(
            ewma_decay * state.ewma_relative_log_return
            + (1.0 - ewma_decay) * block_relative_log_return
        ),
        factor_weights=target,
        var_markov_state=(
            None
            if state.var_markov_state is None
            else state.var_markov_state.advance(returns)
        ),
        var_estimation_window=(
            None
            if state.var_estimation_window is None
            else np.vstack([state.var_estimation_window, returns])[-len(state.var_estimation_window) :]
        ),
    )
    return (
        next_state,
        portfolio_returns,
        benchmark_returns,
        relative_log_returns,
        transaction_cost_fraction,
    )


@dataclass(frozen=True)
class StochasticMPCSolution:
    """The planned weights, objective value, and constraint multipliers."""

    planned_weights: np.ndarray
    nonnegative_weight_duals: np.ndarray
    exposure_budget_duals: np.ndarray
    objective_value: float
    status: str
    stability_reference_distance_before: float
    stability_reference_distance_after: float
    stability_reference_motion_bound: float

    @property
    def first_weights(self) -> np.ndarray:
        """Return the weights to apply for the next holding block."""

        return self.planned_weights[0]


def estimate_horizon_covariances(
    model: VARProcess,
    horizons: tuple[int, ...],
    bands: dict[str, tuple[float, float]],
    *,
    spectral_points: int,
) -> dict[int, np.ndarray]:
    """Build total spectral covariance matrices for requested holding horizons."""

    output: dict[int, np.ndarray] = {}
    for horizon in horizons:
        parts = model.band_covariances(
            bands,
            points=spectral_points,
            holding_period=horizon,
        )
        output[horizon] = np.sum(np.stack(tuple(parts.values())), axis=0)
    return output


def joint_tracking_iss_constants(
    stability_contraction: float,
    ewma_decay: float,
) -> tuple[float, float, float]:
    """Return a quadratic ISS rate and gains for exposure and EWMA errors."""

    if not 0.0 <= stability_contraction < 1.0:
        raise ValueError("stability_contraction must be in [0, 1)")
    if not 0.0 <= ewma_decay < 1.0:
        raise ValueError("ewma_decay must be in [0, 1)")
    contraction = stability_contraction
    alpha = ewma_decay
    rate = max((1.0 + contraction**2) / 2.0, (1.0 + alpha**2) / 2.0)
    reference_gain = (1.0 + contraction**2) / (1.0 - contraction**2)
    ewma_input_gain = (1.0 + alpha**2) * (1.0 - alpha) / (1.0 + alpha)
    return rate, reference_gain, ewma_input_gain


def invariant_benchmark_action(config: StochasticMPCConfig, factor_count: int) -> np.ndarray:
    """Construct a feasible reference action for the restricted invariant configuration."""

    reference = config.benchmark(factor_count)
    if reference.sum() > config.maximum_total_factor_weight:
        raise ValueError("the benchmark exceeds the exposure budget")
    for configured in (config.stability_reference_weights, config.next_stability_reference_weights):
        if configured is not None and not np.array_equal(np.asarray(configured), reference):
            raise ValueError("the invariant policy requires the fixed benchmark reference")
    if config.stability_reference_motion_bound != 0.0:
        raise ValueError("the invariant policy requires a fixed reference")
    if any(ratio < 1.0 for _, ratio in config.horizon_risk_budget_ratios):
        raise ValueError("the invariant policy requires risk budget ratios of at least one")
    if config.maximum_one_way_turnover is not None and config.maximum_one_way_turnover < 1.0:
        raise ValueError("the invariant policy requires a turnover allowance of at least one")
    if config.minimum_expected_first_block_relative_log_growth is not None:
        raise ValueError("the invariant policy requires no expected growth floor")
    return reference


def choose_mpc_weights(
    scenario_paths: np.ndarray,
    state: PortfolioControlState,
    factor_band_covariances: dict[str, np.ndarray],
    config: StochasticMPCConfig = StochasticMPCConfig(),
    *,
    horizon_covariances: dict[int, np.ndarray] | None = None,
) -> StochasticMPCSolution:
    """Choose a shared weight plan by maximizing a scenario-average objective.

    ``scenario_paths`` has shape ``(scenarios, days, 1 + factors)``. Series zero
    is RF. The remaining series are factor excess returns in controller order.
    Every scenario shares the same planned weights. This prevents future shock
    paths from selecting future weights before those shocks are observed.
    """

    paths = np.asarray(scenario_paths, dtype=float)
    current = np.asarray(state.factor_weights, dtype=float)
    bands = {name: np.asarray(matrix, dtype=float) for name, matrix in factor_band_covariances.items()}
    factor_count = current.size
    total_days = config.block_length * config.prediction_blocks
    if paths.ndim != 3 or paths.shape[0] < 1 or paths.shape[2] != factor_count + 1:
        raise ValueError("scenario_paths must have shape (scenarios, days, 1 + factors)")
    if paths.shape[1] < total_days:
        raise ValueError("scenario_paths are shorter than the MPC prediction horizon")
    if not np.all(np.isfinite(paths)) or not np.all(np.isfinite(current)):
        raise ValueError("scenario paths and current weights must be finite")
    if current.shape != (factor_count,) or np.any(current < -1e-10) or current.sum() > 1.0 + 1e-10:
        raise ValueError("current_weights must be nonnegative and sum to at most one")
    if not bands or any(matrix.shape != (factor_count + 1, factor_count + 1) for matrix in bands.values()):
        raise ValueError("each band covariance must include RF and all factor series")
    if any(not np.all(np.isfinite(matrix)) for matrix in bands.values()):
        raise ValueError("factor band covariances must be finite")

    scenario_count = paths.shape[0]
    weights = cp.Variable((config.prediction_blocks, factor_count))
    nonnegative_constraint = weights >= 0.0
    exposure_budget_constraint = (
        cp.sum(weights, axis=1) <= config.maximum_total_factor_weight
    )
    constraints = [nonnegative_constraint, exposure_budget_constraint]
    if config.stability_reference_weights is None:
        reference = config.benchmark(factor_count)
    else:
        reference = np.asarray(config.stability_reference_weights, dtype=float)
        if reference.shape != (factor_count,):
            raise ValueError("stability_reference_weights must match the factor count")
    if config.next_stability_reference_weights is None:
        next_reference = reference.copy()
    else:
        next_reference = np.asarray(config.next_stability_reference_weights, dtype=float)
        if next_reference.shape != (factor_count,):
            raise ValueError("next_stability_reference_weights must match the factor count")
    reference_motion = float(np.linalg.norm(next_reference - reference))
    if reference_motion > config.stability_reference_motion_bound + 1e-10:
        raise ValueError("stability reference motion exceeds its configured bound")
    distance_before = float(np.linalg.norm(current - reference))
    contraction_radius = (
        config.stability_contraction * distance_before
        + config.stability_reference_motion_bound
    )
    # This first-action contraction gives a direct stability certificate for
    # the executed exposure state, independent of future scenario realizations.
    constraints.append(
        cp.norm(weights[0] - next_reference, 2) <= contraction_radius
    )
    benchmark = np.r_[1.0, config.benchmark(factor_count)]
    horizon_covariances = horizon_covariances or {}
    for horizon, budget_ratio in config.horizon_risk_budget_ratios:
        if horizon not in horizon_covariances:
            raise ValueError(f"missing covariance matrix for risk horizon {horizon}")
        covariance = np.asarray(horizon_covariances[horizon], dtype=float)
        if covariance.shape != (factor_count + 1, factor_count + 1):
            raise ValueError(f"risk covariance for horizon {horizon} has an invalid shape")
        if not np.all(np.isfinite(covariance)):
            raise ValueError(f"risk covariance for horizon {horizon} must be finite")
        horizon_benchmark_risk = float(benchmark @ covariance @ benchmark)
        if horizon_benchmark_risk <= 0.0:
            raise ValueError(f"benchmark risk must be positive at horizon {horizon}")
        for block in range(config.prediction_blocks):
            augmented_weight = cp.hstack([1.0, weights[block]])
            constraints.append(
                cp.quad_form(augmented_weight, cp.psd_wrap(covariance))
                <= budget_ratio * horizon_benchmark_risk
            )
    block_decay = float(
        np.exp(np.log(0.5) * config.block_length / config.ewma_half_life_days)
    )
    ewma_by_scenario = cp.Constant(
        np.full(scenario_count, state.ewma_relative_log_return)
    )
    objective = 0
    band_weight = 1.0 / len(bands)
    benchmark_total_variance = sum(float(benchmark @ matrix @ benchmark) for matrix in bands.values())
    if benchmark_total_variance <= 0.0:
        raise ValueError("benchmark spectral risk must be positive")

    for block in range(config.prediction_blocks):
        start = block * config.block_length
        stop = start + config.block_length
        block_paths = paths[:, start:stop, :]
        rf = block_paths[:, :, 0]
        factors = block_paths[:, :, 1:]
        previous_weight = state.factor_weights if block == 0 else weights[block - 1]
        weight = weights[block]
        weight_change = weight - previous_weight
        one_way_turnover = 0.5 * (
            cp.norm1(weight_change) + cp.abs(cp.sum(weight_change))
        )
        transaction_cost = config.transaction_cost_bps / 10_000.0 * one_way_turnover
        if config.maximum_one_way_turnover is not None:
            constraints.append(one_way_turnover <= config.maximum_one_way_turnover)
        portfolio_simple = rf + cp.sum(
            cp.multiply(factors, cp.reshape(weight, (1, 1, factor_count), order="C")), axis=2
        )
        benchmark_simple = rf + factors @ benchmark[1:]
        portfolio_log = cp.log(1.0 + portfolio_simple)
        benchmark_log = np.log1p(benchmark_simple)
        relative_log = portfolio_log - benchmark_log
        day_adjustment = cp.hstack(
            [
                cp.log(1.0 - transaction_cost),
                cp.Constant(np.zeros(config.block_length - 1)),
            ]
        )
        relative_log = relative_log + cp.reshape(
            day_adjustment, (1, config.block_length), order="C"
        )
        objective += cp.sum(relative_log) / scenario_count

        block_relative_log = cp.sum(relative_log, axis=1)
        if block == 0 and config.minimum_expected_first_block_relative_log_growth is not None:
            constraints.append(
                cp.sum(block_relative_log) / scenario_count
                >= config.minimum_expected_first_block_relative_log_growth
            )
        ewma_by_scenario = block_decay * ewma_by_scenario + (1.0 - block_decay) * block_relative_log
        objective -= config.shortfall_penalty * cp.sum(
            cp.pos(config.ewma_target - ewma_by_scenario)
        ) / scenario_count

        augmented = cp.hstack([1.0, weight])
        for covariance in bands.values():
            portfolio_variance = cp.quad_form(augmented, cp.psd_wrap(covariance))
            benchmark_variance = float(benchmark @ covariance @ benchmark)
            excess = cp.pos(portfolio_variance - benchmark_variance)
            objective -= config.risk_penalty * band_weight * cp.square(
                excess / benchmark_total_variance
            )

    problem = cp.Problem(cp.Maximize(objective), constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        if "SCS" not in cp.installed_solvers():
            raise
        problem.solve(solver=cp.SCS, eps=1e-6, max_iters=50_000)
    else:
        if problem.status == cp.OPTIMAL_INACCURATE and "SCS" in cp.installed_solvers():
            problem.solve(solver=cp.SCS, eps=1e-6, max_iters=50_000)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or weights.value is None:
        fallback = cp.Problem(
            cp.Minimize(cp.sum_squares(weights - current[None, :])), constraints
        )
        fallback.solve(solver=cp.CLARABEL)
        if fallback.status != cp.OPTIMAL or weights.value is None:
            raise RuntimeError("MPC and constrained fallback are infeasible; no certified action exists")
        problem = fallback
    planned = np.asarray(weights.value, dtype=float)
    if not np.all(np.isfinite(planned)):
        raise RuntimeError("stochastic MPC solver returned non-finite weights")
    lower_duals = np.asarray(nonnegative_constraint.dual_value, dtype=float)
    budget_duals = np.asarray(exposure_budget_constraint.dual_value, dtype=float)
    if not np.all(np.isfinite(lower_duals)) or not np.all(np.isfinite(budget_duals)):
        raise RuntimeError("stochastic MPC solver returned non-finite constraint duals")
    planned = np.vstack([_project_unit_simplex(row) for row in planned])
    distance_after = float(np.linalg.norm(planned[0] - next_reference))
    if distance_after > contraction_radius:
        planned[0] = next_reference + (contraction_radius / distance_after) * (
            planned[0] - next_reference
        )
        distance_after = float(np.linalg.norm(planned[0] - next_reference))
    if distance_after > contraction_radius + 1e-12:
        raise RuntimeError("solver result does not satisfy the allocation stability constraint")
    weights.value = planned
    for constraint in constraints:
        if np.max(np.abs(constraint.violation())) > 1e-6:
            raise RuntimeError("numerical correction violates an MPC constraint; action rejected")
    return StochasticMPCSolution(
        planned_weights=planned,
        nonnegative_weight_duals=lower_duals,
        exposure_budget_duals=budget_duals,
        objective_value=float(problem.value),
        status=str(problem.status),
        stability_reference_distance_before=distance_before,
        stability_reference_distance_after=distance_after,
        stability_reference_motion_bound=config.stability_reference_motion_bound,
    )


def _project_unit_simplex(weights: np.ndarray) -> np.ndarray:
    """Project one numerical solver result onto the unit exposure simplex."""

    values = np.asarray(weights, dtype=float)
    clipped = np.maximum(values, 0.0)
    if clipped.sum() <= 1.0:
        return clipped
    ordered = np.sort(clipped)[::-1]
    cumulative = np.cumsum(ordered)
    indices = np.arange(1, values.size + 1)
    active = np.flatnonzero(ordered - (cumulative - 1.0) / indices > 0.0)
    threshold = (cumulative[active[-1]] - 1.0) / (active[-1] + 1)
    return np.maximum(clipped - threshold, 0.0)


def analytical_target(
    scenario_paths: np.ndarray,
    state: PortfolioControlState,
    candidate: np.ndarray,
    horizon_covariances: dict[int, np.ndarray],
    *,
    effort: float,
    config: StochasticMPCConfig = StochasticMPCConfig(),
) -> np.ndarray:
    """Solve the one-block quadratic benchmark mixture in Section 4.

    The candidate defines the end of the segment. The quadratic effort coefficient
    replaces proportional costs in the design. Execution still charges actual costs.
    """

    w = np.asarray(state.factor_weights, dtype=float)
    b = invariant_benchmark_action(config, w.size)
    v = np.asarray(candidate, dtype=float)
    if v.shape != w.shape or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("candidate must be a finite nonnegative factor vector")
    if v.sum() > config.maximum_total_factor_weight or not np.isfinite(effort) or effort <= 0:
        raise ValueError("candidate must satisfy the budget and effort must be positive")
    paths = np.asarray(scenario_paths, dtype=float)
    if paths.ndim != 3 or not len(paths) or paths.shape[1] < config.block_length or paths.shape[2] != w.size + 1:
        raise ValueError("provide at least one complete block of joint return scenarios")
    factors = paths[:, :config.block_length, 1:]
    if not np.isfinite(factors).all():
        raise ValueError("factor scenarios must be finite")
    direction = v - b
    length = np.linalg.norm(direction)
    if length == 0:
        return b
    cap = min(1.0, config.stability_contraction * np.linalg.norm(w - b) / length)
    for horizon, ratio in config.horizon_risk_budget_ratios:
        cov = np.asarray(horizon_covariances[horizon], dtype=float)
        if cov.shape != (w.size + 1, w.size + 1) or not np.isfinite(cov).all():
            raise ValueError("invalid horizon covariance")
        if not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov).min() < -1e-12:
            raise ValueError("horizon covariance must be symmetric positive semidefinite")
        base, step = np.r_[1.0, b], np.r_[0.0, direction]
        variance = base @ cov @ base
        if variance <= 0:
            raise ValueError("benchmark variance must be positive")
        a = step @ cov @ step
        h = step @ cov @ base
        slack = (ratio - 1) * variance
        if a > 0:
            root = np.sqrt(h*h + a*slack)
            cap = min(cap, slack / (root + h) if h > 0 else (root - h) / a)
        elif h > 0:
            cap = min(cap, slack / (2*h))
    payoff = factors.sum(axis=1) @ direction
    rho = 2 ** (-config.block_length / config.ewma_half_life_days)
    intercept = rho * state.ewma_relative_log_return - config.ewma_target
    slope = (1 - rho) * payoff
    numerator = (payoff.mean() + effort * (direction @ (w - b))
                 - config.shortfall_penalty * intercept * slope.mean())
    curvature = effort * length**2 + config.shortfall_penalty * np.mean(slope**2)
    return b + np.clip(numerator / curvature, 0, cap) * direction
