"""Receding-horizon controller with horizon risk budgets on factor exposures.

The state is the exposure vector x of the factor assets. Cash holds the rest of
the capital. The controller plans the exposures x_1, ..., x_N of N blocks of
``block_length`` days. Block j holds x_j, and the trade into block j is
u_j = x_j - x_{j-1}, with x_0 the current drifted exposure.

The controller solves

    maximize    block_length * sum_j mu' x_j - cost_rate * sum_j ||x_j - x_{j-1}||_1
    subject to  the risk budget of each horizon h in ``budgets``,
                ||x_j||_1 <= gross_limit and x_j >= 0 for every block.

A risk budget sigma_h is an annualized volatility. It limits the variance of
every h-day sum inside the plan to sigma_h^2 h / 252:

* h = 1: x_j' Sigma_j x_j, with the next-day covariance for block 1 and the
  mean daily covariance of the block for the later blocks.
* h = m * block_length: X_s' C_s X_s for every run of m consecutive blocks,
  where C_s holds the covariances of the block sums from the mode model.

The controller executes x_1 and solves again at the next decision date. The
static controller solves the same problem with x_1 = ... = x_N.

With a shape term, the controller instead solves

    minimize    sum_h pi_h sigma_h^2(plan) + cost_rate * sum_j ||x_j - x_{j-1}||_1 + M * shortfall
    subject to  252 / N * sum_j mu' x_j >= return_target - shortfall, shortfall >= 0,
                the risk budgets and the exposure limits.

Here sigma_h^2(plan) is the mean annualized variance of the h-day sums inside
the plan. The return target fixes the scale of the portfolio. The shape
weights pi_h then choose which horizon carries the risk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import cvxpy as cp
import numpy as np

from .horizon_portfolio import frequency_covariances, horizon_risk_matrix
from .mode_filter import ModeFilter
from .mode_model import ModeFactorModel, path_covariance, standardize

TRADING_DAYS = 252


@dataclass(frozen=True)
class ControllerConfig:
    """Settings of one controller.

    ``budgets`` maps a horizon in days to an annualized volatility limit. Each
    horizon must be 1 or a multiple of ``block_length`` that fits in the plan.
    """

    budgets: Mapping[int, float]
    static: bool = False
    blocks: int = 12
    block_length: int = 21
    gross_limit: float = 4.0
    cost_rate: float = 0.001
    shape_weights: Mapping[int, float] = field(default_factory=dict)
    return_target: float | None = None
    shortfall_penalty: float = 10.0

    def __post_init__(self) -> None:
        if not self.budgets:
            raise ValueError("a controller needs at least one risk budget")
        for horizon, limit in self.budgets.items():
            if limit <= 0.0:
                raise ValueError("risk budgets must be positive")
            self._check_horizon(horizon)
        for horizon, weight in self.shape_weights.items():
            if weight <= 0.0:
                raise ValueError("shape weights must be positive")
            self._check_horizon(horizon)
        if bool(self.shape_weights) != (self.return_target is not None):
            raise ValueError("a shape term needs a return target, and a return target needs a shape term")

    def _check_horizon(self, horizon: int) -> None:
        if horizon != 1 and (horizon % self.block_length or horizon > self.blocks * self.block_length):
            raise ValueError(f"horizon {horizon} must be 1 or a multiple of the block length inside the plan")

    @property
    def horizons(self) -> tuple[int, ...]:
        """All horizons with a budget or a shape weight."""

        return tuple(sorted(set(self.budgets) | set(self.shape_weights)))

    @property
    def plan_days(self) -> int:
        return self.blocks * self.block_length


@dataclass(frozen=True)
class RiskForecast:
    """The forecast objects of one decision date.

    ``block_covariance[j, k]`` is Cov(sum of the returns of block j, sum of the
    returns of block k), with shape (blocks, blocks, n, n). ``block_daily[j]`` is
    the daily covariance of block j. ``expected_returns`` is the unconditional
    daily mean. ``block_means[j]``, if present, is the expected sum of the returns
    of block j. Without it, every block has block_length * expected_returns.
    """

    next_day: np.ndarray
    block_daily: np.ndarray
    block_covariance: np.ndarray | None
    expected_returns: np.ndarray
    static_horizons: dict[int, np.ndarray] = field(default_factory=dict)
    block_means: np.ndarray | None = None

    def means_by_block(self, blocks: int, block_length: int) -> np.ndarray:
        if self.block_means is not None:
            return np.asarray(self.block_means)
        return np.tile(block_length * np.asarray(self.expected_returns, dtype=float), (blocks, 1))

    def horizon_covariance(self, horizon: int, block_length: int) -> np.ndarray:
        """Return the covariance of the h-day sum from now for a constant exposure."""

        if horizon == 1:
            return self.next_day
        if horizon in self.static_horizons:
            return self.static_horizons[horizon]
        if self.block_covariance is None:
            raise ValueError(f"the forecast has no {horizon}-day covariance")
        count = horizon // block_length
        return self.block_covariance[:count, :count].sum(axis=(0, 1))


def block_sums(daily_path: np.ndarray, block_length: int) -> np.ndarray:
    """Sum a (days, days, n, n) path covariance into (blocks, blocks, n, n) block covariances."""

    days = daily_path.shape[0]
    blocks = days // block_length
    size = daily_path.shape[2]
    trimmed = daily_path[: blocks * block_length, : blocks * block_length]
    return trimmed.reshape(blocks, block_length, blocks, block_length, size, size).sum(axis=(1, 3))


def equal_sharpe_means(daily_volatility: np.ndarray, annual_sharpe: float = 0.4) -> np.ndarray:
    """Return daily means with one annual Sharpe ratio for every asset."""

    return annual_sharpe * np.asarray(daily_volatility) / np.sqrt(TRADING_DAYS)


def model_forecast(
    model: ModeFactorModel,
    history: np.ndarray,
    config: ControllerConfig,
    annual_sharpe: float = 0.4,
    shrinkage: float = 0.0,
    mode_filter: ModeFilter | None = None,
    conditional_mean: bool = True,
    conditional_risk: bool = True,
) -> RiskForecast:
    """Return the forecast objects of the mode model after ``history``.

    The expected returns use the long-run GARCH volatility, so a high current
    volatility does not raise the expected return. ``shrinkage`` s blends the
    block covariance with its value for serially uncorrelated returns:
    (1 - s) C + s C_white, where C_white has no covariance between different days.

    With ``mode_filter``, the forecast is conditional on the filtered mode states
    s_hat after ``history``. The return of day k has the additional mean
    sigma_k * H F^k s_hat, and every covariance loses the part that the past
    explains: Cov(r_i, r_j) -= (sigma_i H F^i) D (sigma_j H F^j)'.
    The flags ``conditional_mean`` and ``conditional_risk`` switch the two parts
    of the filter on or off.
    """

    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0, 1]")

    volatility = model.volatility_path(history, config.plan_days)
    daily = path_covariance(model.decomposition, volatility)
    covariance = model.decomposition.autocovariance(np.array([0]))[0]
    per_day = volatility[:, :, None] * covariance[None] * volatility[:, None, :]
    block_daily = per_day.reshape(config.blocks, config.block_length, *covariance.shape).mean(axis=1)
    block_daily[0] = per_day[0]
    blocks = block_sums(daily, config.block_length)
    if shrinkage > 0.0:
        white = np.zeros_like(blocks)
        sums = per_day.reshape(config.blocks, config.block_length, *covariance.shape).sum(axis=1)
        white[np.arange(config.blocks), np.arange(config.blocks)] = sums
        blocks = (1.0 - shrinkage) * blocks + shrinkage * white
    expected = equal_sharpe_means(np.sqrt(model.garch.long_run_variance), annual_sharpe)
    block_means = None
    if mode_filter is not None:
        standardized = standardize(history, model.garch)
        state = mode_filter.states(standardized - standardized.mean(axis=0))
        # loadings[k] maps the state to the mean of r_{t+k+1}: sigma_{k+1} * H F^{k+1}.
        loadings = volatility[:, :, None] * mode_filter.loadings(config.plan_days)
        shape = (config.blocks, config.block_length)
        if conditional_mean:
            conditional = (loadings @ state).reshape(*shape, -1).sum(axis=1)
            block_means = config.block_length * expected[None, :] + conditional
        if conditional_risk:
            explained = loadings @ mode_filter.explained_root
            block_explained = explained.reshape(*shape, *explained.shape[1:]).sum(axis=1)
            blocks = blocks - np.einsum("jar,kbr->jkab", block_explained, block_explained)
            per_day = per_day - np.einsum("kar,kbr->kab", explained, explained)
            block_daily = per_day.reshape(config.blocks, config.block_length, *covariance.shape).mean(axis=1)
            block_daily[0] = per_day[0]
    return RiskForecast(
        next_day=per_day[0],
        block_daily=block_daily,
        block_covariance=blocks,
        expected_returns=expected,
        block_means=block_means,
    )


def periodogram_forecast(
    window: np.ndarray, config: ControllerConfig, shrinkage: float = 0.5, annual_sharpe: float = 0.4
) -> RiskForecast:
    """Return the static forecast of the earlier factor report from the periodogram of ``window``.

    The h-day covariance is h times the preference risk matrix of {h: 1}, shrunk
    toward the sample covariance. The forecast has no block covariance, so only
    a static controller can use it.
    """

    parts = frequency_covariances(window)
    covariance = parts[1].sum(axis=0)
    horizons = {
        h: h * horizon_risk_matrix(window, {h: 1.0}, shrinkage=shrinkage, contributions=parts)
        for h in config.budgets
        if h != 1
    }
    return RiskForecast(
        next_day=covariance,
        block_daily=np.repeat(covariance[None], config.blocks, axis=0),
        block_covariance=None,
        expected_returns=equal_sharpe_means(np.sqrt(np.diag(covariance)), annual_sharpe),
        static_horizons=horizons,
    )


def _root(matrix: np.ndarray) -> np.ndarray:
    """Return F with F' F equal to the positive semidefinite part of ``matrix``."""

    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    return (vectors * np.sqrt(np.maximum(values, 0.0))).T


def _stacked(block: np.ndarray) -> np.ndarray:
    """Turn a (m, m, n, n) block covariance into the (m n, m n) matrix of the stacked exposures."""

    count, _, size, _ = block.shape
    return block.transpose(0, 2, 1, 3).reshape(count * size, count * size)


@dataclass(frozen=True)
class ControllerSolution:
    """The planned exposures, the solver status, and the ex-ante volatility of each budget horizon."""

    plan: np.ndarray
    status: str
    ex_ante: dict[int, float]
    shortfall: float = 0.0

    @property
    def first(self) -> np.ndarray:
        return self.plan[0]


class SpectralController:
    """A compiled convex program for one configuration and one number of assets.

    The program uses cvxpy parameters, so each decision only updates the data.
    """

    def __init__(self, config: ControllerConfig, size: int):
        self.config = config
        self.size = size
        steps = 1 if config.static else config.blocks
        self.exposures = cp.Variable((steps, size), nonneg=True)
        self.current = cp.Parameter(size)
        # means[j] is the expected return sum of block j; a static exposure gets the sum over all blocks.
        self.means = cp.Parameter((steps, size))
        self.roots: dict[tuple[int, int], cp.Parameter] = {}
        exposures = self.exposures
        previous = cp.vstack([cp.reshape(self.current, (1, size), order="C"), exposures[:-1]]) if steps > 1 else None
        trades = exposures - previous if previous is not None else exposures - cp.reshape(self.current, (1, size), order="C")
        reward = cp.sum(cp.multiply(exposures, self.means))
        cost = config.cost_rate * cp.sum(cp.abs(trades))
        constraints = [cp.sum(cp.abs(exposures), axis=1) <= config.gross_limit]
        shape_risk = 0
        for horizon in config.horizons:
            windows = self._windows(horizon)
            for start, count in windows:
                root = cp.Parameter((count * size, count * size), name=f"root_{horizon}_{start}")
                self.roots[(horizon, start)] = root
                stacked = cp.reshape(exposures[start : start + count], (count * size,), order="C")
                # The root is scaled by sqrt(252 / h), so the norm is an annualized volatility of order 0.1.
                volatility = root @ stacked
                if horizon in config.budgets:
                    constraints.append(cp.norm(volatility, 2) <= config.budgets[horizon])
                if horizon in config.shape_weights:
                    shape_risk = shape_risk + config.shape_weights[horizon] / len(windows) * cp.sum_squares(volatility)
        self.shortfall = None
        if config.return_target is None:
            self.problem = cp.Problem(cp.Maximize(reward - cost), constraints)
        else:
            # The reward of the whole plan is its expected return over plan_days; scale it to one year.
            annual = reward * TRADING_DAYS / config.plan_days
            self.shortfall = cp.Variable(nonneg=True)
            constraints.append(annual >= config.return_target - self.shortfall)
            objective = shape_risk + cost + config.shortfall_penalty * self.shortfall
            self.problem = cp.Problem(cp.Minimize(objective), constraints)

    def _windows(self, horizon: int) -> list[tuple[int, int]]:
        """Return (first block, number of blocks) for each constrained run of blocks."""

        config = self.config
        if config.static:
            return [(0, 1)]
        if horizon == 1:
            return [(j, 1) for j in range(config.blocks)]
        count = horizon // config.block_length
        return [(start, count) for start in range(config.blocks - count + 1)]

    def _risk_matrix(self, forecast: RiskForecast, horizon: int, start: int, count: int) -> np.ndarray:
        if self.config.static:
            return forecast.horizon_covariance(horizon, self.config.block_length)
        if horizon == 1:
            return forecast.block_daily[start]
        if forecast.block_covariance is None:
            raise ValueError("a planning controller needs a block covariance")
        return _stacked(forecast.block_covariance[start : start + count, start : start + count])

    def solve(self, forecast: RiskForecast, current: np.ndarray) -> ControllerSolution:
        """Solve the plan for ``forecast`` from the exposure ``current``."""

        self.current.value = np.asarray(current, dtype=float)
        means = forecast.means_by_block(self.config.blocks, self.config.block_length)
        self.means.value = means.sum(axis=0, keepdims=True) if self.config.static else means
        matrices = {}
        for (horizon, start), root in self.roots.items():
            count = root.shape[0] // self.size
            matrices[(horizon, start)] = self._risk_matrix(forecast, horizon, start, count)
            root.value = np.sqrt(TRADING_DAYS / horizon) * _root(matrices[(horizon, start)])
        self.problem.solve(solver=cp.CLARABEL)
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"controller failed with status {self.problem.status}")
        plan = np.maximum(np.asarray(self.exposures.value), 0.0)
        if self.config.static:
            plan = np.repeat(plan, self.config.blocks, axis=0)
        ex_ante = {}
        for horizon in self.config.horizons:
            count = 1 if horizon == 1 else horizon // self.config.block_length
            if horizon == 1:
                variance = plan[0] @ forecast.next_day @ plan[0]
            elif forecast.block_covariance is not None:
                stacked = plan[:count].ravel()
                variance = stacked @ _stacked(forecast.block_covariance[:count, :count]) @ stacked
            else:
                variance = plan[0] @ forecast.horizon_covariance(horizon, self.config.block_length) @ plan[0]
            ex_ante[horizon] = float(np.sqrt(max(variance, 0.0) * TRADING_DAYS / horizon))
        shortfall = 0.0 if self.shortfall is None else float(self.shortfall.value)
        return ControllerSolution(plan, self.problem.status, ex_ante, shortfall)


def drift(exposure: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Return the exposure after one day: x_i (1 + r_i) / (1 + x' r)."""

    return exposure * (1.0 + returns) / (1.0 + exposure @ returns)
