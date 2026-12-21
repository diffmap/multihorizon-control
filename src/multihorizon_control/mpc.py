"""Convex deterministic multi-horizon MPC for the phase-one demo."""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from .spectral import stacked_exposure


@dataclass(frozen=True)
class MPCConfig:
    """Weights, limits, and risk terms of the MPC problem.

    The stage risk cost at step ``h`` is ``s * (R_band + R_factor + R_residual)``:

    - ``R_band = sum_k alpha_k w.T Q~_k w``: total band variance, with
      ``alpha = risk_weights`` and the inflated covariance ``Q~``.
    - ``R_factor = sum_k x_k.T L_k^(1/2) Sigma_f,k L_k^(1/2) x_k``: the factor
      variance in each band, with ``x_k = B_k.T w`` and the diagonal matrix
      ``L_k = diag(factor_risk_weights[k])``. A weight sets the cost of one
      factor in one band.
    - ``R_residual = sum_k gamma_k w.T D_k w``: the idiosyncratic variance, with
      ``gamma = residual_risk_weights``.

    ``R_band`` contains the factor and residual variance again, so a decomposed
    risk control usually sets ``risk_weights`` to zero.
    ``normalize_risk`` sets ``s = n / trace(sum_k Q_k)`` at the first step. Then
    a weight of one charges a cost of one for the variance of the average asset.
    Without normalization, ``s = 1`` and a daily variance near 1e-5 has almost
    no effect next to the exposure cost.

    ``exposure_weights`` with shape ``(bands, factors)`` is the diagonal of the
    tracking matrix ``R``: the exposure cost is ``exposure_weight * sum_{k,f}
    R[k, f] (b[k, f] - b*[k, f])^2``. A zero weight releases one band or factor from
    its target. The default ``R = 1`` weights every exposure equally. The robust
    term uses ``||R^(1/2) e|| + rho * max(R^(1/2)) ||w||``, an upper bound on the
    worst case over the beta ball.

    ``weight_lower`` and ``weight_upper`` are one bound for every asset, or one
    bound for each asset in the asset order of the data.
    """

    horizon: int = 5
    exposure_weight: float = 20.0
    exposure_weights: np.ndarray | None = None
    risk_weights: np.ndarray | None = None
    turnover_l2: float = 0.05
    turnover_l1: float = 0.002
    return_weight: float = 0.0
    weight_lower: float | np.ndarray = 0.0
    weight_upper: float | np.ndarray = 0.45
    trade_limit: float = 0.12
    checkpoint_turnover_limit: float = 0.50
    beta_uncertainty_radius: float = 0.0
    covariance_inflation: float = 0.0
    factor_risk_weights: np.ndarray | None = None
    residual_risk_weights: np.ndarray | None = None
    normalize_risk: bool = False


def exposure_scale(config: MPCConfig, n_bands: int, n_factors: int) -> np.ndarray:
    """Return ``sqrt(R)`` as a vector in the stacked exposure order, band-major."""

    if config.exposure_weights is None:
        return np.ones(n_bands * n_factors)
    weights = np.asarray(config.exposure_weights, dtype=float)
    if weights.shape != (n_bands, n_factors) or np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("exposure_weights must be finite and nonnegative with shape (bands, factors)")
    return np.sqrt(weights).ravel()


def asset_bounds(
    lower: float | np.ndarray, upper: float | np.ndarray, n_assets: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the weight bounds as two arrays with shape ``(assets,)``.

    A float applies to every asset. The bounds must satisfy ``lower <= upper``
    and ``sum(lower) <= 1 <= sum(upper)``, so a fully invested portfolio exists.
    """

    bounds = []
    for name, value in (("weight_lower", lower), ("weight_upper", upper)):
        array = np.asarray(value, dtype=float)
        if array.ndim == 0:
            array = np.full(n_assets, float(array))
        if array.shape != (n_assets,) or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be a finite float or have shape ({n_assets},)")
        bounds.append(array)
    lower_array, upper_array = bounds
    if np.any(lower_array > upper_array):
        raise ValueError("weight_lower must not exceed weight_upper")
    if lower_array.sum() > 1.0 + 1e-12 or upper_array.sum() < 1.0 - 1e-12:
        raise ValueError("the weight bounds must allow weights that sum to one")
    return lower_array, upper_array


@dataclass(frozen=True)
class MPCSolution:
    first_trade: np.ndarray
    planned_weights: np.ndarray
    planned_trades: np.ndarray
    objective_value: float
    status: str


@dataclass(frozen=True)
class _MPCInputs:
    """Validated MPC data with one row for each horizon step."""

    current: np.ndarray  # (assets,)
    beta_path: np.ndarray  # (horizon, bands, factors, assets)
    covariance_path: np.ndarray  # (horizon, bands, assets, assets)
    target_path: np.ndarray  # (horizon, bands * factors)
    expected: np.ndarray  # (horizon, assets)
    risk_weights: np.ndarray  # (bands,)
    factor_covariance_path: np.ndarray  # (horizon, bands, factors, factors)
    residual_covariance_path: np.ndarray  # (horizon, bands, assets, assets)
    factor_risk_weights: np.ndarray  # (bands, factors)
    residual_risk_weights: np.ndarray  # (bands,)
    risk_scale: float


def _prepare_inputs(
    current_weights: np.ndarray,
    betas: np.ndarray,
    asset_covariances: np.ndarray,
    target_exposure: np.ndarray,
    expected_returns: np.ndarray | None,
    config: MPCConfig,
    factor_covariances: np.ndarray | None = None,
    residual_covariances: np.ndarray | None = None,
) -> _MPCInputs:
    """Validate the MPC data and repeat frozen inputs over the horizon."""

    current = np.asarray(current_weights, dtype=float)
    beta_array = np.asarray(betas, dtype=float)
    covariances = np.asarray(asset_covariances, dtype=float)
    target = np.asarray(target_exposure, dtype=float)
    n_assets = current.size
    if beta_array.ndim == 3:
        beta_path = np.repeat(beta_array[None, ...], config.horizon, axis=0)
    elif beta_array.ndim == 4 and beta_array.shape[0] == config.horizon:
        beta_path = beta_array
    else:
        raise ValueError("betas must have shape (bands, factors, assets) or (horizon, bands, factors, assets)")
    if beta_path.shape[3] != n_assets:
        raise ValueError("betas have an invalid asset dimension")
    if covariances.ndim == 3:
        covariance_path = np.repeat(covariances[None, ...], config.horizon, axis=0)
    elif covariances.ndim == 4 and covariances.shape[0] == config.horizon:
        covariance_path = covariances
    else:
        raise ValueError("asset_covariances must have a matching horizon dimension")
    if covariance_path.shape != (config.horizon, beta_path.shape[1], n_assets, n_assets):
        raise ValueError("asset_covariances has an invalid shape")
    target_array = np.asarray(target_exposure, dtype=float)
    target_size = beta_path.shape[1] * beta_path.shape[2]
    if target_array.shape == (target_size,):
        target_path = np.repeat(target_array[None, :], config.horizon, axis=0)
    elif target_array.shape == (config.horizon, target_size):
        target_path = target_array
    else:
        raise ValueError("target_exposure must have shape (bands * factors,) or (horizon, bands * factors)")
    if not np.isclose(current.sum(), 1.0):
        raise ValueError("current_weights must sum to one")
    if config.horizon < 1:
        raise ValueError("horizon must be positive")
    if config.beta_uncertainty_radius < 0 or config.covariance_inflation < 0:
        raise ValueError("uncertainty parameters must be nonnegative")

    risk_weights = np.ones(beta_path.shape[1]) if config.risk_weights is None else np.asarray(config.risk_weights)
    if risk_weights.shape != (beta_path.shape[1],) or np.any(risk_weights < 0):
        raise ValueError("risk_weights must be nonnegative with one value per band")
    if expected_returns is None:
        expected = np.zeros((config.horizon, n_assets))
    else:
        expected = np.asarray(expected_returns, dtype=float)
        if expected.shape == (n_assets,):
            expected = np.repeat(expected[None, :], config.horizon, axis=0)
        if expected.shape != (config.horizon, n_assets):
            raise ValueError("expected_returns must have shape (assets,) or (horizon, assets)")

    n_bands, n_factors = beta_path.shape[1], beta_path.shape[2]
    factor_weights = (
        np.zeros((n_bands, n_factors)) if config.factor_risk_weights is None
        else np.asarray(config.factor_risk_weights, dtype=float)
    )
    if factor_weights.shape != (n_bands, n_factors) or np.any(factor_weights < 0):
        raise ValueError("factor_risk_weights must be nonnegative with shape (bands, factors)")
    residual_weights = (
        np.zeros(n_bands) if config.residual_risk_weights is None
        else np.asarray(config.residual_risk_weights, dtype=float)
    )
    if residual_weights.shape != (n_bands,) or np.any(residual_weights < 0):
        raise ValueError("residual_risk_weights must be nonnegative with one value per band")
    factor_path = _component_path(
        factor_covariances, config.horizon, (n_bands, n_factors, n_factors), "factor_covariances",
        required=bool(np.any(factor_weights > 0)),
    )
    residual_path = _component_path(
        residual_covariances, config.horizon, (n_bands, n_assets, n_assets), "residual_covariances",
        required=bool(np.any(residual_weights > 0)),
    )
    risk_scale = 1.0
    if config.normalize_risk:
        total_variance = float(np.trace(covariance_path[0].sum(axis=0)))
        if total_variance <= 0:
            raise ValueError("normalize_risk requires a positive total asset variance")
        risk_scale = n_assets / total_variance
    return _MPCInputs(
        current, beta_path, covariance_path, target_path, expected, risk_weights,
        factor_path, residual_path, factor_weights, residual_weights, risk_scale,
    )


def _component_path(
    values: np.ndarray | None, horizon: int, shape: tuple[int, int, int], name: str, *, required: bool
) -> np.ndarray:
    """Return a covariance path with shape ``(horizon, *shape)``, or zeros when it is unused."""

    if values is None:
        if required:
            raise ValueError(f"{name} is required when its risk weights are positive")
        return np.zeros((horizon, *shape))
    array = np.asarray(values, dtype=float)
    if array.shape == shape:
        return np.repeat(array[None], horizon, axis=0)
    if array.shape != (horizon, *shape):
        raise ValueError(f"{name} must have shape {shape} or {(horizon, *shape)}")
    return array


def _weighted_factor_covariances(inputs: _MPCInputs) -> np.ndarray:
    """Return ``L_k^(1/2) Sigma_f,k L_k^(1/2)`` with shape ``(horizon, bands, factors, factors)``."""

    root = np.sqrt(inputs.factor_risk_weights)
    return root[None, :, :, None] * inputs.factor_covariance_path * root[None, :, None, :]


def solve_mpc(
    current_weights: np.ndarray,
    betas: np.ndarray,
    asset_covariances: np.ndarray,
    target_exposure: np.ndarray,
    *,
    expected_returns: np.ndarray | None = None,
    config: MPCConfig = MPCConfig(),
    factor_covariances: np.ndarray | None = None,
    residual_covariances: np.ndarray | None = None,
) -> MPCSolution:
    """Solve a constrained multi-step quadratic program.

    This first implementation uses a frozen spectral snapshot. It imposes
    budget, box, per-step turnover, and cumulative checkpoint constraints.
    At the checkpoints ``h = horizon // 2`` and ``h = horizon``, the planned
    turnover ``sum_{q <= h} ||u_q||_1`` must not exceed
    ``checkpoint_turnover_limit``. A round trip counts in full.
    ``MPCConfig`` defines the band, factor, and residual risk terms.
    ``factor_covariances`` and ``residual_covariances`` have the frozen or
    path shapes of ``SpectralForecast``. They are necessary only when their
    risk weights are positive. This loop formulation is the reference for
    ``ParametricMPC``.
    """

    inputs = _prepare_inputs(
        current_weights, betas, asset_covariances, target_exposure, expected_returns, config,
        factor_covariances, residual_covariances,
    )
    weighted_factor_covariances = _weighted_factor_covariances(inputs)
    lower, upper = asset_bounds(config.weight_lower, config.weight_upper, inputs.current.size)
    scale = exposure_scale(config, inputs.beta_path.shape[1], inputs.beta_path.shape[2])
    current, beta_path, covariance_path = inputs.current, inputs.beta_path, inputs.covariance_path
    target_path, expected, risk_weights = inputs.target_path, inputs.expected, inputs.risk_weights
    n_assets = current.size
    weights = cp.Variable((config.horizon + 1, n_assets))
    trades = cp.Variable((config.horizon, n_assets))
    constraints = [weights[0] == current]

    objective = 0
    for step in range(1, config.horizon + 1):
        band_risk = 0
        constraints += [
            weights[step] == weights[step - 1] + trades[step - 1],
            cp.sum(weights[step]) == 1,
            cp.sum(trades[step - 1]) == 0,
            weights[step] >= lower,
            weights[step] <= upper,
            cp.norm1(trades[step - 1]) <= config.trade_limit,
        ]
        exposure = cp.hstack([beta @ weights[step] for beta in beta_path[step - 1]])
        if config.beta_uncertainty_radius > 0:
            worst_case_error = cp.norm2(cp.multiply(scale, exposure - target_path[step - 1])) + (
                config.beta_uncertainty_radius * scale.max() * cp.norm2(weights[step])
            )
            objective += config.exposure_weight * cp.square(worst_case_error)
        else:
            objective += config.exposure_weight * cp.sum_squares(cp.multiply(scale, exposure - target_path[step - 1]))
        objective += config.turnover_l2 * cp.sum_squares(trades[step - 1])
        objective += config.turnover_l1 * cp.norm1(trades[step - 1])
        band_risk += sum(
            risk_weights[k]
            * cp.quad_form(
                weights[step],
                (1.0 + config.covariance_inflation) * covariance_path[step - 1, k]
                + config.covariance_inflation
                * np.trace(covariance_path[step - 1, k])
                / n_assets
                * np.eye(n_assets),
            )
            for k in range(len(risk_weights))
        )
        for k in range(len(risk_weights)):
            if np.any(inputs.factor_risk_weights[k] > 0):
                band_risk += cp.quad_form(
                    beta_path[step - 1, k] @ weights[step], weighted_factor_covariances[step - 1, k]
                )
            if inputs.residual_risk_weights[k] > 0:
                band_risk += inputs.residual_risk_weights[k] * cp.quad_form(
                    weights[step], inputs.residual_covariance_path[step - 1, k]
                )
        objective += inputs.risk_scale * band_risk
        objective -= config.return_weight * expected[step - 1] @ weights[step]
        if step in {config.horizon // 2, config.horizon}:
            cumulative_turnover = sum(cp.norm1(trades[q]) for q in range(step))
            constraints.append(cumulative_turnover <= config.checkpoint_turnover_limit)

    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or weights.value is None:
        raise RuntimeError(f"MPC solve failed with status {problem.status}")
    return MPCSolution(
        first_trade=np.asarray(trades.value[0]).ravel(),
        planned_weights=np.asarray(weights.value),
        planned_trades=np.asarray(trades.value),
        objective_value=float(problem.value),
        status=str(problem.status),
    )


def _risk_factors(inputs: _MPCInputs, config: MPCConfig) -> np.ndarray:
    """Return ``F_h`` with ``F_h.T @ F_h`` equal to the stage risk matrix of step ``h``.

    The stage risk matrix is ``s * (sum_k alpha_k Q~_k,h + sum_k B_k L~_k B_k.T
    + sum_k gamma_k D_k,h)``, with the terms that ``MPCConfig`` defines.

    ``Q~ = (1 + c) Q + c trace(Q) / n I`` is the inflated band covariance.
    The eigenvalue clip at zero removes negative round-off only.
    """

    n_assets = inputs.current.size
    inflation = config.covariance_inflation
    traces = np.trace(inputs.covariance_path, axis1=2, axis2=3)
    inflated = (1.0 + inflation) * inputs.covariance_path + (
        inflation * traces[..., None, None] / n_assets * np.eye(n_assets)
    )
    combined = np.einsum("k,hkij->hij", inputs.risk_weights, inflated)
    combined = combined + np.einsum(
        "hkfa,hkfg,hkgb->hab", inputs.beta_path, _weighted_factor_covariances(inputs), inputs.beta_path
    )
    combined = inputs.risk_scale * (
        combined + np.einsum("k,hkij->hij", inputs.residual_risk_weights, inputs.residual_covariance_path)
    )
    eigenvalues, eigenvectors = np.linalg.eigh((combined + combined.transpose(0, 2, 1)) / 2.0)
    return np.sqrt(np.maximum(eigenvalues, 0.0))[:, :, None] * eigenvectors.transpose(0, 2, 1)


class ParametricMPC:
    """Solve the ``solve_mpc`` problem with one canonicalization for many decisions.

    The constructor builds the problem once with cvxpy parameters. The problem
    follows the disciplined parametrized programming (DPP) rules, so cvxpy
    canonicalizes it at the first solve and reuses that form at later solves.

    The problem is the same as ``solve_mpc``, with two exact rewrites:

    - Weights: ``W = 1 w_0.T + S U``, with ``S`` the lower-triangular matrix of ones.
    - Stage risk: the band, factor, and residual risk terms of ``MPCConfig`` sum
      to ``||F_h w||^2``, with ``F_h`` from ``_risk_factors``.

    The constructor fixes the dimensions and every ``MPCConfig`` value.
    Each solve supplies the weights, betas, covariances, targets, and returns.
    """

    def __init__(self, n_assets: int, n_bands: int, n_factors: int, config: MPCConfig = MPCConfig()):
        if config.horizon < 1:
            raise ValueError("horizon must be positive")
        if config.beta_uncertainty_radius < 0 or config.covariance_inflation < 0:
            raise ValueError("uncertainty parameters must be nonnegative")
        horizon, exposure_size = config.horizon, n_bands * n_factors
        lower, upper = asset_bounds(config.weight_lower, config.weight_upper, n_assets)
        self.config = config
        self.shape = (n_bands, n_factors, n_assets)
        self._current = cp.Parameter(n_assets)
        self._exposure_matrices = [cp.Parameter((exposure_size, n_assets)) for _ in range(horizon)]
        self._risk_factors = [cp.Parameter((n_assets, n_assets)) for _ in range(horizon)]
        self._targets = cp.Parameter((horizon, exposure_size))
        self._expected = cp.Parameter((horizon, n_assets))
        self._trades = cp.Variable((horizon, n_assets))
        self._weights = cp.Variable((horizon, n_assets))

        trades, weights = self._trades, self._weights
        trade_size = cp.sum(cp.abs(trades), axis=1)
        cumulative = np.tril(np.ones((horizon, horizon)))
        initial = np.ones((horizon, 1)) @ cp.reshape(self._current, (1, n_assets), order="C")
        checkpoints = sorted(step for step in {horizon // 2, horizon} if step >= 1)
        constraints = [
            weights == initial + cumulative @ trades,
            cp.sum(trades, axis=1) == 0,
            weights >= lower[None, :],
            weights <= upper[None, :],
            trade_size <= config.trade_limit,
        ] + [cp.sum(trade_size[:step]) <= config.checkpoint_turnover_limit for step in checkpoints]

        exposure = cp.vstack([self._exposure_matrices[h] @ weights[h] for h in range(horizon)])
        scale = exposure_scale(config, n_bands, n_factors)
        error = cp.multiply(scale[None, :], exposure - self._targets)
        if config.beta_uncertainty_radius > 0:
            worst_case = cp.norm(error, 2, axis=1) + (
                config.beta_uncertainty_radius * scale.max() * cp.norm(weights, 2, axis=1)
            )
            exposure_cost = cp.sum(cp.square(worst_case))
        else:
            exposure_cost = cp.sum_squares(error)
        risk = cp.hstack([self._risk_factors[h] @ weights[h] for h in range(horizon)])
        objective = (
            config.exposure_weight * exposure_cost
            + cp.sum_squares(risk)
            + config.turnover_l2 * cp.sum_squares(trades)
            + config.turnover_l1 * cp.sum(trade_size)
            - config.return_weight * cp.sum(cp.multiply(self._expected, weights))
        )
        self._problem = cp.Problem(cp.Minimize(objective), constraints)

    @property
    def is_dpp(self) -> bool:
        return self._problem.is_dpp()

    def solve(
        self,
        current_weights: np.ndarray,
        betas: np.ndarray,
        asset_covariances: np.ndarray,
        target_exposure: np.ndarray,
        *,
        expected_returns: np.ndarray | None = None,
        factor_covariances: np.ndarray | None = None,
        residual_covariances: np.ndarray | None = None,
    ) -> MPCSolution:
        """Solve for new data. The inputs have the same shapes as for ``solve_mpc``."""

        inputs = _prepare_inputs(
            current_weights, betas, asset_covariances, target_exposure, expected_returns, self.config,
            factor_covariances, residual_covariances,
        )
        if inputs.beta_path.shape[1:] != self.shape:
            raise ValueError(f"betas must have (bands, factors, assets) = {self.shape}")
        horizon = self.config.horizon
        self._current.value = inputs.current
        for step, (beta, factor) in enumerate(zip(inputs.beta_path, _risk_factors(inputs, self.config))):
            self._exposure_matrices[step].value = beta.reshape(-1, inputs.current.size)
            self._risk_factors[step].value = factor
        self._targets.value = inputs.target_path
        self._expected.value = inputs.expected
        self._problem.solve(solver=cp.CLARABEL)
        if self._problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or self._weights.value is None:
            raise RuntimeError(f"MPC solve failed with status {self._problem.status}")
        return MPCSolution(
            first_trade=np.asarray(self._trades.value[0]).ravel(),
            planned_weights=np.vstack([inputs.current, self._weights.value]),
            planned_trades=np.asarray(self._trades.value).reshape(horizon, -1),
            objective_value=float(self._problem.value),
            status=str(self._problem.status),
        )


def attainable_target(
    betas: np.ndarray,
    target_exposure: np.ndarray,
    *,
    weight_upper: float | np.ndarray = 0.45,
) -> tuple[np.ndarray, float]:
    """Project a target onto the long-only budget-feasible exposure set.

    ``weight_upper`` is one bound for every asset or one bound for each asset.
    """

    beta_array = np.asarray(betas, dtype=float)
    target = np.asarray(target_exposure, dtype=float)
    n_assets = beta_array.shape[2]
    _, weight_upper = asset_bounds(0.0, weight_upper, n_assets)
    weights = cp.Variable(n_assets)
    exposure = cp.hstack([beta @ weights for beta in beta_array])
    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(exposure - target)),
        [cp.sum(weights) == 1, weights >= 0, weights <= weight_upper],
    )
    problem.solve(solver=cp.CLARABEL)
    if weights.value is None:
        raise RuntimeError(f"target projection failed with status {problem.status}")
    return np.asarray(weights.value).ravel(), float(np.sqrt(problem.value))
