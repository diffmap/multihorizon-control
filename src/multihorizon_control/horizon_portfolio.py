"""Portfolio construction from risk preferences over holding horizons.

The investor states a preference ``pi_h >= 0`` over holding horizons ``h`` in days,
with ``sum_h pi_h = 1``. The preference sets the frequency weighting

    psi(w) = sum_h pi_h * K_h(w) / h,    K_h(w) = sin^2(h w / 2) / sin^2(w / 2).

The preference-weighted risk of the weights ``x`` is ``x' Sigma_psi x`` with

    Sigma_psi = sum_j psi(w_j) C_j,

where ``C_j`` is the contribution of the DFT frequency ``w_j`` to the sample
covariance. For ``pi = {h: 1}``, ``x' Sigma_psi x`` is the variance of the circular
``h``-day sum of the portfolio returns, divided by ``h``. For ``pi = {1: 1}``,
``Sigma_psi`` is the sample covariance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import cvxpy as cp
import numpy as np

TRADING_DAYS = 252.0


def horizon_kernel(omega: np.ndarray, horizon: int) -> np.ndarray:
    """Return ``K_h(w) / h``. The value at ``w = 0`` is ``h``."""

    if horizon < 1:
        raise ValueError("horizon must be a positive number of days")
    omega = np.asarray(omega, dtype=float)
    half_sine = np.sin(omega / 2.0)
    at_zero = np.isclose(half_sine, 0.0)
    safe = np.where(at_zero, 1.0, half_sine)
    kernel = np.sin(horizon * omega / 2.0) ** 2 / safe**2 / horizon
    return np.where(at_zero, float(horizon), kernel)


def validate_preference(preference: Mapping[int, float]) -> dict[int, float]:
    """Return the preference with weights that sum to 1."""

    if not preference:
        raise ValueError("the preference must contain one horizon")
    cleaned = {int(horizon): float(weight) for horizon, weight in preference.items()}
    if any(horizon < 1 for horizon in cleaned) or any(weight < 0 or not np.isfinite(weight) for weight in cleaned.values()):
        raise ValueError("horizons must be positive and weights must be finite and nonnegative")
    total = sum(cleaned.values())
    if total <= 0:
        raise ValueError("the preference weights must have a positive sum")
    return {horizon: weight / total for horizon, weight in cleaned.items()}


def frequency_weights(omega: np.ndarray, preference: Mapping[int, float]) -> np.ndarray:
    """Return ``psi(w) = sum_h pi_h K_h(w) / h`` on the frequencies ``omega``."""

    weights = validate_preference(preference)
    return sum(weight * horizon_kernel(omega, horizon) for horizon, weight in weights.items())


def frequency_covariances(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the frequencies ``w_j`` and the covariance contributions ``C_j``.

    The function demeans the returns. ``C_j`` has shape ``(frequencies, n, n)``
    and covers the frequencies ``0 < w_j <= pi``. The sum of ``C_j`` is the sample
    covariance with divisor ``T`` (Parseval). A frequency below the Nyquist
    frequency counts twice, because it stands for itself and its conjugate.
    """

    data = np.asarray(returns, dtype=float)
    if data.ndim != 2 or data.shape[0] < 4:
        raise ValueError("returns must have shape (time, assets) with 4 or more rows")
    length = data.shape[0]
    transform = np.fft.rfft(data - data.mean(axis=0), axis=0)[1:]
    index = np.arange(1, transform.shape[0] + 1)
    multiplicity = np.where(2 * index == length, 1.0, 2.0)
    outer = np.real(transform[:, :, None] * np.conj(transform[:, None, :]))
    return 2.0 * np.pi * index / length, multiplicity[:, None, None] * outer / length**2


def horizon_risk_matrix(
    returns: np.ndarray,
    preference: Mapping[int, float],
    *,
    shrinkage: float = 0.0,
    contributions: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Return the preference-weighted risk matrix ``Sigma_psi`` in daily units.

    ``shrinkage`` in ``[0, 1]`` mixes ``Sigma_psi`` with the sample covariance:
    ``(1 - s) Sigma_psi + s Sigma``. The sample covariance is the value of
    ``Sigma_psi`` for returns with a flat spectrum, so the shrinkage pulls a noisy
    low-frequency estimate toward independent returns. ``contributions`` lets a
    caller reuse one ``frequency_covariances`` result for several preferences.
    """

    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0, 1]")
    omega, parts = frequency_covariances(returns) if contributions is None else contributions
    covariance = parts.sum(axis=0)
    weighted = np.einsum("j,jab->ab", frequency_weights(omega, preference), parts)
    matrix = (1.0 - shrinkage) * weighted + shrinkage * covariance
    return 0.5 * (matrix + matrix.T)


def circular_horizon_variance(returns: np.ndarray, horizon: int) -> np.ndarray:
    """Covariance of circular ``h``-day sums of demeaned returns, divided by ``h``.

    This is the time-domain value that ``horizon_risk_matrix(returns, {h: 1})``
    computes in the frequency domain.
    """

    data = np.asarray(returns, dtype=float)
    data = data - data.mean(axis=0)
    sums = sum(np.roll(data, -lag, axis=0) for lag in range(horizon))
    return sums.T @ sums / data.shape[0] / horizon


@dataclass(frozen=True)
class PreferencePortfolioConfig:
    """Settings of the preference portfolio problem.

    The problem is

        maximize    mu' x - turnover_penalty * ||x - x0||_1
        subject to  x' Sigma_psi x <= risk_target^2 / 252,
                    sum(|x|) <= gross_limit,  x >= 0 when long_only is set.

    ``x`` holds the exposures to the self-financing factor portfolios. Cash holds
    the rest of the capital and earns the risk-free rate. ``risk_target`` is an
    annualized volatility of the preference-weighted risk.
    """

    risk_target: float = 0.10
    gross_limit: float = 4.0
    long_only: bool = True
    turnover_penalty: float = 0.0


def equal_sharpe_returns(covariance: np.ndarray, annual_sharpe: float = 0.4) -> np.ndarray:
    """Return daily expected returns with one Sharpe ratio for every asset.

    With this prior, the solution of the preference problem without costs is the
    maximum-diversification portfolio under ``Sigma_psi``.
    """

    return annual_sharpe * np.sqrt(np.diag(covariance)) / np.sqrt(TRADING_DAYS)


def _risk_factor(matrix: np.ndarray) -> np.ndarray:
    """Return ``L`` with ``L' L`` equal to the PSD part of ``matrix``."""

    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    values = np.clip(values, 0.0, None)
    return (vectors * np.sqrt(values)).T


def preference_portfolio(
    risk_matrix: np.ndarray,
    expected_returns: np.ndarray,
    config: PreferencePortfolioConfig,
    current: np.ndarray | None = None,
) -> np.ndarray:
    """Solve the preference portfolio problem and return the exposures ``x``."""

    n_assets = risk_matrix.shape[0]
    if risk_matrix.shape != (n_assets, n_assets) or np.shape(expected_returns) != (n_assets,):
        raise ValueError("risk_matrix must be (n, n) and expected_returns must be (n,)")
    previous = np.zeros(n_assets) if current is None else np.asarray(current, dtype=float)
    weights = cp.Variable(n_assets)
    daily_target = config.risk_target / np.sqrt(TRADING_DAYS)
    constraints = [
        cp.norm2(_risk_factor(risk_matrix) @ weights) <= daily_target,
        cp.norm1(weights) <= config.gross_limit,
    ]
    if config.long_only:
        constraints.append(weights >= 0)
    objective = expected_returns @ weights - config.turnover_penalty * cp.norm1(weights - previous)
    problem = cp.Problem(cp.Maximize(objective), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or weights.value is None:
        raise RuntimeError(f"preference portfolio solve failed with status {problem.status}")
    return np.asarray(weights.value, dtype=float)


def scale_to_volatility(weights: np.ndarray, risk_matrix: np.ndarray, risk_target: float = 0.10) -> np.ndarray:
    """Scale fixed weights so that their annualized risk under ``risk_matrix`` is ``risk_target``."""

    variance = float(weights @ risk_matrix @ weights)
    if variance <= 0:
        raise ValueError("the weights must have positive risk")
    return weights * risk_target / np.sqrt(TRADING_DAYS * variance)
