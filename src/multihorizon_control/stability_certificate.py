"""Construct and check a certificate for a convex hull of daily VAR models."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cvxpy as cp
import numpy as np

from multihorizon_control.var_process import VARProcess


@dataclass(frozen=True)
class StabilityCertificate:
    """A common quadratic certificate with an explicit bounded innovation assumption."""

    matrix: np.ndarray
    daily_contraction: float
    innovation_radius: float
    affine_input_bound: float
    state_radius: float
    block_return_deviation_bound: float
    block_length: int
    target: float
    benchmark_market_weight: float
    maximum_total_factor_weight: float
    transaction_cost_bps: float

    def save(self, path: str | Path) -> None:
        """Save the certificate and its scope as JSON."""

        payload = asdict(self)
        payload["matrix"] = self.matrix.tolist()
        payload["scope"] = "Convex hull of supplied VAR vertices; bounded innovations; feasible actions."
        payload["market_guarantee"] = False
        Path(path).write_text(json.dumps(payload, indent=2))

    def check_model(self, model: VARProcess) -> None:
        """Reject a model outside the certified contraction and affine input bounds."""

        transition = model.companion_matrix
        if transition.shape != self.matrix.shape:
            raise ValueError("VAR dimensions differ from the certificate")
        residual = self.daily_contraction**2 * self.matrix - transition.T @ self.matrix @ transition
        if np.linalg.eigvalsh(residual).min() < -1e-8:
            raise ValueError("VAR violates the certified common quadratic contraction")
        intercept = np.zeros(transition.shape[0])
        intercept[:model.series_count] = model.intercept
        shock_gain = np.sqrt(np.linalg.eigvalsh(self.matrix[:model.series_count, :model.series_count]).max())
        bound = np.sqrt(intercept @ self.matrix @ intercept) + shock_gain * self.innovation_radius
        if bound > self.affine_input_bound + 1e-10:
            raise ValueError("VAR violates the certified affine input bound")

    def check_observations(self, model: VARProcess, lags: np.ndarray, rows: np.ndarray) -> None:
        """Check each realized innovation and companion state against the operating envelope."""

        self.check_model(model)
        recent = np.asarray(lags, dtype=float).copy()
        for row in np.asarray(rows, dtype=float):
            state = recent.reshape(-1)
            predicted = model.intercept + model.companion_matrix[:model.series_count] @ state
            if np.linalg.norm(row - predicted) > self.innovation_radius + 1e-10:
                raise ValueError("realized innovation exceeds the certified radius")
            recent = np.vstack([row, recent[:-1]])
            state = recent.reshape(-1)
            if np.sqrt(state @ self.matrix @ state) > self.state_radius + 1e-8:
                raise ValueError("realized VAR state exceeds the certified envelope")


def build_certificate(
    models: list[VARProcess],
    *,
    innovation_radius: float,
    initial_companion_state: np.ndarray,
    daily_contraction: float = 0.999,
    block_length: int = 21,
    target: float = 0.0,
    benchmark_market_weight: float = 0.60,
    maximum_total_factor_weight: float = 1.0,
    transaction_cost_bps: float = 10.0,
) -> StabilityCertificate:
    """Certify the convex hull of supplied models under a specified innovation radius.

    The radius is an external assumption. Historical residuals do not establish its validity.
    The return bound covers all weights in the nonnegative exposure simplex.
    """

    if not models or not 0.0 < daily_contraction < 1.0:
        raise ValueError("supply VAR vertices and a contraction strictly between zero and one")
    if not np.isfinite(innovation_radius) or innovation_radius < 0.0:
        raise ValueError("innovation_radius must be finite and nonnegative")
    if block_length < 1 or int(block_length) != block_length or not np.isfinite(target):
        raise ValueError("block length and target are invalid")
    if not 0.0 <= benchmark_market_weight <= 1.0 or not 0.0 <= maximum_total_factor_weight <= 1.0:
        raise ValueError("exposure limits must lie in [0, 1]")
    if not 0.0 <= transaction_cost_bps < 10000.0:
        raise ValueError("transaction costs must leave positive wealth")
    size = models[0].companion_matrix.shape[0]
    count = models[0].series_count
    if any(m.names != models[0].names or m.companion_matrix.shape != (size, size) for m in models):
        raise ValueError("all VAR vertices must use the same series and lag dimensions")
    initial = np.asarray(initial_companion_state, dtype=float)
    if initial.shape != (size,) or not np.all(np.isfinite(initial)):
        raise ValueError("initial_companion_state must be a finite companion vector")
    matrix = cp.Variable((size, size), symmetric=True)
    constraints = [matrix >> np.eye(size)]
    for model in models:
        transition = model.companion_matrix
        constraints.append(daily_contraction**2 * matrix - transition.T @ matrix @ transition >> 0)
    problem = cp.Problem(cp.Minimize(cp.trace(matrix)), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL or matrix.value is None:
        raise RuntimeError("no common quadratic certificate found for the supplied VAR hull")
    numeric = np.asarray(matrix.value)
    numeric = (numeric + numeric.T) / 2.0
    if np.linalg.eigvalsh(numeric).min() <= 0.0:
        raise RuntimeError("certificate matrix is not positive definite")
    shock_gain = np.sqrt(np.linalg.eigvalsh(numeric[:count, :count]).max())
    intercept_bounds = []
    for model in models:
        intercept = np.zeros(size)
        intercept[:count] = model.intercept
        intercept_bounds.append(np.sqrt(intercept @ numeric @ intercept))
    affine = max(intercept_bounds) + shock_gain * innovation_radius
    radius = max(float(np.sqrt(initial @ numeric @ initial)), affine / (1.0 - daily_contraction))
    coordinate_bounds = radius * np.sqrt(np.diag(np.linalg.inv(numeric))[:count])
    portfolio_amplitude = coordinate_bounds[0] + maximum_total_factor_weight * coordinate_bounds[1:].max()
    benchmark_amplitude = coordinate_bounds[0] + benchmark_market_weight * coordinate_bounds[1]
    if max(portfolio_amplitude, benchmark_amplitude) >= 1.0:
        raise ValueError("certified envelope permits nonpositive gross returns; no log-return bound exists")
    lower = block_length * (np.log1p(-portfolio_amplitude) - np.log1p(benchmark_amplitude))
    lower += np.log1p(-transaction_cost_bps / 10000.0)
    upper = block_length * (np.log1p(portfolio_amplitude) - np.log1p(-benchmark_amplitude))
    deviation = max(abs(lower - target), abs(upper - target))
    certificate = StabilityCertificate(numeric, daily_contraction, innovation_radius, affine, radius,
                                       float(deviation), block_length, target, benchmark_market_weight,
                                       maximum_total_factor_weight, transaction_cost_bps)
    for model in models:
        certificate.check_model(model)
    return certificate
