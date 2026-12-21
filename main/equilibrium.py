"""Choose a portfolio reference from horizon preferences and a fixed benchmark."""

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass(frozen=True)
class EquilibriumConfig:
    """Use daily mean returns and variance per trading day."""

    risk_weights: tuple[tuple[int, float], ...] = ((63, 1.0), (252, 2.0), (756, 4.0))
    anchor: float = 0.002
    smoothing: float = 0.2
    max_motion: float = 0.05

    def __post_init__(self):
        if not np.isfinite(self.anchor) or self.anchor <= 0 or not 0 < self.smoothing <= 1:
            raise ValueError("use a positive anchor and smoothing in (0, 1]")
        if not np.isfinite(self.max_motion) or self.max_motion <= 0:
            raise ValueError("max_motion must be positive and finite")
        if not self.risk_weights or len(dict(self.risk_weights)) != len(self.risk_weights):
            raise ValueError("specify distinct risk horizons")
        for days, weight in self.risk_weights:
            if not isinstance(days, int) or days <= 0 or not np.isfinite(weight) or weight < 0:
                raise ValueError("use positive integer horizons and nonnegative finite weights")

    def target(self, mean, covariances, benchmark, budget):
        """Return the unique constrained optimum, including the RF cross term."""

        n = len(benchmark)
        q = sum(weight * np.asarray(covariances[t]) / t for t, weight in self.risk_weights)
        if q.shape != (n + 1, n + 1) or not np.isfinite(q).all() or not np.allclose(q, q.T):
            raise ValueError("expected a symmetric joint covariance with RF first")
        if np.linalg.eigvalsh(q).min() < -1e-12:
            raise ValueError("the weighted covariance must be positive semidefinite")
        h = q[1:, 1:] + self.anchor * np.eye(n)
        rhs = np.asarray(mean) + self.anchor * np.asarray(benchmark) - q[1:, 0]
        optimum = np.linalg.solve(h, rhs)
        if np.min(optimum) >= 0 and optimum.sum() <= budget:
            return optimum
        x = cp.Variable(n)
        problem = cp.Problem(cp.Minimize(cp.quad_form(x - optimum, h / self.anchor)),
                             [x >= 0, cp.sum(x) <= budget])
        problem.solve(solver=cp.CLARABEL)
        if problem.status != cp.OPTIMAL or x.value is None or not np.isfinite(x.value).all():
            raise RuntimeError("equilibrium projection failed")
        result = np.maximum(x.value, 0)
        if result.sum() > budget:
            result *= budget / result.sum()
        return result

    def advance(self, reference, target):
        """Smooth the reference and cap its Euclidean movement."""

        delta = target - reference
        length = np.linalg.norm(delta)
        fraction = min(self.smoothing, self.max_motion / length) if length else 0.0
        return (1 - fraction) * reference + fraction * target
