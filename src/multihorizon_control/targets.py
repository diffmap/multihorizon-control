"""Reference generators for frequency-specific factor exposure targets."""

from __future__ import annotations

import numpy as np


def adaptive_target_path(
    base_target: np.ndarray,
    covariance_path: np.ndarray,
    risk_budget: np.ndarray,
    *,
    minimum_scale: float = 0.35,
    maximum_scale: float = 1.50,
) -> np.ndarray:
    """Scale band targets to track a forecast band-risk budget.

    The target scale is proportional to the square root of budget divided by
    forecast covariance trace. The factor-frequency shape stays unchanged.
    """

    target = np.asarray(base_target, dtype=float)
    covariances = np.asarray(covariance_path, dtype=float)
    budgets = np.asarray(risk_budget, dtype=float)
    if covariances.ndim != 4:
        raise ValueError("covariance_path must have shape (horizon, bands, assets, assets)")
    horizon, bands = covariances.shape[:2]
    if target.ndim != 1 or target.size % bands != 0:
        raise ValueError("base_target must contain one vector for each frequency band")
    if budgets.shape != (bands,) or np.any(budgets <= 0):
        raise ValueError("risk_budget must contain one positive value per frequency band")
    band_target = target.reshape(bands, -1)
    traces = np.maximum(np.trace(covariances, axis1=2, axis2=3), 1e-15)
    scales = np.sqrt(budgets[None, :] / traces)
    scales = np.clip(scales, minimum_scale, maximum_scale)
    return (scales[:, :, None] * band_target[None, :, :]).reshape(horizon, -1)
