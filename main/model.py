"""Estimate causal factor spectra and risk at selected holding horizons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from multihorizon_control.horizon_portfolio import frequency_covariances, horizon_risk_matrix
from multihorizon_control.var_process import VARProcess, fit_var

DEFAULT_BANDS = {
    "low": (64.0, float("inf")),
    "medium": (16.0, 64.0),
    "high": (2.0, 16.0),
}

CONTROL_BANDS = {
    "weekly": (2.0, 5.0),
    "monthly": (6.0, 21.0),
    "quarterly": (22.0, 63.0),
    "annual": (64.0, 252.0),
    "multi_year": (253.0, float("inf")),
}


@dataclass(frozen=True)
class SpectralRiskProfile:
    """Risk matrices estimated from one trailing sample."""

    factors: tuple[str, ...]
    horizons: tuple[int, ...]
    bands: tuple[str, ...]
    band_covariances: dict[str, np.ndarray]
    horizon_covariances: dict[int, np.ndarray]
    factor_mean: np.ndarray
    benchmark_mean: float


@dataclass(frozen=True)
class FactorVARProfile:
    """One causal VAR fit and its factor-only spectral risk matrices."""

    model: VARProcess
    factors: tuple[str, ...]
    band_covariances: dict[str, np.ndarray]
    factor_band_covariances: dict[str, np.ndarray]
    expected_return_path: np.ndarray


def estimate_var_profile(
    factors: pd.DataFrame,
    risk_free: pd.Series,
    *,
    lag_order: int,
    holding_period: int = 21,
    bands: dict[str, tuple[float, float]] = CONTROL_BANDS,
    spectral_points: int = 8192,
) -> FactorVARProfile:
    """Fit a VAR to RF and factor returns, then derive factor spectral risk.

    The model uses only the supplied history. RF is the first modeled series.
    The controller still selects weights only for the factor return series.
    """

    aligned_factors, aligned_rf = factors.align(risk_free, join="inner", axis=0)
    if aligned_factors.empty or "Mkt-RF" not in aligned_factors.columns:
        raise ValueError("factor history must include Mkt-RF and at least one observation")
    names = tuple(aligned_factors.columns)
    series_names = ("RF", *names)
    values = np.column_stack([aligned_rf.to_numpy(), aligned_factors.to_numpy()])
    model = None
    for candidate_order in range(lag_order, 0, -1):
        candidate = fit_var(values, candidate_order, names=series_names)
        if candidate.is_stable:
            model = candidate
            break
    if model is None:
        raise ValueError(f"no stable VAR order from 1 through {lag_order} fits the supplied history")
    full_band_covariances = model.band_covariances(
        bands, points=spectral_points, holding_period=holding_period
    )
    factor_band_covariances = {
        name: covariance[1:, 1:] for name, covariance in full_band_covariances.items()
    }
    expected_path = model.forecast_mean_path(values, holding_period)[:, 1:]
    return FactorVARProfile(
        model=model,
        factors=names,
        band_covariances=full_band_covariances,
        factor_band_covariances=factor_band_covariances,
        expected_return_path=expected_path,
    )


def estimate_risk_profile(
    factors: pd.DataFrame,
    risk_free: pd.Series,
    *,
    horizons: tuple[int, ...] = (1, 21, 63, 252),
    bands: dict[str, tuple[float, float]] = DEFAULT_BANDS,
    shrinkage: float = 0.0,
) -> SpectralRiskProfile:
    """Estimate RF-inclusive covariance using only the supplied trailing rows."""

    aligned_factors, aligned_rf = factors.align(risk_free, join="inner", axis=0)
    names = tuple(aligned_factors.columns)
    values = np.column_stack([aligned_rf.to_numpy(), aligned_factors.to_numpy()])
    omega, parts = frequency_covariances(values)
    periods = 2.0 * np.pi / omega
    band_covariances: dict[str, np.ndarray] = {}
    for name, (low_period, high_period) in bands.items():
        mask = (periods >= low_period) & (periods < high_period)
        band_covariances[name] = parts[mask].sum(axis=0)
    horizon_covariances = {
        horizon: horizon
        * horizon_risk_matrix(
            values,
            {horizon: 1.0},
            shrinkage=shrinkage,
            contributions=(omega, parts),
        )
        for horizon in horizons
    }
    return SpectralRiskProfile(
        factors=names,
        horizons=horizons,
        bands=tuple(bands),
        band_covariances=band_covariances,
        horizon_covariances=horizon_covariances,
        factor_mean=aligned_factors.mean().to_numpy(),
        benchmark_mean=float(aligned_factors["Mkt-RF"].mean()),
    )
