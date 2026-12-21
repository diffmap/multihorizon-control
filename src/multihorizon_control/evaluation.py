"""Metrics that compare controller outputs with synthetic targets."""

from __future__ import annotations

import numpy as np

from .spectral import FrequencyBand, make_period_bands, stacked_exposure
from .state_estimators import StateEstimator, horizon_mse


def exposure_error(weights: np.ndarray, betas: np.ndarray, target: np.ndarray) -> float:
    """Return the Euclidean error between exposure and target vectors."""

    return float(np.linalg.norm(stacked_exposure(weights, betas) - target))


def band_risk(weights: np.ndarray, asset_covariances: np.ndarray) -> np.ndarray:
    """Return one variance contribution for each frequency band."""

    weights = np.asarray(weights)
    return np.asarray([weights @ covariance @ weights for covariance in asset_covariances])


def _causal_band_filter(values: np.ndarray, period_days: tuple[float, float], taps: int = 65) -> np.ndarray:
    """Apply a causal windowed-sinc band-pass filter for diagnostics."""

    if taps < 3 or taps % 2 == 0:
        raise ValueError("taps must be an odd integer greater than two")
    series = np.asarray(values, dtype=float)
    low_period, high_period = period_days
    low_frequency = 1.0 / high_period
    high_frequency = 1.0 / low_period
    lags = np.arange(taps, dtype=float)
    center = (taps - 1) / 2.0
    centered = lags - center
    if high_frequency <= low_frequency:
        kernel = 2.0 * high_frequency * np.sinc(2.0 * high_frequency * centered)
    else:
        kernel = (
            2.0 * high_frequency * np.sinc(2.0 * high_frequency * centered)
            - 2.0 * low_frequency * np.sinc(2.0 * low_frequency * centered)
        )
    kernel *= np.hamming(taps)
    kernel /= np.sum(np.abs(kernel))
    return np.convolve(series, kernel, mode="full")[: series.size]


def realized_spectral_diagnostics(
    portfolio_returns: np.ndarray,
    *,
    window_length: int = 128,
    filter_taps: int = 65,
) -> dict[str, np.ndarray | float]:
    """Compare FFT band power with causal filtered-output energy."""

    values = np.asarray(portfolio_returns, dtype=float)
    if values.ndim != 1 or values.size < window_length:
        raise ValueError("portfolio_returns must contain at least one analysis window")
    bands = make_period_bands(window_length)
    windowed = values[-window_length:] - values[-window_length:].mean()
    dft = np.fft.fft(windowed)
    fft_power = []
    filtered_energy = []
    for band in bands:
        indices = set(band.indices)
        indices.update((-index) % window_length for index in band.indices if 2 * index != window_length)
        fft_power.append(float(np.abs(dft[sorted(indices)]) @ np.abs(dft[sorted(indices)]) / window_length**2))
        filtered = _causal_band_filter(values, band.period_days, filter_taps)
        warmup = min(filter_taps, max(1, filtered.size // 4))
        filtered_energy.append(float(np.mean(filtered[warmup:] ** 2)))
    fft_power = np.asarray(fft_power)
    filtered_energy = np.asarray(filtered_energy)
    return {
        "bands": np.asarray([band.name for band in bands]),
        "fft_power": fft_power,
        "fft_power_share": fft_power / max(float(fft_power.sum()), 1e-15),
        "filtered_energy": filtered_energy,
        "filtered_energy_share": filtered_energy / max(float(filtered_energy.sum()), 1e-15),
        "fft_filtered_shape_error": float(
            np.linalg.norm(
                fft_power / max(float(fft_power.sum()), 1e-15)
                - filtered_energy / max(float(filtered_energy.sum()), 1e-15)
            )
        ),
    }


def forecast_diagnostics(
    estimator: StateEstimator,
    observations: np.ndarray,
    *,
    start: int,
    horizon: int,
) -> dict[str, np.ndarray | float]:
    """Return forecast errors for every step in the MPC horizon."""

    mse = horizon_mse(estimator, observations, start, horizon)
    return {
        "mse_by_horizon": mse,
        "rmse_by_horizon": np.sqrt(mse),
        "mean_mse": float(mse.mean()),
        "terminal_mse": float(mse[-1]),
    }


def controller_diagnostics(result) -> dict[str, np.ndarray | float]:
    """Summarize planned and realized errors across the control horizon."""

    exposure = np.asarray(result.planned_exposure_errors)
    risk = np.asarray(result.planned_band_risk)
    return {
        "planned_exposure_error_by_horizon": exposure.mean(axis=0),
        "realized_post_trade_exposure_error": np.asarray(result.target_errors),
        "planned_band_risk_by_horizon": risk.mean(axis=0),
        "mean_planned_exposure_error": float(exposure.mean()),
        "terminal_planned_exposure_error": float(exposure[:, -1].mean()),
    }
