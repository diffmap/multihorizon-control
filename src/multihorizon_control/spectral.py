"""Frequency-domain factor estimates for the synthetic control demo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrequencyBand:
    """A positive-frequency band, expressed by DFT indices."""

    name: str
    indices: tuple[int, ...]
    period_days: tuple[float, float]


@dataclass(frozen=True)
class SpectralEstimate:
    """Band factor model estimates with shapes ``(bands, ...)``."""

    bands: tuple[FrequencyBand, ...]
    betas: np.ndarray
    factor_covariances: np.ndarray
    residual_covariances: np.ndarray
    asset_covariances: np.ndarray


@dataclass(frozen=True)
class SpectralForecast:
    """Spectral estimates for each MPC step, with shapes ``(horizon, bands, ...)``."""

    betas: np.ndarray  # (horizon, bands, factors, assets)
    asset_covariances: np.ndarray  # (horizon, bands, assets, assets)
    factor_covariances: np.ndarray  # (horizon, bands, factors, factors)
    residual_covariances: np.ndarray  # (horizon, bands, assets, assets)


def band_indices(
    window_length: int, period_days: tuple[float, float], *, include_long_period: bool
) -> tuple[int, ...]:
    """Return the positive DFT indices with a period in ``[short, long)``.

    The longest-period band sets ``include_long_period`` to include its upper
    period. This rule makes adjacent bands a partition of ``1..T // 2``.
    """

    short_period, long_period = period_days
    return tuple(
        k
        for k in range(1, window_length // 2 + 1)
        if short_period <= window_length / k < long_period
        or (include_long_period and window_length / k == long_period)
    )


def make_period_bands(window_length: int) -> tuple[FrequencyBand, ...]:
    """Create low, medium, and high bands for a daily synthetic process.

    The bands partition the positive DFT indices. No index is in two bands.
    """

    if window_length < 32:
        raise ValueError("window_length must be at least 32")
    periods = ((64.0, float(window_length)), (16.0, 64.0), (2.0, 16.0))
    names = ("low", "medium", "high")
    bands = []
    for name, (short_period, long_period) in zip(names, periods):
        indices = band_indices(
            window_length, (short_period, long_period), include_long_period=name == "low"
        )
        if not indices:
            raise ValueError(f"band {name!r} contains no DFT indices")
        bands.append(FrequencyBand(name, indices, (short_period, long_period)))
    return tuple(bands)


def _pair_indices(indices: tuple[int, ...], window_length: int) -> tuple[int, ...]:
    """Include conjugate frequencies for real-valued covariance estimates."""

    result = set(indices)
    result.update((-k) % window_length for k in indices if 2 * k != window_length)
    return tuple(sorted(result))


def _nearest_psd_stack(matrices: np.ndarray, eigenvalue_floor: float = 1e-10) -> np.ndarray:
    """Symmetrize each matrix in the last two dimensions and apply an eigenvalue floor.

    The function makes one batched ``eigh`` call for the full stack.
    """

    symmetric = (matrices + np.swapaxes(matrices, -1, -2)) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    return (eigenvectors * np.maximum(eigenvalues, eigenvalue_floor)[..., None, :]) @ np.swapaxes(eigenvectors, -1, -2)


def _nearest_psd(matrix: np.ndarray, eigenvalue_floor: float = 1e-10) -> np.ndarray:
    """Symmetrize a matrix and apply an eigenvalue floor."""

    return _nearest_psd_stack(matrix, eigenvalue_floor)


def _estimate_windows(
    asset_windows: np.ndarray,
    factor_windows: np.ndarray,
    bands: tuple[FrequencyBand, ...],
    ridge: float,
) -> SpectralEstimate:
    """Estimate the band factor model for a stack of windows at once.

    The inputs have the shapes ``(windows, T, assets)`` and ``(windows, T, factors)``.
    Every output array has a leading ``windows`` dimension. The method is the
    method of ``estimate_spectral_factor_model``, applied with batched FFT, einsum,
    solve, and eigh calls.
    """

    length = asset_windows.shape[1]
    asset_dft = np.fft.fft(asset_windows - asset_windows.mean(axis=1, keepdims=True), axis=1)
    factor_dft = np.fft.fft(factor_windows - factor_windows.mean(axis=1, keepdims=True), axis=1)
    n_factors = factor_windows.shape[2]
    betas, factor_covariances = [], []
    residual_covariances, asset_covariances = [], []
    for band in bands:
        indices = list(_pair_indices(band.indices, length))
        factor_band, asset_band = factor_dft[:, indices], asset_dft[:, indices]
        factor_cov = np.einsum("wti,wtj->wij", factor_band.conj(), factor_band).real / length**2
        factor_cov = _nearest_psd_stack(factor_cov)
        factor_asset_cov = np.einsum("wti,wtj->wij", factor_band.conj(), asset_band).real / length**2
        beta_factor_asset = np.linalg.solve(factor_cov + ridge * np.eye(n_factors), factor_asset_cov)
        residual_band = asset_band - factor_band @ beta_factor_asset
        residual_variance = np.einsum("wti,wti->wi", residual_band.conj(), residual_band).real / length**2
        residual_cov = np.maximum(residual_variance, ridge)[..., None] * np.eye(residual_variance.shape[-1])
        beta_asset_factor = np.swapaxes(beta_factor_asset, -1, -2)
        asset_cov = _nearest_psd_stack(beta_asset_factor @ factor_cov @ beta_factor_asset + residual_cov)
        betas.append(beta_factor_asset)
        factor_covariances.append(factor_cov)
        residual_covariances.append(residual_cov)
        asset_covariances.append(asset_cov)
    return SpectralEstimate(
        bands=bands,
        betas=np.stack(betas, axis=1),
        factor_covariances=np.stack(factor_covariances, axis=1),
        residual_covariances=np.stack(residual_covariances, axis=1),
        asset_covariances=np.stack(asset_covariances, axis=1),
    )


def _first(estimate: SpectralEstimate) -> SpectralEstimate:
    return SpectralEstimate(
        bands=estimate.bands,
        betas=estimate.betas[0],
        factor_covariances=estimate.factor_covariances[0],
        residual_covariances=estimate.residual_covariances[0],
        asset_covariances=estimate.asset_covariances[0],
    )


def estimate_spectral_factor_model(
    asset_returns: np.ndarray,
    factor_returns: np.ndarray,
    bands: tuple[FrequencyBand, ...],
    *,
    ridge: float = 1e-8,
) -> SpectralEstimate:
    """Estimate band betas and band covariance contributions.

    The estimator uses demeaned returns, excludes the DC component, and includes
    conjugate frequency pairs. The residual covariance is diagonal in phase one.
    """

    assets = np.asarray(asset_returns, dtype=float)
    factors = np.asarray(factor_returns, dtype=float)
    if assets.ndim != 2 or factors.ndim != 2 or assets.shape[0] != factors.shape[0]:
        raise ValueError("asset_returns and factor_returns must have equal two-dimensional samples")
    if assets.shape[0] < 32:
        raise ValueError("at least 32 observations are required")
    if any(index < 0 or index >= assets.shape[0] for band in bands for index in band.indices):
        raise ValueError("spectral band indices must fit the supplied sample window")
    return _first(_estimate_windows(assets[None], factors[None], bands, ridge))


def _trend_bands(bands: tuple[FrequencyBand, ...], trend_length: int) -> tuple[FrequencyBand, ...]:
    longest_period = max(band.period_days[1] for band in bands)
    trend_bands = tuple(
        FrequencyBand(
            band.name,
            band_indices(
                trend_length, band.period_days, include_long_period=band.period_days[1] == longest_period
            ),
            band.period_days,
        )
        for band in bands
    )
    if any(not band.indices for band in trend_bands):
        raise ValueError("trend_window does not support all configured spectral bands")
    return trend_bands


def _forecast_windows(
    asset_windows: np.ndarray,
    factor_windows: np.ndarray,
    bands: tuple[FrequencyBand, ...],
    horizon: int,
    trend_length: int,
) -> tuple[SpectralEstimate, SpectralForecast]:
    """Return the full-window estimates and the forecasts for a stack of windows.

    The forecast arrays have the shapes ``(windows, horizon, bands, ...)``.
    """

    trend_bands = _trend_bands(bands, trend_length)
    latest = _estimate_windows(asset_windows, factor_windows, bands, 1e-8)
    recent = _estimate_windows(asset_windows[:, -trend_length:], factor_windows[:, -trend_length:], trend_bands, 1e-8)
    previous = _estimate_windows(
        asset_windows[:, -2 * trend_length : -trend_length],
        factor_windows[:, -2 * trend_length : -trend_length],
        trend_bands,
        1e-8,
    )
    steps = np.arange(1, horizon + 1, dtype=float)

    def trend(field: str) -> np.ndarray:
        level = getattr(latest, field)
        slope = (getattr(recent, field) - getattr(previous, field)) / trend_length
        shape = (1, horizon) + (1,) * (level.ndim - 1)
        return level[:, None] + steps.reshape(shape) * slope[:, None]

    forecast = SpectralForecast(
        betas=trend("betas"),
        asset_covariances=_nearest_psd_stack(trend("asset_covariances")),
        factor_covariances=_nearest_psd_stack(trend("factor_covariances")),
        residual_covariances=_nearest_psd_stack(trend("residual_covariances")),
    )
    return latest, forecast


def _check_trend_length(trend_length: int, window_length: int) -> None:
    if trend_length < 32 or 2 * trend_length > window_length:
        raise ValueError("trend_window must lie between 32 and half the supplied sample length")


def forecast_spectral_path(
    asset_returns: np.ndarray,
    factor_returns: np.ndarray,
    bands: tuple[FrequencyBand, ...],
    horizon: int,
    *,
    trend_window: int | None = None,
) -> SpectralForecast:
    """Forecast spectral parameters with a causal trailing-window trend.

    The full window supplies the level. Two adjacent trailing windows of
    length ``L = trend_window`` supply the slope:

        slope = (estimate[-L:] - estimate[-2L:-L]) / L   per day,
        forecast[h] = estimate[full window] + h * slope.

    The two slope windows have equal length, so they use the same DFT grid.
    A comparison of windows with unequal length adds a bias, because the
    shorter window cannot resolve the longest periods of the low band.
    The level keeps the lag of the full-window centroid. The forecast applies
    this trend to the betas and to the asset, factor, and residual covariances.
    Covariance forecasts receive a PSD projection at every horizon step.
    """

    assets = np.asarray(asset_returns, dtype=float)
    factors = np.asarray(factor_returns, dtype=float)
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if assets.shape[0] != factors.shape[0] or assets.shape[0] < 64:
        raise ValueError("at least 64 aligned observations are required")
    trend_length = max(32, assets.shape[0] // 2) if trend_window is None else trend_window
    _check_trend_length(trend_length, assets.shape[0])
    _, forecast = _forecast_windows(assets[None], factors[None], bands, horizon, trend_length)
    return SpectralForecast(
        betas=forecast.betas[0],
        asset_covariances=forecast.asset_covariances[0],
        factor_covariances=forecast.factor_covariances[0],
        residual_covariances=forecast.residual_covariances[0],
    )


@dataclass(frozen=True)
class SpectralPath:
    """Full-window estimates and forecasts for consecutive decision times.

    The decision at time ``t`` uses the window ``[t - window_length, t)``. Every
    array has a leading axis over ``decision_times``.
    """

    decision_times: np.ndarray
    window_length: int
    trend_window: int
    horizon: int
    latest_betas: np.ndarray  # (dates, bands, factors, assets)
    forecast: SpectralForecast  # (dates, horizon, bands, ...)

    def forecast_at(self, index: int) -> SpectralForecast:
        return SpectralForecast(
            betas=self.forecast.betas[index],
            asset_covariances=self.forecast.asset_covariances[index],
            factor_covariances=self.forecast.factor_covariances[index],
            residual_covariances=self.forecast.residual_covariances[index],
        )


def forecast_spectral_paths(
    asset_returns: np.ndarray,
    factor_returns: np.ndarray,
    bands: tuple[FrequencyBand, ...],
    horizon: int,
    *,
    window_length: int,
    decision_times: np.ndarray,
    trend_window: int | None = None,
    chunk_size: int = 256,
) -> SpectralPath:
    """Compute the forecasts of ``forecast_spectral_path`` for many decision times.

    The forecasts depend only on the data, not on a controller, so all
    strategies of one experiment can share one ``SpectralPath``. The function
    processes ``chunk_size`` windows per batch to limit the memory use.
    """

    assets = np.asarray(asset_returns, dtype=float)
    factors = np.asarray(factor_returns, dtype=float)
    times = np.asarray(decision_times, dtype=int)
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if assets.shape[0] != factors.shape[0]:
        raise ValueError("asset_returns and factor_returns must have equal samples")
    if times.size == 0 or times.min() < window_length or times.max() > assets.shape[0]:
        raise ValueError("every decision time needs a full window inside the data")
    trend_length = max(32, window_length // 2) if trend_window is None else trend_window
    _check_trend_length(trend_length, window_length)
    asset_windows = np.lib.stride_tricks.sliding_window_view(assets, window_length, axis=0)
    factor_windows = np.lib.stride_tricks.sliding_window_view(factors, window_length, axis=0)
    betas, forecasts = [], []
    for start in range(0, times.size, chunk_size):
        rows = times[start : start + chunk_size] - window_length
        latest, forecast = _forecast_windows(
            np.swapaxes(asset_windows[rows], 1, 2),
            np.swapaxes(factor_windows[rows], 1, 2),
            bands,
            horizon,
            trend_length,
        )
        betas.append(latest.betas)
        forecasts.append(forecast)
    return SpectralPath(
        decision_times=times,
        window_length=window_length,
        trend_window=trend_length,
        horizon=horizon,
        latest_betas=np.concatenate(betas),
        forecast=SpectralForecast(
            **{
                field: np.concatenate([getattr(forecast, field) for forecast in forecasts])
                for field in ("betas", "asset_covariances", "factor_covariances", "residual_covariances")
            }
        ),
    )


def stacked_exposure(weights: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """Return ``[B_1.T @ w, ..., B_K.T @ w]``."""

    return np.concatenate([beta @ np.asarray(weights) for beta in np.asarray(betas)])
