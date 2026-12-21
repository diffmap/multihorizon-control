"""Fit a causal VAR and derive forecasts, scenarios, and factor spectra."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class VARMarkovState:
    """The companion state, ordered from the newest return to the oldest lag."""

    lagged_returns: np.ndarray

    def __post_init__(self) -> None:
        """Require a finite matrix ordered from the newest return to the oldest lag."""

        values = np.asarray(self.lagged_returns, dtype=float)
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
            raise ValueError("lagged_returns must be a nonempty two-dimensional array")
        if not np.all(np.isfinite(values)):
            raise ValueError("lagged_returns must contain only finite values")
        object.__setattr__(self, "lagged_returns", values.copy())

    @classmethod
    def from_history(cls, history: np.ndarray, lag_order: int) -> VARMarkovState:
        """Extract the VAR lag state from a return history."""

        values = np.asarray(history, dtype=float)
        if values.ndim != 2 or lag_order < 1 or values.shape[0] < lag_order:
            raise ValueError("history must contain at least lag_order return rows")
        if not np.all(np.isfinite(values)):
            raise ValueError("history must contain only finite values")
        return cls(values[-lag_order:][::-1])

    def advance(self, observed_returns: np.ndarray) -> VARMarkovState:
        """Advance the lag state with observed joint return rows."""

        rows = np.asarray(observed_returns, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != self.lagged_returns.shape[1]:
            raise ValueError("observed_returns must match the VAR series count")
        if not np.all(np.isfinite(rows)):
            raise ValueError("observed_returns must contain only finite values")
        chronological = np.vstack([self.lagged_returns[::-1], rows])
        newest_first = chronological[-self.lagged_returns.shape[0] :][::-1]
        return VARMarkovState(newest_first)


@dataclass(frozen=True)
class VARProcess:
    """A fitted VAR(p) for daily factor and cash returns.

    ``coefficients[j]`` multiplies the return vector at lag ``j + 1``.
    The residual rows remain joint vectors so scenario sampling preserves
    same-day dependence between the modeled series.
    """

    names: tuple[str, ...]
    intercept: np.ndarray
    coefficients: np.ndarray
    residuals: np.ndarray
    innovation_covariance: np.ndarray
    companion_matrix: np.ndarray
    observation_count: int

    @property
    def lag_order(self) -> int:
        """Return the number of daily lags in the model."""

        return int(self.coefficients.shape[0])

    @property
    def series_count(self) -> int:
        """Return the number of modeled return series."""

        return int(self.intercept.size)

    @property
    def spectral_radius(self) -> float:
        """Return the largest absolute eigenvalue of the companion matrix."""

        return float(np.max(np.abs(np.linalg.eigvals(self.companion_matrix))))

    @property
    def is_stable(self) -> bool:
        """Return whether the fitted transition is stationary."""

        return self.spectral_radius < 1.0

    @property
    def unconditional_mean(self) -> np.ndarray:
        """Return the stationary mean implied by the VAR coefficients."""

        if not self.is_stable:
            raise ValueError("the fitted VAR is unstable and has no stationary mean")
        transition_sum = self.coefficients.sum(axis=0)
        return np.linalg.solve(np.eye(self.series_count) - transition_sum, self.intercept)

    def forecast_mean_path(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Forecast conditional mean returns by recursively applying the VAR."""

        values = _validate_history(history, self.series_count, self.lag_order)
        if horizon < 1:
            raise ValueError("horizon must be positive")
        if not self.is_stable:
            raise ValueError("the fitted VAR is unstable and cannot produce a stationary forecast")
        recent = [row.copy() for row in values[-self.lag_order :][::-1]]
        forecasts = np.empty((horizon, self.series_count), dtype=float)
        for step in range(horizon):
            value = self.intercept.copy()
            for lag, coefficient in enumerate(self.coefficients):
                value += coefficient @ recent[lag]
            forecasts[step] = value
            recent = [value, *recent[:-1]]
        return forecasts

    def simulate_paths(
        self,
        history: np.ndarray,
        horizon: int,
        *,
        scenario_count: int,
        seed: int,
        condition_on_state: bool = True,
    ) -> np.ndarray:
        """Simulate paths with recursive VAR means and joint residual draws.

        The bootstrap samples one complete residual vector per simulated day.
        It preserves cross-series shocks and their empirical marginal tails.
        It assumes that fitted residuals have no serial dependence.
        Set ``condition_on_state`` to false to start at the stationary mean.
        """

        state = VARMarkovState.from_history(history, self.lag_order)
        return self.simulate_paths_from_state(
            state,
            horizon,
            scenario_count=scenario_count,
            seed=seed,
            condition_on_state=condition_on_state,
        )

    def simulate_paths_from_state(
        self,
        state: VARMarkovState,
        horizon: int,
        *,
        scenario_count: int,
        seed: int,
        condition_on_state: bool = True,
    ) -> np.ndarray:
        """Simulate paths from an explicit VAR companion state."""

        companion_state = np.asarray(state.lagged_returns, dtype=float)
        if companion_state.shape != (self.lag_order, self.series_count):
            raise ValueError("VARMarkovState dimensions do not match the fitted model")
        if horizon < 1 or scenario_count < 1:
            raise ValueError("horizon and scenario_count must be positive")
        if not self.is_stable:
            raise ValueError("the fitted VAR is unstable and cannot generate stationary scenarios")

        rng = np.random.default_rng(seed)
        residuals = self.residuals - self.residuals.mean(axis=0, keepdims=True)
        draws = rng.integers(0, residuals.shape[0], size=(scenario_count, horizon))
        shocks = residuals[draws]
        if condition_on_state:
            initial_lags = companion_state[::-1]
        else:
            initial_lags = np.repeat(self.unconditional_mean[None, :], self.lag_order, axis=0)
        recent = np.repeat(initial_lags[None, :, :], scenario_count, axis=0)
        paths = np.empty((scenario_count, horizon, self.series_count), dtype=float)

        for step in range(horizon):
            predicted = np.broadcast_to(self.intercept, (scenario_count, self.series_count)).copy()
            for lag, coefficient in enumerate(self.coefficients):
                predicted += recent[:, -(lag + 1), :] @ coefficient.T
            next_value = predicted + shocks[:, step, :]
            paths[:, step, :] = next_value
            recent = np.concatenate([recent[:, 1:, :], next_value[:, None, :]], axis=1)
        return paths

    def spectral_density(self, angular_frequencies: np.ndarray) -> np.ndarray:
        """Return the Hermitian VAR spectral matrix at each frequency.

        Frequencies use radians per trading day and lie in ``[-pi, pi]``.
        The final two dimensions of the result are ``(series, series)``.
        """

        omega = np.asarray(angular_frequencies, dtype=float)
        if omega.ndim != 1 or not np.all(np.isfinite(omega)):
            raise ValueError("angular_frequencies must be a finite vector")
        if np.any(np.abs(omega) > np.pi + 1e-12):
            raise ValueError("angular frequencies must lie in [-pi, pi]")
        if not self.is_stable:
            raise ValueError("the fitted VAR is unstable and has no stationary spectrum")

        transfer = self.transfer_function(omega)
        spectrum = (
            transfer
            @ self.innovation_covariance[None, :, :]
            @ np.swapaxes(transfer.conj(), 1, 2)
            / (2.0 * np.pi)
        )
        return spectrum

    def transfer_function(self, angular_frequencies: np.ndarray) -> np.ndarray:
        """Return the VAR transfer matrix at each angular frequency."""

        omega = np.asarray(angular_frequencies, dtype=float)
        if omega.ndim != 1 or not np.all(np.isfinite(omega)):
            raise ValueError("angular_frequencies must be a finite vector")
        if np.any(np.abs(omega) > np.pi + 1e-12):
            raise ValueError("angular frequencies must lie in [-pi, pi]")
        if not self.is_stable:
            raise ValueError("the fitted VAR is unstable and has no stationary transfer function")
        identity = np.eye(self.series_count, dtype=complex)
        polynomial = np.repeat(identity[None, :, :], omega.size, axis=0)
        for lag, coefficient in enumerate(self.coefficients, start=1):
            polynomial -= np.exp(-1j * omega * lag)[:, None, None] * coefficient[None, :, :]
        # Solve A(ω)H(ω)=I directly to avoid forming an explicit inverse.
        identity_batch = np.broadcast_to(identity, polynomial.shape)
        return np.linalg.solve(polynomial, identity_batch)

    def band_covariances(
        self,
        bands: Mapping[str, tuple[float, float]],
        *,
        points: int = 8192,
        holding_period: int = 1,
    ) -> dict[str, np.ndarray]:
        """Integrate factor covariance over period bands for a holding block.

        Band bounds are inclusive integer trading-day periods. The upper bound
        can be ``float("inf")`` for the slowest band. The cumulative-return
        filter converts the daily spectrum into covariance for ``holding_period``
        consecutive daily returns.
        """

        if points < 16 or holding_period < 1:
            raise ValueError("points must be at least 16 and holding_period must be positive")
        if not bands:
            raise ValueError("at least one frequency band is required")

        omega = 2.0 * np.pi * np.fft.fftfreq(points)
        frequencies = np.abs(np.fft.fftfreq(points))
        periods = np.full(points, np.inf, dtype=float)
        nonzero = frequencies > 0.0
        periods[nonzero] = 1.0 / frequencies[nonzero]
        rounded_periods = np.floor(periods + 0.5)
        spectrum = self.spectral_density(omega)
        aggregation = np.sum(
            np.exp(-1j * omega[:, None] * np.arange(holding_period)[None, :]), axis=1
        )
        aggregation_power = np.abs(aggregation) ** 2
        increment = 2.0 * np.pi / points

        result: dict[str, np.ndarray] = {}
        for name, bounds in bands.items():
            if len(bounds) != 2:
                raise ValueError(f"band {name!r} must have two period bounds")
            shortest, longest = bounds
            if shortest < 2 or longest < shortest:
                raise ValueError(f"band {name!r} has invalid period bounds")
            mask = (rounded_periods >= shortest) & (rounded_periods <= longest)
            if not np.any(mask):
                raise ValueError(f"band {name!r} contains no frequencies on this grid")
            integrated = np.sum(
                spectrum[mask] * aggregation_power[mask, None, None], axis=0
            ) * increment
            covariance = np.real(0.5 * (integrated + integrated.conj().T))
            result[name] = covariance
        return result


def fit_var(
    history: np.ndarray,
    lag_order: int,
    *,
    names: tuple[str, ...] | None = None,
) -> VARProcess:
    """Fit an unrestricted VAR(p) by ordinary least squares."""

    values = np.asarray(history, dtype=float)
    if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] < 1:
        raise ValueError("history must be a two-dimensional return matrix")
    if not np.all(np.isfinite(values)):
        raise ValueError("history must contain only finite values")
    if lag_order < 1 or lag_order >= values.shape[0]:
        raise ValueError("lag_order must be positive and smaller than the history")
    count = values.shape[1]
    if names is None:
        labels = tuple(f"series_{index}" for index in range(count))
    else:
        labels = tuple(names)
        if len(labels) != count or len(set(labels)) != count:
            raise ValueError("names must contain one unique label per series")

    response = values[lag_order:]
    lag_columns = [values[lag_order - lag : values.shape[0] - lag] for lag in range(1, lag_order + 1)]
    design = np.column_stack([np.ones(response.shape[0]), *lag_columns])
    if design.shape[0] <= design.shape[1]:
        raise ValueError("history does not provide more rows than VAR parameters")
    solution, _, _, _ = np.linalg.lstsq(design, response, rcond=None)
    intercept = solution[0]
    coefficients = np.stack(
        [solution[1 + lag * count : 1 + (lag + 1) * count].T for lag in range(lag_order)],
        axis=0,
    )
    residuals = response - design @ solution
    covariance = residuals.T @ residuals / residuals.shape[0]
    covariance = 0.5 * (covariance + covariance.T)

    companion = np.zeros((count * lag_order, count * lag_order), dtype=float)
    companion[:count, :] = np.concatenate(coefficients, axis=1)
    if lag_order > 1:
        companion[count:, :-count] = np.eye(count * (lag_order - 1))
    return VARProcess(
        names=labels,
        intercept=np.asarray(intercept, dtype=float),
        coefficients=coefficients,
        residuals=residuals,
        innovation_covariance=covariance,
        companion_matrix=companion,
        observation_count=values.shape[0],
    )


def _validate_history(history: np.ndarray, series_count: int, lag_order: int) -> np.ndarray:
    """Validate a return history before forecasting or simulation."""

    values = np.asarray(history, dtype=float)
    if values.ndim != 2 or values.shape[1] != series_count or values.shape[0] < lag_order:
        raise ValueError("history must contain at least lag_order rows for every modeled series")
    if not np.all(np.isfinite(values)):
        raise ValueError("history must contain only finite values")
    return values
