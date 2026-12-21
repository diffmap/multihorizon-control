"""Small causal state estimators for synthetic return forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class StateEstimator(Protocol):
    """Protocol for one-step forecasts from a history matrix."""

    def forecast(self, history: np.ndarray) -> np.ndarray:
        """Return a one-step forecast for each series."""

    def forecast_path(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Return forecasts with shape ``(horizon, series)``."""


@dataclass(frozen=True)
class RollingMeanEstimator:
    """Forecast each series with its recent rolling mean."""

    window: int = 32

    def forecast(self, history: np.ndarray) -> np.ndarray:
        values = np.asarray(history, dtype=float)
        if values.shape[0] < self.window:
            raise ValueError("history is shorter than the estimator window")
        return values[-self.window :].mean(axis=0)

    def forecast_path(self, history: np.ndarray, horizon: int) -> np.ndarray:
        return np.repeat(self.forecast(history)[None, :], horizon, axis=0)


@dataclass(frozen=True)
class AR1Estimator:
    """Fit one demeaned AR(1) model per series by least squares."""

    ridge: float = 1e-8
    coefficient_limit: float = 0.995

    def forecast(self, history: np.ndarray) -> np.ndarray:
        return self.forecast_path(history, 1)[0]

    def forecast_path(self, history: np.ndarray, horizon: int) -> np.ndarray:
        values = np.asarray(history, dtype=float)
        if values.ndim != 2 or values.shape[0] < 3 or horizon < 1:
            raise ValueError("history must contain at least three observations")
        mean = values.mean(axis=0)
        centered = values - mean
        previous, current = centered[:-1], centered[1:]
        numerator = np.sum(previous * current, axis=0)
        denominator = np.sum(previous * previous, axis=0) + self.ridge
        phi = np.clip(numerator / denominator, -self.coefficient_limit, self.coefficient_limit)
        powers = np.arange(1, horizon + 1)[:, None]
        return mean + phi**powers * centered[-1]


@dataclass(frozen=True)
class KalmanLocalLevelEstimator:
    """Filter a local-level state with fixed process and observation noise."""

    process_variance: float = 1e-6
    observation_variance: float = 1e-5

    def forecast(self, history: np.ndarray) -> np.ndarray:
        return self.forecast_path(history, 1)[0]

    def forecast_path(self, history: np.ndarray, horizon: int) -> np.ndarray:
        values = np.asarray(history, dtype=float)
        if values.ndim != 2 or values.shape[0] < 2:
            raise ValueError("history must contain at least two observations")
        if horizon < 1 or self.process_variance < 0 or self.observation_variance <= 0:
            raise ValueError("Kalman variances have invalid values")
        state = values[0].copy()
        variance = np.full(values.shape[1], self.observation_variance)
        for observation in values:
            predicted_variance = variance + self.process_variance
            gain = predicted_variance / (predicted_variance + self.observation_variance)
            state = state + gain * (observation - state)
            variance = (1.0 - gain) * predicted_variance
        return np.repeat(state[None, :], horizon, axis=0)


def forecast_path(estimator: StateEstimator, history: np.ndarray, horizon: int) -> np.ndarray:
    """Call a multi-step estimator and validate its output shape."""

    path = np.asarray(estimator.forecast_path(history, horizon), dtype=float)
    if path.ndim != 2 or path.shape[0] != horizon or not np.all(np.isfinite(path)):
        raise ValueError("forecast_path must return finite shape (horizon, series)")
    return path


def one_step_mse(estimator: StateEstimator, observations: np.ndarray, start: int) -> float:
    """Evaluate causal one-step mean squared forecast error."""

    values = np.asarray(observations, dtype=float)
    errors = []
    for index in range(start, values.shape[0]):
        prediction = estimator.forecast(values[:index])
        errors.append(np.mean((prediction - values[index]) ** 2))
    return float(np.mean(errors))


def horizon_mse(estimator: StateEstimator, observations: np.ndarray, start: int, horizon: int) -> np.ndarray:
    """Return one MSE value for each forecast horizon."""

    values = np.asarray(observations, dtype=float)
    if start < 1 or horizon < 1 or start + horizon >= values.shape[0]:
        raise ValueError("start and horizon do not fit observations")
    errors = []
    for origin in range(start, values.shape[0] - horizon + 1):
        prediction = forecast_path(estimator, values[:origin], horizon)
        errors.append((prediction - values[origin : origin + horizon]) ** 2)
    return np.mean(np.asarray(errors), axis=(0, 2))
