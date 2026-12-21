"""Model of the generating processes of the factor assets.

The model has two parts.

1. A volatility state. Each asset has a GARCH(1,1) conditional variance with
   variance targeting. The model standardizes each return by its conditional
   volatility.
2. A mode spectrum of the standardized returns. The autocovariance is a sum of
   exponential modes:

       Gamma(l) = delta(l) R + sum_m phi_m^|l| P_m + delta(|l| - 1) M.

   Each mode m has a fixed AR(1) coefficient phi_m from a half-life. The
   matrices R, P_m and M are symmetric. The fit requires a positive
   semidefinite spectral density at every frequency of a grid, so that each
   matrix P_m can be indefinite. A negative direction in P_m describes mean
   reversion at the time scale of mode m.

The h-day covariance forecast combines the two parts:

    Var_t(sum_{k=1}^h r_{t+k}) = sum_{k,l} diag(s_k) Gamma(k - l) diag(s_l),

where s_k is the GARCH volatility forecast for day t + k. The model has no
lead-lag structure, because Gamma(l) is symmetric.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

DEFAULT_HALF_LIVES = (1.0, 5.0, 21.0, 63.0, 252.0)
MAX_PERSISTENCE = 0.9995


@dataclass(frozen=True)
class GarchParameters:
    """GARCH(1,1) parameters for each asset, with variance targeting."""

    alpha: np.ndarray
    beta: np.ndarray
    long_run_variance: np.ndarray

    @property
    def persistence(self) -> np.ndarray:
        return self.alpha + self.beta


def garch_variances(returns: np.ndarray, params: GarchParameters) -> np.ndarray:
    """Return the conditional variances for the rows of ``returns`` and one more day.

    Row t of the result is the variance of ``returns[t]`` given the rows before t.
    The last row is the forecast for the day after the sample. The recursion
    starts at the long-run variance.
    """

    returns = np.atleast_2d(np.asarray(returns, dtype=float))
    if returns.ndim != 2:
        raise ValueError("returns must have shape (time, assets)")
    alpha, beta, long_run = params.alpha, params.beta, params.long_run_variance
    omega = long_run * (1.0 - alpha - beta)
    variances = np.empty((returns.shape[0] + 1, returns.shape[1]))
    for asset in range(returns.shape[1]):
        drive = np.concatenate([[long_run[asset]], omega[asset] + alpha[asset] * returns[:, asset] ** 2])
        variances[:, asset] = lfilter([1.0], [1.0, -beta[asset]], drive)
    return variances


def _negative_log_likelihood(theta: np.ndarray, values: np.ndarray, long_run: float) -> float:
    alpha, beta = theta
    if alpha < 0.0 or beta < 0.0 or alpha + beta >= MAX_PERSISTENCE:
        return 1e12
    params = GarchParameters(np.array([alpha]), np.array([beta]), np.array([long_run]))
    variance = garch_variances(values[:, None], params)[:-1, 0]
    return 0.5 * float(np.sum(np.log(variance) + values**2 / variance))


def fit_garch(returns: np.ndarray) -> GarchParameters:
    """Fit a GARCH(1,1) model with variance targeting to each column.

    The long-run variance is the sample second moment. The fit maximizes the
    Gaussian likelihood over alpha and beta with the Nelder-Mead method.
    """

    returns = np.asarray(returns, dtype=float)
    long_run = np.mean(returns**2, axis=0)
    alphas, betas = [], []
    for asset in range(returns.shape[1]):
        result = minimize(
            _negative_log_likelihood,
            x0=np.array([0.08, 0.90]),
            args=(returns[:, asset], long_run[asset]),
            method="Nelder-Mead",
            options={"xatol": 1e-5, "fatol": 1e-3, "maxiter": 400},
        )
        alphas.append(result.x[0])
        betas.append(result.x[1])
    return GarchParameters(np.array(alphas), np.array(betas), long_run)


def garch_volatility_path(next_variance: np.ndarray, params: GarchParameters, horizon: int) -> np.ndarray:
    """Return the volatility forecasts s_k for the days k = 1, ..., horizon.

    The variance forecast reverts to the long-run variance at the rate
    alpha + beta: sigma2_k = vbar + p^(k - 1) (sigma2_1 - vbar).
    """

    steps = np.arange(horizon)[:, None]
    long_run = params.long_run_variance[None, :]
    variance = long_run + params.persistence[None, :] ** steps * (np.asarray(next_variance)[None, :] - long_run)
    return np.sqrt(np.maximum(variance, 0.0))


def half_life_coefficients(half_lives: tuple[float, ...]) -> np.ndarray:
    """Return the AR(1) coefficient 0.5^(1/half-life) for each half-life in days."""

    half_lives = np.asarray(half_lives, dtype=float)
    if np.any(half_lives <= 0.0):
        raise ValueError("half-lives must be positive")
    return 0.5 ** (1.0 / half_lives)


@dataclass(frozen=True)
class ModeSpectrum:
    """A symmetric autocovariance that is a sum of exponential modes."""

    coefficients: np.ndarray
    white: np.ndarray
    modes: np.ndarray
    lag_one: np.ndarray

    def autocovariance(self, lags: np.ndarray) -> np.ndarray:
        """Return Gamma(l) with shape (len(lags), assets, assets)."""

        lags = np.abs(np.asarray(lags, dtype=int))
        decay = self.coefficients[None, :] ** lags[:, None]
        values = np.einsum("lm,mij->lij", decay, self.modes)
        values[lags == 0] += self.white
        values[lags == 1] += self.lag_one
        return values

    def spectrum(self, omega: np.ndarray) -> np.ndarray:
        """Return the spectral density S(w) = sum_l Gamma(l) exp(-i w l) on ``omega``."""

        return self.white[None] + np.einsum("wm,mij->wij", _mode_shapes(omega, self.coefficients), self.modes) + (
            2.0 * np.cos(np.asarray(omega))[:, None, None] * self.lag_one[None]
        )


def _mode_shapes(omega: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    cosine = np.cos(np.asarray(omega, dtype=float))[:, None]
    phi = coefficients[None, :]
    return (1.0 - phi**2) / (1.0 - 2.0 * phi * cosine + phi**2)


def sample_autocovariance(values: np.ndarray, max_lag: int) -> np.ndarray:
    """Return the biased sample autocovariance Cov(x_{t+l}, x_t) for l = 0, ..., max_lag.

    The divisor is the sample length for every lag. The result has shape
    (max_lag + 1, assets, assets).
    """

    centered = np.asarray(values, dtype=float) - np.mean(values, axis=0)
    length = centered.shape[0]
    if max_lag >= length:
        raise ValueError("max_lag must be smaller than the sample length")
    size = 1 << int(np.ceil(np.log2(2 * length)))
    transform = np.fft.rfft(centered, n=size, axis=0)
    cross = np.fft.irfft(transform[:, :, None] * np.conj(transform[:, None, :]), n=size, axis=0)
    return cross[: max_lag + 1] / length


def frequency_grid(count: int = 160, shortest_period: float = 2.0, longest_period: float = 20_000.0) -> np.ndarray:
    """Return frequencies that include 0 and pi and are dense at low frequency."""

    inner = 2.0 * np.pi / np.geomspace(longest_period, shortest_period, count - 1)
    return np.concatenate([[0.0], inner[inner < np.pi], [np.pi]])


def fit_mode_spectrum(
    values: np.ndarray,
    half_lives: tuple[float, ...] = DEFAULT_HALF_LIVES,
    *,
    max_lag: int = 504,
    ridge: float = 0.0,
    lag_one: bool = True,
    frequencies: np.ndarray | None = None,
) -> ModeSpectrum:
    """Fit a mode spectrum to the sample autocovariance of ``values``.

    The lag-0 covariance matches the sample covariance exactly. The fit
    minimizes the squared Frobenius error of the symmetric sample
    autocovariance over the lags 1, ..., ``max_lag``, plus ``ridge`` times
    the squared Frobenius norm of the mode matrices. The ridge term shrinks the
    model toward white noise. The spectral density must be positive
    semidefinite at each frequency of ``frequencies``.
    """

    values = np.asarray(values, dtype=float)
    assets = values.shape[1]
    coefficients = half_life_coefficients(half_lives)
    sample = sample_autocovariance(values, max_lag)
    symmetric = 0.5 * (sample + np.transpose(sample, (0, 2, 1)))
    lags = np.arange(1, max_lag + 1)
    basis = coefficients[None, :] ** lags[:, None]
    if lag_one:
        basis = np.column_stack([basis, (lags == 1).astype(float)])
    gram = basis.T @ basis + ridge * np.diag([1.0] * len(coefficients) + [0.0] * (basis.shape[1] - len(coefficients)))
    target = np.einsum("lb,lij->bij", basis, symmetric[1:])
    factor = np.linalg.cholesky(gram + 1e-12 * np.eye(gram.shape[0]))

    parts = [cp.Variable((assets, assets), symmetric=True) for _ in range(basis.shape[1])]
    # sum_l ||Y_l - sum_b X_lb C_b||^2 = sum_k ||sum_b L_bk C_b||^2 - 2 sum_b <T_b, C_b> + constant, with G = L L'.
    quadratic = sum(cp.sum_squares(sum(factor[b, k] * parts[b] for b in range(len(parts)))) for k in range(len(parts)))
    linear = sum(cp.trace(target[b] @ parts[b]) for b in range(len(parts)))
    modes = parts[: len(coefficients)]
    white = symmetric[0] - sum(modes)
    grid = frequency_grid() if frequencies is None else np.asarray(frequencies, dtype=float)
    shapes = _mode_shapes(grid, coefficients)
    constraints = []
    for index, omega in enumerate(grid):
        density = white + sum(shapes[index, m] * modes[m] for m in range(len(modes)))
        if lag_one:
            density = density + 2.0 * np.cos(omega) * parts[-1]
        constraints.append(0.5 * (density + density.T) >> 0)
    problem = cp.Problem(cp.Minimize(quadratic - 2.0 * linear), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"mode spectrum fit failed with status {problem.status}")
    mode_values = np.array([_symmetric(part.value) for part in modes])
    lag_value = _symmetric(parts[-1].value) if lag_one else np.zeros((assets, assets))
    return ModeSpectrum(coefficients, symmetric[0] - mode_values.sum(axis=0), mode_values, lag_value)


def white_spectrum(values: np.ndarray) -> ModeSpectrum:
    """Return the white-noise spectrum with the sample covariance of ``values``."""

    covariance = sample_autocovariance(values, 0)[0]
    assets = covariance.shape[0]
    return ModeSpectrum(np.zeros(0), covariance, np.zeros((0, assets, assets)), np.zeros((assets, assets)))


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def horizon_covariance(spectrum: ModeSpectrum, volatility: np.ndarray, horizon: int) -> np.ndarray:
    """Return Var(sum_{k=1}^h r_k) for r_k = diag(s_k) e_k with e having ``spectrum``.

    ``volatility`` has shape (at least horizon, assets) and holds s_k. Ones give
    the covariance of the h-day sum of the standardized process.
    """

    scale = np.asarray(volatility, dtype=float)[:horizon]
    if scale.shape[0] != horizon:
        raise ValueError("volatility must have at least horizon rows")
    gammas = spectrum.autocovariance(np.arange(horizon))
    # c(l)_ij = sum_k s_{i,k} s_{j,k+l}; the l and -l terms use c(l) and its transpose.
    total = gammas[0] * (scale.T @ scale)
    for lag in range(1, horizon):
        cross = scale[:-lag].T @ scale[lag:]
        total += gammas[lag] * (cross + cross.T)
    return _symmetric(total)


def path_covariance(spectrum: ModeSpectrum, volatility: np.ndarray) -> np.ndarray:
    """Return Cov(r_k, r_l) for the days k, l = 1, ..., N with shape (N, N, assets, assets)."""

    scale = np.asarray(volatility, dtype=float)
    steps = scale.shape[0]
    lags = np.arange(steps)[:, None] - np.arange(steps)[None, :]
    gammas = spectrum.autocovariance(lags.ravel()).reshape(steps, steps, *spectrum.white.shape)
    return scale[:, None, :, None] * gammas * scale[None, :, None, :]


@dataclass(frozen=True)
class ProcessModelConfig:
    """Settings for :func:`fit_process_model`."""

    half_lives: tuple[float, ...] = DEFAULT_HALF_LIVES
    max_lag: int = 504
    ridge: float = 0.0
    lag_one: bool = True
    volatility: bool = True
    autocorrelation: bool = True


@dataclass(frozen=True)
class ProcessModel:
    """A fitted volatility state and mode spectrum."""

    garch: GarchParameters | None
    spectrum: ModeSpectrum

    def next_variance(self, history: np.ndarray) -> np.ndarray:
        """Return the variance forecast for the day after ``history``."""

        if self.garch is None:
            return np.ones(np.asarray(history).shape[1])
        return garch_variances(history, self.garch)[-1]

    def volatility_path(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Return the volatility forecasts for the ``horizon`` days after ``history``."""

        if self.garch is None:
            return np.ones((horizon, np.asarray(history).shape[1]))
        return garch_volatility_path(self.next_variance(history), self.garch, horizon)

    def horizon_covariance(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Return the forecast of Var(sum of the next ``horizon`` returns) after ``history``."""

        return horizon_covariance(self.spectrum, self.volatility_path(history, horizon), horizon)

    def path_covariance(self, history: np.ndarray, steps: int) -> np.ndarray:
        """Return the forecast of Cov(r_{t+k}, r_{t+l}) for k, l = 1, ..., ``steps``."""

        return path_covariance(self.spectrum, self.volatility_path(history, steps))


def fit_process_model(returns: np.ndarray, config: ProcessModelConfig = ProcessModelConfig()) -> ProcessModel:
    """Fit the volatility state, then the mode spectrum of the standardized returns.

    Without the volatility state, the model fits the spectrum to the raw
    returns. Without autocorrelation, the spectrum is white noise.
    """

    returns = np.asarray(returns, dtype=float)
    garch = fit_garch(returns) if config.volatility else None
    standardized = returns if garch is None else returns / np.sqrt(garch_variances(returns, garch)[:-1])
    if not config.autocorrelation:
        return ProcessModel(garch, white_spectrum(standardized))
    spectrum = fit_mode_spectrum(
        standardized, config.half_lives, max_lag=config.max_lag, ridge=config.ridge, lag_one=config.lag_one
    )
    return ProcessModel(garch, spectrum)
