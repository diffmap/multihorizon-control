"""Mode model of factor returns with a positive semidefinite moment matrix per mode.

The model has two layers.

1. A volatility gain. Each asset has a GARCH(1,1) conditional volatility. The
   standardized return is e_t = D_t^-1 r_t with D_t = diag(volatility).
2. A mode decomposition of e_t. The standardized return is a sum of
   uncorrelated components, one for each mode m:

       Gamma(l) = sum_m [ g_m(l) P_m + g_m(l + 1) L_m + g_m(l - 1) L_m' ],

   where Gamma(l) = Cov(e_{t+l}, e_t) and g_m(l) is the scalar
   autocovariance of the unit state of mode m. The matrix P_m is the moment
   matrix of mode m. The matrix L_m is the lag moment of a lead-lag mode and
   is zero for the other modes. The joint moment W_m = [[A_m, L_m], [L_m', B_m]]
   with P_m = A_m + B_m must be positive semidefinite. Then each component is
   a real covariance, and the spectral density is positive semidefinite at
   every frequency.

The mode kinds are:

* "white": g(0) = 1 and g(l) = 0 otherwise. With lead-lag, this is an MA(1).
* "persistent": an AR(1) state with g(l) = phi^|l|. It adds power at
  periods longer than the half-life.
* "transient": the change u_t - u_{t-1} of an AR(1) price component, scaled to
  g(0) = 1. Its spectral shape is zero at frequency 0. It gives variance ratios
  below 1, which is mean reversion.

A static portfolio x has the spectrum x' S(w) x = sum_m s_m(w) [x' P_m x +
2 cos(w) x' L_m x], where s_m is the spectral shape of mode m. The band risk,
the h-day risk, and the lag moments are sums of the same matrices with scalar
weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

from .generating_process import GarchParameters, fit_garch, garch_variances, garch_volatility_path

KINDS = ("white", "persistent", "transient")


@dataclass(frozen=True)
class ModeSpec:
    """The kind, the half-life in days, and the lead-lag flag of one mode."""

    kind: str
    half_life: float | None = None
    lead_lag: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown mode kind {self.kind!r}")
        if self.kind == "white" and self.half_life is not None:
            raise ValueError("a white mode has no half-life")
        if self.kind != "white" and (self.half_life is None or self.half_life <= 0.0):
            raise ValueError("persistent and transient modes need a positive half-life")

    @property
    def coefficient(self) -> float:
        """The AR(1) coefficient 0.5^(1 / half-life). It is 0 for a white mode."""

        return 0.0 if self.half_life is None else 0.5 ** (1.0 / self.half_life)

    @property
    def label(self) -> str:
        name = self.kind if self.half_life is None else f"{self.kind} {self.half_life:g} d"
        return f"{name}, lead-lag" if self.lead_lag else name

    def scalar_autocovariance(self, lags: np.ndarray) -> np.ndarray:
        """Return g(l) for integer lags. The value at lag 0 is 1."""

        lags = np.abs(np.asarray(lags, dtype=int))
        phi = self.coefficient
        if self.kind == "white":
            return (lags == 0).astype(float)
        if self.kind == "persistent":
            return phi ** lags.astype(float)
        decay = phi ** np.maximum(lags - 1, 0).astype(float)
        return np.where(lags == 0, 1.0, -0.5 * (1.0 - phi) * decay)

    def shape(self, omega: np.ndarray) -> np.ndarray:
        """Return the spectral shape s(w) = sum_l g(l) exp(-i w l). It is nonnegative."""

        cosine = np.cos(np.asarray(omega, dtype=float))
        phi = self.coefficient
        if self.kind == "white":
            return np.ones_like(cosine)
        denominator = 1.0 - 2.0 * phi * cosine + phi**2
        if self.kind == "persistent":
            return (1.0 - phi**2) / denominator
        return (1.0 - cosine) * (1.0 + phi) / denominator


DEFAULT_MODES = (
    ModeSpec("white", lead_lag=True),
    ModeSpec("persistent", 1.0, lead_lag=True),
    ModeSpec("persistent", 5.0),
    ModeSpec("persistent", 21.0),
    ModeSpec("persistent", 63.0),
    ModeSpec("persistent", 252.0),
    ModeSpec("transient", 5.0),
    ModeSpec("transient", 21.0),
    ModeSpec("transient", 63.0),
    ModeSpec("transient", 252.0),
)

PERSISTENT_ONLY_MODES = tuple(spec for spec in DEFAULT_MODES if spec.kind != "transient")


def band_frequencies(shortest_period: float, longest_period: float) -> tuple[float, float]:
    """Return the frequency interval [w_low, w_high] of a band of periods in days."""

    if not 2.0 <= shortest_period < longest_period:
        raise ValueError("periods must satisfy 2 <= shortest < longest")
    return 2.0 * np.pi / longest_period, 2.0 * np.pi / shortest_period


@dataclass(frozen=True)
class ModeDecomposition:
    """The fitted modes of the standardized returns."""

    specs: tuple[ModeSpec, ...]
    moments: np.ndarray
    lag_moments: np.ndarray
    assets: tuple[str, ...] = field(default=())
    # joint_moments[m] is W_m = [[A, L], [L', B]] with A + B = moments[m] and L = lag_moments[m].
    # Gamma uses only the sums, but a state-space form of a lead-lag mode needs W_m itself.
    joint_moments: np.ndarray | None = None

    @property
    def size(self) -> int:
        return self.moments.shape[1]

    def mode_autocovariance(self, lags: np.ndarray) -> np.ndarray:
        """Return Gamma_m(l) with shape (modes, lags, assets, assets). Negative lags are valid."""

        lags = np.asarray(lags, dtype=int)
        values = []
        for spec, moment, lag_moment in zip(self.specs, self.moments, self.lag_moments):
            level = spec.scalar_autocovariance(lags)[:, None, None] * moment
            lead = spec.scalar_autocovariance(lags + 1)[:, None, None] * lag_moment
            lagged = spec.scalar_autocovariance(lags - 1)[:, None, None] * lag_moment.T
            values.append(level + lead + lagged)
        return np.array(values)

    def autocovariance(self, lags: np.ndarray) -> np.ndarray:
        """Return Gamma(l) = Cov(e_{t+l}, e_t) with shape (lags, assets, assets)."""

        return self.mode_autocovariance(lags).sum(axis=0)

    def mode_spectrum(self, omega: np.ndarray) -> np.ndarray:
        """Return S_m(w) = s_m(w) (P_m + e^{iw} L_m + e^{-iw} L_m') with shape (modes, freqs, n, n)."""

        omega = np.asarray(omega, dtype=float)
        phase = np.exp(1j * omega)[:, None, None]
        values = []
        for spec, moment, lag_moment in zip(self.specs, self.moments, self.lag_moments):
            inner = moment[None] + phase * lag_moment[None] + np.conj(phase) * lag_moment.T[None]
            values.append(spec.shape(omega)[:, None, None] * inner)
        return np.array(values)

    def spectrum(self, omega: np.ndarray) -> np.ndarray:
        """Return the Hermitian spectral density S(w) with shape (freqs, assets, assets)."""

        return self.mode_spectrum(omega).sum(axis=0)

    def mode_covariances(self) -> np.ndarray:
        """Return the lag-0 covariance Gamma_m(0) of each mode. Each one is positive semidefinite."""

        return self.mode_autocovariance(np.array([0]))[:, 0]

    def mode_energies(self, weights: np.ndarray) -> np.ndarray:
        """Return x' Gamma_m(0) x for each mode. The sum is the daily variance of e under x."""

        return np.einsum("i,mij,j->m", weights, self.mode_covariances(), weights)

    def mode_band_matrices(self, shortest_period: float, longest_period: float, points: int = 4001) -> np.ndarray:
        """Return the band covariance of each mode, (1/pi) int_band Re S_m(w) dw, shape (modes, n, n)."""

        low, high = band_frequencies(shortest_period, longest_period)
        grid = np.linspace(low, high, points)
        density = self.mode_spectrum(grid).real
        return np.trapezoid(density, grid, axis=1) / np.pi

    def band_matrix(self, shortest_period: float, longest_period: float) -> np.ndarray:
        """Return the covariance contribution of the periods in [shortest, longest] days.

        The interval of positive and negative frequencies counts once each, so
        the bands from 2 days to infinity sum to Gamma(0).
        """

        return self.mode_band_matrices(shortest_period, longest_period).sum(axis=0)

    def horizon_matrix(self, horizon: int) -> np.ndarray:
        """Return Var(sum of h standardized returns) at unit volatility."""

        return horizon_covariance(self, np.ones((horizon, self.size)), horizon)


def horizon_covariance(decomposition: ModeDecomposition, volatility: np.ndarray, horizon: int) -> np.ndarray:
    """Return Var(sum_{k=1}^h r_k) for r_k = diag(s_k) e_k. The lag moments can be asymmetric.

    ``volatility`` has shape (at least horizon, assets) and holds s_k.
    """

    scale = np.asarray(volatility, dtype=float)[:horizon]
    if scale.shape[0] != horizon:
        raise ValueError("volatility must have at least horizon rows")
    gammas = decomposition.autocovariance(np.arange(horizon))
    total = gammas[0] * (scale.T @ scale)
    for lag in range(1, horizon):
        # cross_ij = sum_k s_{i,k} s_{j,k+lag}. Gamma(lag) pairs with cross', Gamma(-lag) = Gamma(lag)' with cross.
        cross = scale[:-lag].T @ scale[lag:]
        total += gammas[lag] * cross.T + gammas[lag].T * cross
    return 0.5 * (total + total.T)


def path_covariance(decomposition: ModeDecomposition, volatility: np.ndarray) -> np.ndarray:
    """Return Cov(r_k, r_l) for k, l = 1, ..., N with shape (N, N, assets, assets)."""

    scale = np.asarray(volatility, dtype=float)
    steps = scale.shape[0]
    # Evaluate each distinct lag once, then index: Gamma(k - l) = unique[k - l + steps - 1].
    unique = decomposition.autocovariance(np.arange(-(steps - 1), steps))
    lags = np.arange(steps)[:, None] - np.arange(steps)[None, :] + steps - 1
    return scale[:, None, :, None] * unique[lags] * scale[None, :, None, :]


def _matrix_sqrt(gram: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(0.5 * (gram + gram.T))
    return (vectors * np.sqrt(np.maximum(values, 0.0))).T


def fit_mode_decomposition(
    values: np.ndarray,
    specs: tuple[ModeSpec, ...] = DEFAULT_MODES,
    *,
    max_lag: int = 504,
    ridge: float = 0.0,
    assets: tuple[str, ...] = (),
) -> ModeDecomposition:
    """Fit the moment matrices to the sample autocovariance of ``values``.

    The fit minimizes sum_{l=1}^{max_lag} ||Gammahat(l) - Gamma(l)||_F^2 plus
    ``ridge`` times the squared Frobenius norm of the moments of all modes
    except "white". The ridge term shrinks the model toward white noise. The
    model matches the sample covariance at lag 0 exactly. Each joint moment
    must be positive semidefinite.
    """

    from .generating_process import sample_autocovariance

    values = np.asarray(values, dtype=float)
    size = values.shape[1]
    if sum(spec.kind == "white" for spec in specs) != 1:
        raise ValueError("the model needs exactly one white mode")
    sample = sample_autocovariance(values, max_lag)
    lags = np.arange(1, max_lag + 1)
    target = sample[1:].reshape(max_lag, size * size)

    columns, expressions, penalized = [], [], []
    moments, lag_moments, joint_variables = [], [], []
    for spec in specs:
        if spec.lead_lag:
            joint = cp.Variable((2 * size, 2 * size), PSD=True)
            moment = joint[:size, :size] + joint[size:, size:]
            lag_moment = joint[:size, size:]
        else:
            joint = None
            moment = cp.Variable((size, size), PSD=True)
            lag_moment = None
        joint_variables.append(joint)
        moments.append(moment)
        lag_moments.append(lag_moment)
        columns.append(spec.scalar_autocovariance(lags))
        expressions.append(moment)
        penalized.append(spec.kind != "white")
        if lag_moment is not None:
            columns.extend([spec.scalar_autocovariance(lags + 1), spec.scalar_autocovariance(lags - 1)])
            expressions.extend([lag_moment, lag_moment.T])
            penalized.extend([spec.kind != "white"] * 2)
    basis = np.column_stack(columns)
    gram = basis.T @ basis + ridge * np.diag(np.asarray(penalized, dtype=float))
    stacked = cp.vstack([cp.reshape(expression, (1, size * size), order="C") for expression in expressions])
    # sum_l ||Y_l - sum_b X_lb C_b||^2 = ||F C||^2 - 2 <X'Y, C> + constant, with F'F = X'X.
    objective = cp.sum_squares(_matrix_sqrt(gram) @ stacked) - 2.0 * cp.sum(cp.multiply(basis.T @ target, stacked))
    lag_zero = 0
    for spec, moment, lag_moment in zip(specs, moments, lag_moments):
        lag_zero = lag_zero + moment
        if lag_moment is not None:
            lag_zero = lag_zero + spec.scalar_autocovariance(np.array([1]))[0] * (lag_moment + lag_moment.T)
    sample_zero = 0.5 * (sample[0] + sample[0].T)
    problem = cp.Problem(cp.Minimize(objective), [lag_zero == sample_zero])
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"mode fit failed with status {problem.status}")
    moment_values = np.array([0.5 * (m.value + m.value.T) for m in moments])
    lag_values = np.array([np.zeros((size, size)) if m is None else np.asarray(m.value) for m in lag_moments])
    joints = []
    for moment, joint in zip(moment_values, joint_variables):
        if joint is None:
            value = np.zeros((2 * size, 2 * size))
            value[:size, :size] = moment
        else:
            value = 0.5 * (joint.value + joint.value.T)
        joints.append(value)
    return ModeDecomposition(tuple(specs), moment_values, lag_values, tuple(assets), np.array(joints))


@dataclass(frozen=True)
class ModeModelConfig:
    """Settings for :func:`fit_mode_factor_model`."""

    specs: tuple[ModeSpec, ...] = DEFAULT_MODES
    max_lag: int = 504
    ridge: float = 0.0


@dataclass(frozen=True)
class ModeFactorModel:
    """The volatility gain and the mode decomposition of the standardized returns."""

    garch: GarchParameters
    decomposition: ModeDecomposition

    def next_variance(self, history: np.ndarray) -> np.ndarray:
        return garch_variances(history, self.garch)[-1]

    def volatility_path(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Return the volatility gains s_k for the ``horizon`` days after ``history``."""

        return garch_volatility_path(self.next_variance(history), self.garch, horizon)

    def horizon_covariance(self, history: np.ndarray, horizon: int) -> np.ndarray:
        return horizon_covariance(self.decomposition, self.volatility_path(history, horizon), horizon)

    def path_covariance(self, history: np.ndarray, steps: int) -> np.ndarray:
        return path_covariance(self.decomposition, self.volatility_path(history, steps))

    def band_matrix(self, history: np.ndarray, shortest_period: float, longest_period: float) -> np.ndarray:
        """Return D Q_band D with D the next-day volatility gain."""

        gain = np.sqrt(self.next_variance(history))
        return gain[:, None] * self.decomposition.band_matrix(shortest_period, longest_period) * gain[None, :]


def standardize(returns: np.ndarray, garch: GarchParameters) -> np.ndarray:
    """Return e_t = r_t / sigma_t with the in-sample GARCH volatility."""

    return np.asarray(returns, dtype=float) / np.sqrt(garch_variances(returns, garch)[:-1])


def fit_mode_factor_model(
    returns: np.ndarray, config: ModeModelConfig = ModeModelConfig(), assets: tuple[str, ...] = ()
) -> ModeFactorModel:
    """Fit the GARCH gain, then the mode decomposition of the standardized returns."""

    garch = fit_garch(np.asarray(returns, dtype=float))
    decomposition = fit_mode_decomposition(
        standardize(returns, garch), config.specs, max_lag=config.max_lag, ridge=config.ridge, assets=assets
    )
    return ModeFactorModel(garch, decomposition)
