"""State-space form of the mode model and a steady-state Kalman filter of the mode states.

Each mode m is driven by a 2n-dimensional AR(1) process u_t = (a_t, b_t) with

    u_t = phi_m u_{t-1} + w_t,    Cov(w_t) = (1 - phi_m^2) W_m,

so Cov(u_{t+l}, u_t) = phi_m^|l| W_m with W_m = [[A, L], [L', B]]. A white mode
has phi = 0. A persistent mode uses v_t = u_t. A transient mode uses the
scaled difference v_t = (u_t - u_{t-1}) / sqrt(2 (1 - phi)), which has the
autocovariance g(l) W_m of the transient kind. The contribution of the mode to
the standardized return is

    y_t = v^a_t + v^b_{t-1}.

Then Cov(y_{t+l}, y_t) = g(l)(A + B) + g(l + 1) L + g(l - 1) L', which is the
term of mode m in Gamma(l). A mode without lead-lag has B = 0 and L = 0, so it
needs only a_t. The standardized return is e_t = H s_t + noise, where the
state s_t stacks the needed lags of u for every mode.

The filter is time-invariant, because the GARCH gain removes the volatility.
For i, j >= 1 the forecast after day t is

    E[e_{t+i} | past] = H F^i s_hat_t,
    Cov(e_{t+i}, e_{t+j} | past) = Gamma(i - j) - H F^i D F^j' H',

with D = Sigma - P the part of the stationary state covariance Sigma that the
past explains, and P the steady-state filtered covariance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .mode_model import ModeDecomposition


@dataclass(frozen=True)
class ModeStateSpace:
    """s_t = F s_{t-1} + w_t with Cov(w_t) = Q, and e_t = H s_t."""

    transition: np.ndarray
    noise: np.ndarray
    observation: np.ndarray

    @property
    def dimension(self) -> int:
        return self.transition.shape[0]

    def stationary_covariance(self) -> np.ndarray:
        covariance = linalg.solve_discrete_lyapunov(self.transition, self.noise)
        return 0.5 * (covariance + covariance.T)

    def autocovariance(self, lags: np.ndarray) -> np.ndarray:
        """Return Cov(e_{t+l}, e_t) for nonnegative integer lags."""

        stationary = self.stationary_covariance()
        result = []
        for lag in np.asarray(lags, dtype=int):
            power = np.linalg.matrix_power(self.transition, int(lag))
            result.append(self.observation @ power @ stationary @ self.observation.T)
        return np.array(result)


def joint_moments(decomposition: ModeDecomposition) -> np.ndarray:
    """Return W_m for every mode.

    A decomposition from the fit stores W_m. For a decomposition without it,
    a mode with L = 0 uses W_m = [[P_m, 0], [0, 0]], and a mode with L != 0
    raises, because P_m and L_m alone do not fix a valid W_m.
    """

    if decomposition.joint_moments is not None:
        return np.asarray(decomposition.joint_moments)
    size = decomposition.size
    joints = []
    for moment, lag_moment in zip(decomposition.moments, decomposition.lag_moments):
        if np.any(lag_moment != 0.0):
            raise ValueError("a lead-lag mode needs the joint moments of the fit")
        joint = np.zeros((2 * size, 2 * size))
        joint[:size, :size] = moment
        joints.append(joint)
    return np.array(joints)


def _psd_root(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    keep = values > 1e-12 * max(values.max(), 1e-300)
    return vectors[:, keep] * np.sqrt(values[keep])


def mode_state_space(decomposition: ModeDecomposition) -> ModeStateSpace:
    """Return the state-space form of ``decomposition`` (see the module docstring)."""

    size = decomposition.size
    blocks = []  # (transition, noise, observation) per mode
    for spec, joint, lag_moment in zip(decomposition.specs, joint_moments(decomposition), decomposition.lag_moments):
        lead_lag = spec.lead_lag or bool(np.any(lag_moment != 0.0))
        width = 2 * size if lead_lag else size
        covariance = joint if lead_lag else joint[:size, :size]
        transient = spec.kind == "transient"
        lags = int(transient) + int(lead_lag)
        phi = spec.coefficient
        count = lags + 1
        dimension = count * width
        transition = np.zeros((dimension, dimension))
        transition[:width, :width] = phi * np.eye(width)
        for lag in range(1, count):
            transition[lag * width : (lag + 1) * width, (lag - 1) * width : lag * width] = np.eye(width)
        noise = np.zeros((dimension, dimension))
        noise[:width, :width] = (1.0 - phi**2) * covariance

        # v_{t-j} as a combination of the stored lags u_{t-k}, k = 0..lags.
        def v_weights(delay: int) -> dict[int, float]:
            if not transient:
                return {delay: 1.0}
            scale = 1.0 / np.sqrt(2.0 * (1.0 - phi))
            return {delay: scale, delay + 1: -scale}

        observation = np.zeros((size, dimension))
        for lag, weight in v_weights(0).items():
            observation[:, lag * width : lag * width + size] += weight * np.eye(size)
        if lead_lag:
            for lag, weight in v_weights(1).items():
                observation[:, lag * width + size : (lag + 1) * width] += weight * np.eye(size)
        blocks.append((transition, noise, observation))
    return ModeStateSpace(
        linalg.block_diag(*[block[0] for block in blocks]),
        linalg.block_diag(*[block[1] for block in blocks]),
        np.hstack([block[2] for block in blocks]),
    )


@dataclass(frozen=True)
class ModeFilter:
    """The steady-state Kalman filter of the mode states."""

    space: ModeStateSpace
    gain: np.ndarray
    update: np.ndarray
    explained_root: np.ndarray

    @classmethod
    def from_decomposition(cls, decomposition: ModeDecomposition, observation_noise: float = 1e-4) -> "ModeFilter":
        """Build the filter. ``observation_noise`` times the mean return variance keeps the Riccati equation regular."""

        space = mode_state_space(decomposition)
        size = decomposition.size
        level = observation_noise * float(np.trace(space.observation @ space.stationary_covariance() @ space.observation.T)) / size
        noise_r = level * np.eye(size)
        transition, observation = space.transition, space.observation
        regular = space.noise + 1e-12 * np.eye(space.dimension)
        predicted = linalg.solve_discrete_are(transition.T, observation.T, regular, noise_r)
        predicted = 0.5 * (predicted + predicted.T)
        innovation = observation @ predicted @ observation.T + noise_r
        gain = np.linalg.solve(innovation, observation @ predicted).T
        filtered = predicted - gain @ observation @ predicted
        explained = space.stationary_covariance() - 0.5 * (filtered + filtered.T)
        update = (np.eye(space.dimension) - gain @ observation) @ transition
        return cls(space, gain, update, _psd_root(explained))

    def states(self, standardized: np.ndarray) -> np.ndarray:
        """Return the filtered state after the last row of ``standardized``, starting from s = 0."""

        state = np.zeros(self.space.dimension)
        for row in np.asarray(standardized, dtype=float):
            state = self.update @ state + self.gain @ row
        return state

    def loadings(self, steps: int) -> np.ndarray:
        """Return H F^k for k = 1, ..., steps, with shape (steps, n, d)."""

        result = []
        current = self.space.observation
        for _ in range(steps):
            current = current @ self.space.transition
            result.append(current)
        return np.array(result)
