"""Configurable synthetic processes with explicit hidden spectral parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class SpectralProcessParameters:
    """Distribution parameters for the latent linear and nonlinear process."""

    component_persistence: np.ndarray
    component_covariances: np.ndarray
    factor_betas: np.ndarray
    residual_scale: np.ndarray
    residual_degrees_of_freedom: float
    nonlinear_loadings: np.ndarray
    nonlinear_strength: float


@dataclass(frozen=True)
class SyntheticConfig:
    """Configuration for a synthetic factor process.

    The controller must not receive this object during a backtest.
    """

    observations: int = 1200
    seed: int = 7
    process_family: str = "multiscale_ar"
    randomized: bool = True
    regime_change_at: int | None = None
    burn: int = 300
    nonlinear_strength: float | None = None
    residual_degrees_of_freedom: float | None = None


@dataclass(frozen=True)
class SyntheticProcess:
    asset_returns: np.ndarray
    factor_returns: np.ndarray
    factor_components: np.ndarray
    linear_asset_returns: np.ndarray
    nonlinear_asset_returns: np.ndarray
    true_betas: np.ndarray
    active_betas: np.ndarray
    true_asset_covariances: np.ndarray
    regime_states: np.ndarray
    process_family: str
    parameters: SpectralProcessParameters


def _base_betas() -> np.ndarray:
    return np.array(
        [
            [[1.00, 0.10], [0.80, 0.20], [0.40, 0.40]],
            [[0.70, 0.40], [0.55, 0.65], [0.25, 0.90]],
            [[1.20, -0.10], [1.00, 0.10], [0.60, 0.20]],
            [[0.35, 0.60], [0.25, 0.80], [0.10, 1.10]],
            [[0.90, 0.30], [0.70, 0.45], [0.30, 0.70]],
            [[0.50, 0.70], [0.35, 0.90], [0.15, 1.20]],
        ]
    ).transpose(1, 2, 0)


def _sample_student_t(rng: np.random.Generator, shape: tuple[int, ...], degrees_of_freedom: float) -> np.ndarray:
    values = rng.standard_t(degrees_of_freedom, size=shape)
    return values / np.sqrt(degrees_of_freedom / (degrees_of_freedom - 2.0))


def _ar_process(
    rng: np.random.Generator,
    length: int,
    persistence: float,
    covariance: np.ndarray,
    volatility: np.ndarray | None = None,
) -> np.ndarray:
    stationary_covariance = covariance / max(1.0 - persistence**2, 1e-6)
    values = np.zeros((length, covariance.shape[0]))
    values[0] = rng.multivariate_normal(np.zeros(covariance.shape[0]), stationary_covariance)
    shocks = rng.multivariate_normal(np.zeros(covariance.shape[0]), covariance, size=length)
    if volatility is not None:
        shocks *= volatility
    for index in range(1, length):
        values[index] = persistence * values[index - 1] + shocks[index]
    return values


def _sample_parameters(
    rng: np.random.Generator,
    randomized: bool,
    process_family: str,
    nonlinear_strength: float | None,
    residual_degrees_of_freedom: float | None,
) -> SpectralProcessParameters:
    persistence = np.array([0.985, 0.85, 0.20])
    scales = np.array([0.0020, 0.0030, 0.0040])
    correlation = np.array([[1.0, 0.35], [0.35, 1.0]])
    if randomized:
        persistence = np.clip(persistence + rng.normal(0.0, [0.004, 0.035, 0.05]), 0.05, 0.995)
        scales *= rng.lognormal(0.0, 0.16, size=3)
        correlation[0, 1] = correlation[1, 0] = rng.uniform(0.15, 0.55)
    component_covariances = np.asarray([scale**2 * correlation for scale in scales])
    betas = _base_betas()
    if randomized:
        betas *= rng.lognormal(0.0, 0.10, size=betas.shape)
    residual_scale = np.array([0.0020, 0.0022, 0.0018, 0.0024, 0.0021, 0.0023])
    if randomized:
        residual_scale *= rng.lognormal(0.0, 0.12, size=6)
    default_nonlinearity = 0.25 if process_family == "nonlinear_factor" else 0.0
    if nonlinear_strength is None:
        nonlinear_strength = default_nonlinearity
    default_df = 5.0 if process_family in {"stochastic_volatility", "nonlinear_factor"} else 30.0
    if residual_degrees_of_freedom is None:
        residual_degrees_of_freedom = default_df
    nonlinear_loadings = rng.normal(0.0, 0.35, size=6)
    return SpectralProcessParameters(
        component_persistence=persistence,
        component_covariances=component_covariances,
        factor_betas=betas,
        residual_scale=residual_scale,
        residual_degrees_of_freedom=float(residual_degrees_of_freedom),
        nonlinear_loadings=nonlinear_loadings,
        nonlinear_strength=float(nonlinear_strength),
    )


def population_band_betas(
    parameters: SpectralProcessParameters,
    component_betas: np.ndarray,
    band_indices: tuple[tuple[int, ...], ...],
    window_length: int,
) -> np.ndarray:
    """Return the population band betas that the DFT estimator targets.

    Component ``c`` is an AR(1) process with persistence ``phi_c`` and
    innovation covariance ``Sigma_c``. Its spectrum at frequency ``omega`` is
    ``Sigma_c / |1 - phi_c exp(-i omega)|^2``. The factor return is the sum of
    the components, so for band ``K`` with ``g[K, c] = sum_{k in K} 1 / |1 -
    phi_c exp(-i omega_k)|^2``:

        S_ff[K] = sum_c g[K, c] Sigma_c,
        S_fa[K] = sum_c g[K, c] Sigma_c B_c,
        beta[K] = S_ff[K]^{-1} S_fa[K].

    The components are not band-limited, so ``beta[K]`` mixes the component
    betas ``B_c``. Residuals and the centered factor-product term have zero
    cross-spectrum with the Gaussian factors, so they do not enter.
    The stochastic-volatility family has an extra factor-specific scale of
    approximately 1.5 percent that this function ignores.

    ``component_betas`` has shape ``(..., components, factors, assets)``.
    The result has shape ``(..., bands, factors, assets)``.
    """

    betas = np.asarray(component_betas, dtype=float)
    persistence = parameters.component_persistence
    covariances = parameters.component_covariances
    gains = []
    for indices in band_indices:
        omega = 2.0 * np.pi * np.asarray(indices, dtype=float) / window_length
        transfer = np.abs(1.0 - persistence[None, :] * np.exp(-1j * omega[:, None])) ** 2
        gains.append((1.0 / transfer).sum(axis=0))
    gain = np.asarray(gains)
    factor_spectrum = np.einsum("kc,cij->kij", gain, covariances)
    cross_spectrum = np.einsum("kc,cij,...cja->...kia", gain, covariances, betas)
    return np.linalg.solve(factor_spectrum, cross_spectrum)


def generate_synthetic_process(
    *,
    observations: int = 1200,
    seed: int = 7,
    regime_change_at: int | None = None,
    process_family: str = "multiscale_ar",
    randomized: bool = True,
    config: SyntheticConfig | None = None,
) -> SyntheticProcess:
    """Generate a hidden multiscale factor process for causal evaluation.

    Families are ``multiscale_ar``, ``regime_switching``,
    ``stochastic_volatility``, and ``nonlinear_factor``. The solver receives
    only returns and factors, not the family or the sampled parameters.
    """

    if config is not None:
        observations = config.observations
        seed = config.seed
        process_family = config.process_family
        randomized = config.randomized
        regime_change_at = config.regime_change_at
        burn = config.burn
        nonlinear_strength = config.nonlinear_strength
        residual_degrees_of_freedom = config.residual_degrees_of_freedom
    else:
        burn = 300
        nonlinear_strength = None
        residual_degrees_of_freedom = None
    valid_families = {"multiscale_ar", "regime_switching", "stochastic_volatility", "nonlinear_factor"}
    if process_family not in valid_families:
        raise ValueError(f"process_family must be one of {sorted(valid_families)}")
    if observations < 256 or burn < 10:
        raise ValueError("observations must be at least 256 and burn must be positive")
    if regime_change_at is not None and not 0 < regime_change_at < observations:
        raise ValueError("regime_change_at must lie inside the observed sample")

    rng = np.random.default_rng(seed)
    length = observations + burn
    parameters = _sample_parameters(
        rng, randomized, process_family, nonlinear_strength, residual_degrees_of_freedom
    )

    volatility = None
    if process_family == "stochastic_volatility":
        log_vol = np.zeros((length, 3, 2))
        for index in range(1, length):
            log_vol[index] = 0.97 * log_vol[index - 1] + rng.normal(0.0, 0.06, size=(3, 2))
        volatility = np.exp(log_vol / 2.0)
    components = np.stack(
        [
            _ar_process(
                rng,
                length,
                float(parameters.component_persistence[band]),
                parameters.component_covariances[band],
                None if volatility is None else volatility[:, band, :],
            )
            for band in range(3)
        ],
        axis=1,
    )
    factor_returns = components.sum(axis=1)

    active_betas = np.repeat(parameters.factor_betas[None, :, :, :], length, axis=0)
    regime_states = np.zeros(length, dtype=int)
    if process_family == "regime_switching":
        for index in range(1, length):
            stay_probability = 0.985 if regime_states[index - 1] == 0 else 0.96
            regime_states[index] = regime_states[index - 1] if rng.random() < stay_probability else 1 - regime_states[index - 1]
        active_betas[regime_states == 1, 2, 0, :] *= 0.45
        active_betas[regime_states == 1, 2, 1, :] *= 1.35
    if regime_change_at is not None:
        change = burn + regime_change_at
        regime_states[change:] = 1
        active_betas[change:, 2, 0, :] *= 0.45
        active_betas[change:, 2, 1, :] *= 1.35

    linear_asset_returns = sum(
        np.einsum("tf,tfa->ta", components[:, band, :], active_betas[:, band])
        for band in range(3)
    )
    centered_interaction = factor_returns[:, 0] * factor_returns[:, 1]
    centered_interaction -= centered_interaction.mean()
    nonlinear_asset_returns = (
        parameters.nonlinear_strength
        * centered_interaction[:, None]
        * parameters.nonlinear_loadings[None, :]
    )
    residuals = _sample_student_t(
        rng, (length, 6), parameters.residual_degrees_of_freedom
    ) * parameters.residual_scale
    if process_family == "stochastic_volatility":
        residual_log_vol = np.zeros(length)
        for index in range(1, length):
            residual_log_vol[index] = 0.98 * residual_log_vol[index - 1] + rng.normal(0.0, 0.045)
        residuals *= np.exp(residual_log_vol[:, None] / 2.0)
    asset_returns = linear_asset_returns + nonlinear_asset_returns + residuals
    observed_slice = slice(burn, None)
    observed_assets = asset_returns[observed_slice]
    return SyntheticProcess(
        asset_returns=observed_assets,
        factor_returns=factor_returns[observed_slice],
        factor_components=components[observed_slice],
        linear_asset_returns=linear_asset_returns[observed_slice],
        nonlinear_asset_returns=nonlinear_asset_returns[observed_slice],
        true_betas=parameters.factor_betas,
        active_betas=active_betas[observed_slice],
        true_asset_covariances=np.cov(observed_assets, rowvar=False),
        regime_states=regime_states[observed_slice],
        process_family=process_family,
        parameters=parameters,
    )


def with_cash_asset(process: SyntheticProcess, cash_return: float = 0.0) -> SyntheticProcess:
    """Append a cash asset with a constant return as the last asset.

    Cash has zero factor betas, zero residual risk, and zero nonlinear loading.
    The synthetic returns are excess returns, so the default cash return is zero.
    """

    observations = process.asset_returns.shape[0]
    cash = np.full((observations, 1), float(cash_return))
    zeros = np.zeros((observations, 1))

    def zero_asset(betas: np.ndarray) -> np.ndarray:
        return np.concatenate([betas, np.zeros((*betas.shape[:-1], 1))], axis=-1)

    asset_returns = np.hstack([process.asset_returns, cash])
    parameters = replace(
        process.parameters,
        factor_betas=zero_asset(process.parameters.factor_betas),
        residual_scale=np.append(process.parameters.residual_scale, 0.0),
        nonlinear_loadings=np.append(process.parameters.nonlinear_loadings, 0.0),
    )
    return replace(
        process,
        asset_returns=asset_returns,
        linear_asset_returns=np.hstack([process.linear_asset_returns, zeros]),
        nonlinear_asset_returns=np.hstack([process.nonlinear_asset_returns, zeros]),
        true_betas=zero_asset(process.true_betas),
        active_betas=zero_asset(process.active_betas),
        true_asset_covariances=np.cov(asset_returns, rowvar=False),
        parameters=parameters,
    )
