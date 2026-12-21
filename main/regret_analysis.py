"""Measure realized MPC regret and its frozen-model convergence profile."""

from __future__ import annotations

import numpy as np
import pandas as pd

from main.controller import (
    PortfolioControlState,
    StochasticMPCConfig,
    advance_portfolio_state,
    choose_mpc_weights,
    estimate_horizon_covariances,
)
from main.experiment import FACTORS
from main.model import CONTROL_BANDS, FactorVARProfile, estimate_var_profile
from multihorizon_control.var_process import VARMarkovState


def _score_realized_plan(
    returns: np.ndarray,
    weights: np.ndarray,
    state: PortfolioControlState,
    band_covariances: dict[str, np.ndarray],
    config: StochasticMPCConfig,
) -> float:
    """Score a feasible plan with the controller's realized-path objective."""

    block_length = config.block_length
    expected_days = block_length * config.prediction_blocks
    if returns.shape != (expected_days, len(FACTORS) + 1):
        raise ValueError("returns must span the complete MPC horizon")
    if weights.shape != (config.prediction_blocks, len(FACTORS)):
        raise ValueError("weights must contain one factor vector per prediction block")

    benchmark = np.zeros(len(FACTORS) + 1)
    benchmark[0] = 1.0
    benchmark[1] = config.benchmark_market_weight
    benchmark_variance = sum(
        float(benchmark @ covariance @ benchmark)
        for covariance in band_covariances.values()
    )
    if benchmark_variance <= 0.0:
        raise ValueError("benchmark spectral risk must be positive")

    ewma = state.ewma_relative_log_return
    previous_weights = np.asarray(state.factor_weights, dtype=float)
    decay = np.exp(np.log(0.5) * block_length / config.ewma_half_life_days)
    score = 0.0
    for block_index, block_weights in enumerate(weights):
        start = block_index * block_length
        block = returns[start : start + block_length]
        change = block_weights - previous_weights
        turnover = 0.5 * (np.abs(change).sum() + abs(float(change.sum())))
        cost = config.transaction_cost_bps / 10_000.0 * turnover
        if not 0.0 <= cost < 1.0:
            raise ValueError("transaction cost must leave positive wealth")

        risk_free = block[:, 0]
        factors = block[:, 1:]
        portfolio = risk_free + factors @ block_weights
        benchmark_returns = risk_free + config.benchmark_market_weight * factors[:, 0]
        if np.any(portfolio <= -1.0) or np.any(benchmark_returns <= -1.0):
            raise ValueError("realized portfolio and benchmark returns must exceed -100 percent")

        daily_relative_log = np.log1p(portfolio) - np.log1p(benchmark_returns)
        daily_relative_log[0] += np.log1p(-cost)
        block_relative_log = float(daily_relative_log.sum())
        ewma = decay * ewma + (1.0 - decay) * block_relative_log
        score += block_relative_log
        score -= config.shortfall_penalty * max(config.ewma_target - ewma, 0.0)

        exposure = np.r_[1.0, block_weights]
        for covariance in band_covariances.values():
            portfolio_variance = float(exposure @ covariance @ exposure)
            benchmark_band_variance = float(benchmark @ covariance @ benchmark)
            excess = max(portfolio_variance - benchmark_band_variance, 0.0)
            score -= config.risk_penalty / len(band_covariances) * (
                excess / benchmark_variance
            ) ** 2
        previous_weights = block_weights
    return float(score)


def evaluate_hindsight_regret(
    data: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    lag_order: int,
    window_length: int,
    config: StochasticMPCConfig,
    bands: dict[str, tuple[float, float]] = CONTROL_BANDS,
) -> pd.DataFrame:
    """Compare deployed plans with perfect-foresight plans on disjoint episodes."""

    required = ["RF", *FACTORS]
    observations = data.loc[:, required].dropna()
    selected = decisions.loc[decisions["strategy"] == "VAR-MPC"].sort_index()
    block_count = config.prediction_blocks
    horizon = config.block_length * block_count
    rows: list[dict[str, object]] = []

    for start in range(0, len(selected) - block_count + 1, block_count):
        episode = selected.iloc[start : start + block_count]
        start_date = pd.Timestamp(episode.index[0])
        data_position = observations.index.get_loc(start_date)
        if not isinstance(data_position, (int, np.integer)):
            raise ValueError("decision dates must map to unique return observations")
        history_start = data_position - window_length
        if history_start < 0:
            raise ValueError("the regret episode lacks a full VAR estimation window")
        realized = observations.iloc[data_position : data_position + horizon].to_numpy(dtype=float)
        if len(realized) != horizon:
            continue

        history = observations.iloc[history_start:data_position]
        profile: FactorVARProfile = estimate_var_profile(
            history.loc[:, list(FACTORS)],
            history["RF"],
            lag_order=lag_order,
            holding_period=config.block_length,
            bands=bands,
            spectral_points=window_length,
        )
        horizon_covariances = estimate_horizon_covariances(
            profile.model,
            tuple(horizon for horizon, _ in config.horizon_risk_budget_ratios),
            bands,
            spectral_points=window_length,
        )
        actual_weights = episode.loc[:, FACTORS].to_numpy(dtype=float)
        first = episode.iloc[0]
        initial_weights = np.asarray(
            [first[factor] - first[f"control_delta_{factor}"] for factor in FACTORS],
            dtype=float,
        )
        initial_state = PortfolioControlState(
            relative_log_wealth=float(first["relative_log_wealth_before"]),
            ewma_relative_log_return=float(first["ewma_before"]),
            factor_weights=initial_weights,
            var_markov_state=VARMarkovState.from_history(
                history.loc[:, ["RF", *FACTORS]].to_numpy(dtype=float),
                profile.model.lag_order,
            ),
            var_estimation_window=history.loc[:, ["RF", *FACTORS]].to_numpy(dtype=float),
        )
        oracle = choose_mpc_weights(
            realized[None, :, :],
            initial_state,
            profile.band_covariances,
            config,
            horizon_covariances=horizon_covariances,
        )
        actual_score = _score_realized_plan(
            realized,
            actual_weights,
            initial_state,
            profile.band_covariances,
            config,
        )
        regret = float(oracle.objective_value - actual_score)
        if regret < -1e-5:
            raise RuntimeError(
                f"controller score exceeds hindsight optimum by {-regret:.6g}"
            )
        rows.append(
            {
                "start_date": start_date,
                "end_date": pd.Timestamp(episode.index[-1]),
                "blocks": block_count,
                "oracle_objective": float(oracle.objective_value),
                "controller_objective": actual_score,
                "regret": max(regret, 0.0),
            }
        )
    if not rows:
        raise ValueError("the test data contain no complete regret episode")
    return pd.DataFrame(rows).set_index("start_date")


def simulate_regret_convergence(
    profile: FactorVARProfile,
    initial_history: pd.DataFrame,
    *,
    config: StochasticMPCConfig,
    scenario_count: int,
    replicate_count: int = 8,
    episode_count: int = 64,
    seed: int = 401,
) -> pd.DataFrame:
    """Simulate average regret under one frozen fitted VAR and risk profile."""

    if replicate_count < 2 or episode_count < 2 or scenario_count < 1:
        raise ValueError("simulation counts must include multiple paths and episodes")
    history_columns = ["RF", *FACTORS]
    base_history = initial_history.loc[:, history_columns].to_numpy(dtype=float)
    block_length = config.block_length
    horizon = block_length * config.prediction_blocks
    total_days = horizon * episode_count
    decay = np.exp(np.log(0.5) * block_length / config.ewma_half_life_days)
    horizon_covariances = estimate_horizon_covariances(
        profile.model,
        tuple(horizon for horizon, _ in config.horizon_risk_budget_ratios),
        CONTROL_BANDS,
        spectral_points=max(32, len(base_history)),
    )
    path_regrets = np.zeros((replicate_count, episode_count), dtype=float)

    for replicate in range(replicate_count):
        path_seed = seed + replicate * 100_003
        realized_path = profile.model.simulate_paths(
            base_history,
            total_days,
            scenario_count=1,
            seed=path_seed,
            condition_on_state=True,
        )[0]
        state = PortfolioControlState(
            relative_log_wealth=0.0,
            ewma_relative_log_return=0.0,
            factor_weights=np.zeros(len(FACTORS)),
            var_markov_state=VARMarkovState.from_history(
                base_history,
                profile.model.lag_order,
            ),
            var_estimation_window=base_history,
        )

        for episode_index in range(episode_count):
            episode_start = episode_index * horizon
            episode_returns = realized_path[episode_start : episode_start + horizon]
            start_state = state
            deployed_weights = []
            for block_index in range(config.prediction_blocks):
                if state.var_markov_state is None:
                    raise RuntimeError("the simulated portfolio state lost its VAR Markov state")
                forecast_paths = profile.model.simulate_paths_from_state(
                    state.var_markov_state,
                    horizon,
                    scenario_count=scenario_count,
                    seed=path_seed + 1_000_003 + episode_index * 17 + block_index,
                    condition_on_state=True,
                )
                solution = choose_mpc_weights(
                    forecast_paths,
                    state,
                    profile.band_covariances,
                    config,
                    horizon_covariances=horizon_covariances,
                )
                target = solution.first_weights
                deployed_weights.append(target)
                block_start = block_index * block_length
                block_returns = episode_returns[block_start : block_start + block_length]
                state, _, _, _, _ = advance_portfolio_state(
                    state,
                    target - state.factor_weights,
                    block_returns,
                    benchmark_market_weight=config.benchmark_market_weight,
                    ewma_decay=decay,
                    transaction_cost_bps=config.transaction_cost_bps,
                )

            oracle = choose_mpc_weights(
                episode_returns[None, :, :],
                start_state,
                profile.band_covariances,
                config,
                horizon_covariances=horizon_covariances,
            )
            actual_score = _score_realized_plan(
                episode_returns,
                np.asarray(deployed_weights),
                start_state,
                profile.band_covariances,
                config,
            )
            regret = float(oracle.objective_value - actual_score)
            if regret < -1e-5:
                raise RuntimeError("simulated controller score exceeds hindsight optimum")
            path_regrets[replicate, episode_index] = max(regret, 0.0)

    average_paths = np.cumsum(path_regrets, axis=1) / np.arange(1, episode_count + 1)
    return pd.DataFrame(
        {
            "episode": np.arange(1, episode_count + 1),
            "mean_average_regret": average_paths.mean(axis=0),
            "median_average_regret": np.quantile(average_paths, 0.50, axis=0),
            "lower_5pct": np.quantile(average_paths, 0.05, axis=0),
            "upper_95pct": np.quantile(average_paths, 0.95, axis=0),
            "replicate_count": replicate_count,
        }
    ).set_index("episode")
