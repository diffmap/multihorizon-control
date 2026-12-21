"""Run the factor VAR and scenario MPC on Fama--French daily returns."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import cvxpy as cp
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov

from main.equilibrium import EquilibriumConfig
from main.controller import (
    ControllerConfig,
    PortfolioControlState,
    StochasticMPCConfig,
    advance_portfolio_state,
    choose_mpc_weights,
    estimate_horizon_covariances,
    joint_tracking_iss_constants,
    invariant_benchmark_action,
    StochasticMPCSolution,
)
from main.experiment import FACTORS, run_experiment as run_rolling_optimizer
from main.model import CONTROL_BANDS, estimate_var_profile
from main.regret_analysis import evaluate_hindsight_regret, simulate_regret_convergence
from main.var_tables import write_var_tables
from main.var_figures import write_regret_convergence_figure, write_var_figures
from multihorizon_control.real_data import download_fama_french_daily
from multihorizon_control.var_process import VARMarkovState, fit_var
from multihorizon_control.stability_certificate import StabilityCertificate
from multihorizon_control.mean_square import TrackingLimits, tracking_moments, var_moments

DEFAULT_WINDOW = 2520
DEFAULT_REBALANCE = 21
DEFAULT_LAGS = 10
DEFAULT_SCENARIOS = 128
EVALUATION_HORIZONS = {
    "3m": 63,
    "1y": 252,
    "3y": 756,
    "5y": 1260,
    "10y": 2520,
}


@dataclass(frozen=True)
class MPCBacktestResult:
    """Daily portfolio results, decisions, and model diagnostics."""

    daily: pd.DataFrame
    decisions: pd.DataFrame


def run_var_mpc(
    data: pd.DataFrame,
    *,
    lag_order: int = 1,
    window_length: int = DEFAULT_WINDOW,
    rebalance_every: int = DEFAULT_REBALANCE,
    scenario_count: int = DEFAULT_SCENARIOS,
    seed: int = 29,
    condition_on_state: bool = True,
    config: StochasticMPCConfig | None = None,
    bands: dict[str, tuple[float, float]] = CONTROL_BANDS,
    stability_reference_path: np.ndarray | None = None,
    stability_certificate: StabilityCertificate | None = None,
    enforce_invariant_benchmark_fallback: bool = False,
    tracking_limits: TrackingLimits | None = None,
    moment_scenarios: int = 256,
    equilibrium: EquilibriumConfig | None = None,
) -> MPCBacktestResult:
    """Run the closed-loop VAR-MPC and compound relative wealth from one.

    The controller refits a trailing VAR before each decision. It forecasts a
    three-block path, solves for the first action, and applies that action to the
    observed block. RF is a modeled return series, while the action controls only
    factor weights. Conflicting constraints stop the run after the constrained fallback fails.
    """

    if window_length < 32 or rebalance_every < 1 or scenario_count < 1:
        raise ValueError("window_length, rebalance_every, and scenario_count are invalid")
    active = config or StochasticMPCConfig(block_length=rebalance_every)
    factor_columns = list(FACTORS)
    benchmark_weights = active.benchmark(len(factor_columns))
    if equilibrium is not None:
        if (stability_reference_path is not None or active.stability_reference_weights is not None
                or active.next_stability_reference_weights is not None or enforce_invariant_benchmark_fallback):
            raise ValueError("the equilibrium requires its own reference and excludes the fixed fallback")
        active = replace(active, stability_reference_motion_bound=equilibrium.max_motion)
    if moment_scenarios < 2:
        raise ValueError("moment_scenarios must be at least two")
    if stability_certificate is not None:
        certificate = stability_certificate
        settings = (
            (active.block_length, certificate.block_length),
            (active.ewma_target, certificate.target),
            (active.benchmark_market_weight, certificate.benchmark_market_weight),
            (active.maximum_total_factor_weight, certificate.maximum_total_factor_weight),
            (active.transaction_cost_bps, certificate.transaction_cost_bps),
        )
        if any(left != right for left, right in settings) or not condition_on_state:
            raise ValueError("controller settings do not match the supplied stability certificate")
        active = replace(active, ewma_input_bound=certificate.block_return_deviation_bound)
    safe_action = None
    if enforce_invariant_benchmark_fallback:
        if stability_certificate is None or stability_reference_path is not None:
            raise ValueError("invariant fallback requires a certificate and a fixed reference")
        safe_action = invariant_benchmark_action(active, len(factor_columns))
    if active.block_length != rebalance_every:
        raise ValueError("controller block_length must match rebalance_every")
    if len(data) <= window_length:
        raise ValueError("the sample must exceed the VAR training window")
    required = [*factor_columns, "RF"]
    missing = set(required).difference(data.columns)
    if missing:
        raise ValueError(f"input data is missing return series: {sorted(missing)}")
    observations = data.loc[:, required].dropna()
    if len(observations) <= window_length:
        raise ValueError("the aligned sample must exceed the VAR training window")

    decision_count = int(np.ceil((len(observations) - window_length) / rebalance_every))
    if stability_reference_path is None:
        reference_path = None
    else:
        reference_path = np.asarray(stability_reference_path, dtype=float)
        if reference_path.shape != (decision_count + 1, len(factor_columns)):
            raise ValueError(
                "stability_reference_path must contain one reference per decision plus the next reference"
            )
        if not np.all(np.isfinite(reference_path)) or np.any(reference_path < 0.0):
            raise ValueError("stability_reference_path must contain finite nonnegative weights")
        if np.any(reference_path.sum(axis=1) > active.maximum_total_factor_weight + 1e-10):
            raise ValueError("stability_reference_path must satisfy the exposure budget")
        reference_steps = np.linalg.norm(np.diff(reference_path, axis=0), axis=1)
        if np.any(reference_steps > active.stability_reference_motion_bound + 1e-10):
            raise ValueError("stability_reference_path exceeds the configured motion bound")
    path_length = active.block_length * active.prediction_blocks
    ewma_decay = float(
        np.exp(np.log(0.5) * rebalance_every / active.ewma_half_life_days)
    )
    state = PortfolioControlState(
        relative_log_wealth=0.0,
        ewma_relative_log_return=0.0,
        factor_weights=np.zeros(len(factor_columns), dtype=float),
    )
    daily_rows: list[dict[str, object]] = []
    decision_rows: list[dict[str, object]] = []
    common_lyapunov_matrix: np.ndarray | None = None
    initial_ewma_error = abs(state.ewma_relative_log_return - active.ewma_target)
    ewma_bound_valid = active.ewma_input_bound is not None
    if reference_path is not None:
        initial_reference = reference_path[0]
    elif active.stability_reference_weights is not None:
        initial_reference = np.asarray(active.stability_reference_weights, dtype=float)
    else:
        initial_reference = benchmark_weights.copy()
    reference = initial_reference.copy()
    initial_joint_error = float(
        np.linalg.norm(state.factor_weights - initial_reference) ** 2
        + initial_ewma_error**2
    )
    joint_iss_valid = active.ewma_input_bound is not None

    for decision_number, decision_index in enumerate(
        range(window_length, len(observations), rebalance_every)
    ):
        stop = min(decision_index + rebalance_every, len(observations))
        history = observations.iloc[decision_index - window_length : decision_index]
        profile = estimate_var_profile(
            history.loc[:, factor_columns],
            history["RF"],
            lag_order=lag_order,
            holding_period=rebalance_every,
            bands=bands,
            spectral_points=window_length,
        )
        market_state = VARMarkovState.from_history(
            history.loc[:, ["RF", *factor_columns]].to_numpy(dtype=float),
            profile.model.lag_order,
        )
        history_state = history.loc[:, ["RF", *factor_columns]].to_numpy(dtype=float)
        if state.var_estimation_window is not None and not np.allclose(
            state.var_estimation_window, history_state, rtol=0.0, atol=1e-12
        ):
            raise RuntimeError("rolling VAR history does not match the Markov controller state")
        state = replace(
            state,
            var_markov_state=market_state,
            var_estimation_window=history_state,
        )
        if stability_certificate is not None:
            stability_certificate.check_model(profile.model)
            vector = market_state.lagged_returns.reshape(-1)
            if np.sqrt(vector @ stability_certificate.matrix @ vector) > stability_certificate.state_radius + 1e-8:
                raise ValueError("current VAR state exceeds the certificate envelope")
        common_lyapunov_margin = np.nan
        if active.enforce_common_var_lyapunov:
            transition = profile.model.companion_matrix
            if profile.model.lag_order != lag_order:
                raise RuntimeError("common VAR certificate requires one fixed lag order")
            if common_lyapunov_matrix is None:
                common_lyapunov_matrix = solve_discrete_lyapunov(
                    transition.T, np.eye(transition.shape[0])
                )
            if common_lyapunov_matrix.shape != transition.shape:
                raise RuntimeError("rolling VAR state dimension changed under the common certificate")
            decrease = common_lyapunov_matrix - transition.T @ common_lyapunov_matrix @ transition
            common_lyapunov_margin = float(np.linalg.eigvalsh(decrease).min())
            if common_lyapunov_margin <= 1e-10:
                raise RuntimeError(
                    "rolling VAR fit violates the common Lyapunov stability certificate"
                )
        paths = profile.model.simulate_paths_from_state(
            market_state,
            path_length,
            scenario_count=scenario_count,
            seed=seed + decision_index,
            condition_on_state=condition_on_state,
        )
        decision_config = active
        if reference_path is not None:
            decision_config = replace(
                active,
                stability_reference_weights=tuple(reference_path[decision_number]),
                next_stability_reference_weights=tuple(reference_path[decision_number + 1]),
            )
        risk_horizons = tuple(horizon for horizon, _ in active.horizon_risk_budget_ratios)
        if equilibrium is not None:
            risk_horizons = tuple(sorted(set(risk_horizons).union(dict(equilibrium.risk_weights))))
        horizon_covariances = estimate_horizon_covariances(
            profile.model,
            risk_horizons,
            bands,
            spectral_points=window_length,
        )
        if equilibrium is not None:
            optimum = equilibrium.target(
                history_state[:, 1:].mean(axis=0), horizon_covariances,
                benchmark_weights, active.maximum_total_factor_weight,
            )
            next_reference = equilibrium.advance(reference, optimum)
            motion = float(np.linalg.norm(next_reference - reference))
            decision_config = replace(
                active, stability_reference_weights=tuple(reference),
                next_stability_reference_weights=tuple(next_reference),
                stability_reference_motion_bound=motion,
            )
        try:
            solution = choose_mpc_weights(
                paths, state, profile.band_covariances, decision_config,
                horizon_covariances=horizon_covariances,
            )
        except (RuntimeError, cp.error.SolverError):
            if safe_action is None:
                raise
            solution = StochasticMPCSolution(
                planned_weights=np.tile(safe_action, (active.prediction_blocks, 1)),
                nonnegative_weight_duals=np.full((active.prediction_blocks, len(factor_columns)), np.nan),
                exposure_budget_duals=np.full(active.prediction_blocks, np.nan),
                objective_value=np.nan,
                status="invariant_benchmark_fallback",
                stability_reference_distance_before=float(np.linalg.norm(state.factor_weights-safe_action)),
                stability_reference_distance_after=0.0,
                stability_reference_motion_bound=0.0,
            )
        weights = solution.first_weights
        control_input = weights - state.factor_weights
        block = observations.iloc[decision_index:stop]
        block_returns = block.loc[:, ["RF", *factor_columns]].to_numpy(dtype=float)
        if stability_certificate is not None:
            stability_certificate.check_observations(
                profile.model, market_state.lagged_returns, block_returns
            )
        (
            next_state,
            portfolio_returns,
            benchmark_returns,
            relative_log_returns,
            transaction_cost_fraction,
        ) = (
            advance_portfolio_state(
                state,
                control_input,
                block_returns,
                benchmark_market_weight=active.benchmark_market_weight,
                ewma_decay=ewma_decay,
                transaction_cost_bps=active.transaction_cost_bps,
            )
        )
        record: dict[str, object] = {
            "date": observations.index[decision_index],
            "lag_order": profile.model.lag_order,
            "companion_spectral_radius": profile.model.spectral_radius,
            "objective_value": solution.objective_value,
            "solver_status": solution.status,
            "stability_reference_distance_before": solution.stability_reference_distance_before,
            "stability_reference_distance_after": solution.stability_reference_distance_after,
            "stability_reference_motion_bound": solution.stability_reference_motion_bound,
            "common_var_lyapunov_margin": common_lyapunov_margin,
            "dual_exposure_budget": float(solution.exposure_budget_duals[0]),
            "relative_log_wealth_before": state.relative_log_wealth,
            "ewma_before": state.ewma_relative_log_return,
            "cash_weight": 1.0 - float(weights.sum()),
            "one_way_turnover": 0.5
            * (
                float(np.abs(control_input).sum())
                + abs(float(control_input.sum()))
            ),
            "transaction_cost_fraction": transaction_cost_fraction,
        }
        record.update(dict(zip(factor_columns, weights)))
        if equilibrium is not None:
            record["reference_motion"] = motion
            for name, raw, old, new in zip(factor_columns, optimum, reference, next_reference):
                record[f"equilibrium_{name}"] = raw
                record[f"reference_before_{name}"] = old
                record[f"reference_after_{name}"] = new
            reference = next_reference
        record.update(var_moments(profile.model, market_state, len(block), common_lyapunov_matrix))
        record["var_metric"] = "common_raw" if common_lyapunov_matrix is not None else "frozen_centered"
        samples = profile.model.simulate_paths_from_state(
            market_state, len(block), scenario_count=moment_scenarios,
            seed=np.random.SeedSequence([seed, decision_index, 1]),
        )
        record.update(tracking_moments(
            samples, weights, benchmark_weights, transaction_cost_fraction,
            state.ewma_relative_log_return - active.ewma_target, active.ewma_target, ewma_decay,
        ))
        if tracking_limits is not None:
            record["ewma_rms_bound"] = tracking_limits.rms(
                initial_ewma_error, ewma_decay, decision_number + 1
            )
            record["ewma_rms_limit"] = tracking_limits.rms(initial_ewma_error, ewma_decay)
            record["forecast_within_moment_limits"] = (
                abs(record["forecast_block_bias"]) <= tracking_limits.bias
                and record["forecast_block_sigma"] <= tracking_limits.sigma
            )
        block_relative_log = float(relative_log_returns.sum())
        ewma_input_deviation = abs(block_relative_log - active.ewma_target)
        if active.ewma_input_bound is not None:
            ewma_bound_valid = ewma_bound_valid and (
                ewma_input_deviation <= active.ewma_input_bound + 1e-12
            )
            blocks_elapsed = decision_number + 1
            ewma_iss_bound = (
                ewma_decay**blocks_elapsed * initial_ewma_error
                + active.ewma_input_bound * (1.0 - ewma_decay**blocks_elapsed)
            )
            record.update(
                {
                    "ewma_input_deviation": ewma_input_deviation,
                    "ewma_input_bound": active.ewma_input_bound,
                    "ewma_iss_bound": ewma_iss_bound,
                    "ewma_iss_bound_valid_so_far": bool(ewma_bound_valid),
                }
            )
            iss_rate, reference_gain, ewma_input_gain = joint_tracking_iss_constants(
                active.stability_contraction,
                ewma_decay,
            )
            disturbance_bound = (
                reference_gain * active.stability_reference_motion_bound**2
                + ewma_input_gain * active.ewma_input_bound**2
            )
            joint_iss_bound = (
                iss_rate**blocks_elapsed * initial_joint_error
                + disturbance_bound
                * (1.0 - iss_rate**blocks_elapsed)
                / (1.0 - iss_rate)
            )
            joint_lyapunov_value = (
                solution.stability_reference_distance_after**2
                + (next_state.ewma_relative_log_return - active.ewma_target) ** 2
            )
            joint_iss_valid = joint_iss_valid and ewma_bound_valid and (
                joint_lyapunov_value <= joint_iss_bound + 1e-10
            )
            record.update(
                {
                    "joint_tracking_lyapunov_value": joint_lyapunov_value,
                    "joint_tracking_iss_bound": joint_iss_bound,
                    "joint_tracking_iss_rate": iss_rate,
                    "joint_tracking_iss_valid_so_far": bool(joint_iss_valid),
                }
            )
        budgets = dict(active.horizon_risk_budget_ratios)
        for horizon in risk_horizons:
            covariance = horizon_covariances[horizon]
            exposure = np.r_[1.0, weights]
            benchmark = np.r_[1.0, benchmark_weights]
            horizon_risk = float(exposure @ covariance @ exposure)
            benchmark_variance = float(benchmark @ covariance @ benchmark)
            record[f"risk_h{horizon}"] = horizon_risk
            record[f"benchmark_risk_h{horizon}"] = benchmark_variance
            if equilibrium is not None:
                ref = np.r_[1.0, next_reference]
                record[f"reference_risk_h{horizon}"] = float(ref @ covariance @ ref)
            if horizon not in budgets:
                continue
            horizon_budget = budgets[horizon] * benchmark_variance
            record[f"risk_budget_h{horizon}"] = horizon_budget
            record[f"risk_margin_h{horizon}"] = horizon_budget - horizon_risk
        record.update(
            {
                f"dual_nonnegative_{factor}": float(dual)
                for factor, dual in zip(factor_columns, solution.nonnegative_weight_duals[0])
            }
        )
        record.update(
            {
                f"control_delta_{factor}": value
                for factor, value in zip(factor_columns, control_input)
            }
        )
        augmented = np.r_[1.0, weights]
        benchmark = np.r_[1.0, benchmark_weights]
        for band, covariance in profile.band_covariances.items():
            risk = float(augmented @ covariance @ augmented)
            benchmark_risk = float(benchmark @ covariance @ benchmark)
            record[f"risk_{band}"] = risk
            record[f"benchmark_risk_{band}"] = benchmark_risk
            record[f"risk_excess_{band}"] = risk - benchmark_risk
            record[f"risk_contribution_{band}_RF"] = float(covariance[0, :] @ augmented)
            factor_contributions = weights * (covariance[1:, :] @ augmented)
            for factor, contribution in zip(factor_columns, factor_contributions):
                record[f"risk_contribution_{band}_{factor}"] = float(contribution)
        cumulative_relative_log = np.cumsum(relative_log_returns)
        for row_index, date in enumerate(block.index):
            daily_rows.append(
                {
                    "date": date,
                    "portfolio_return": portfolio_returns[row_index],
                    "benchmark_return": benchmark_returns[row_index],
                    "relative_log_return": relative_log_returns[row_index],
                    "relative_log_wealth": state.relative_log_wealth
                    + float(cumulative_relative_log[row_index]),
                    "ewma_relative_return": state.ewma_relative_log_return,
                    "portfolio_wealth": np.nan,
                    "benchmark_wealth": np.nan,
                    "relative_wealth": np.nan,
                }
            )
        record["ewma_after"] = next_state.ewma_relative_log_return
        record["relative_log_wealth_after"] = next_state.relative_log_wealth
        if daily_rows:
            daily_rows[-1]["ewma_relative_return"] = next_state.ewma_relative_log_return
        decision_rows.append(record)
        state = next_state

    daily = pd.DataFrame(daily_rows).set_index("date")
    daily["portfolio_wealth"] = np.exp(np.log1p(daily["portfolio_return"]).cumsum())
    daily["benchmark_wealth"] = np.exp(np.log1p(daily["benchmark_return"]).cumsum())
    daily["relative_wealth"] = np.exp(daily["relative_log_return"].cumsum())
    return MPCBacktestResult(daily=daily, decisions=pd.DataFrame(decision_rows).set_index("date"))


def rolling_horizon_returns(daily: pd.DataFrame) -> pd.DataFrame:
    """Return compounded strategy and benchmark performance over rolling horizons."""

    rows = []
    portfolio_log = np.log1p(daily["portfolio_return"])
    benchmark_log = np.log1p(daily["benchmark_return"])
    for label, horizon in EVALUATION_HORIZONS.items():
        portfolio = np.exp(portfolio_log.rolling(horizon).sum()) - 1.0
        benchmark = np.exp(benchmark_log.rolling(horizon).sum()) - 1.0
        relative = np.exp((portfolio_log - benchmark_log).rolling(horizon).sum()) - 1.0
        frame = pd.DataFrame(
            {
                "horizon": label,
                "horizon_days": horizon,
                "portfolio_return": portfolio,
                "benchmark_return": benchmark,
                "relative_return": relative,
            },
            index=daily.index,
        ).dropna()
        rows.append(frame)
    return pd.concat(rows).sort_index()


def comparison_horizon_returns(daily: pd.DataFrame) -> pd.DataFrame:
    """Return rolling compounded outcomes for each compared strategy."""

    rows = []
    benchmark_log = np.log1p(daily["return_60/40"])
    for strategy in ("VAR-MPC", "Rolling optimizer"):
        portfolio_log = np.log1p(daily[f"return_{strategy}"])
        for label, horizon in EVALUATION_HORIZONS.items():
            portfolio = np.exp(portfolio_log.rolling(horizon).sum()) - 1.0
            benchmark = np.exp(benchmark_log.rolling(horizon).sum()) - 1.0
            relative = np.exp((portfolio_log - benchmark_log).rolling(horizon).sum()) - 1.0
            rows.append(
                pd.DataFrame(
                    {
                        "strategy": strategy,
                        "horizon": label,
                        "horizon_days": horizon,
                        "portfolio_return": portfolio,
                        "benchmark_return": benchmark,
                        "relative_return": relative,
                    },
                    index=daily.index,
                ).dropna()
            )
    return pd.concat(rows).sort_index()


def evaluate_result(result: MPCBacktestResult) -> dict[str, float]:
    """Summarize cumulative, rolling, and EWMA performance."""

    daily = result.daily
    rolling = rolling_horizon_returns(daily)
    quarter = rolling.loc[rolling["horizon"] == "3m", "relative_return"]
    years = len(daily) / 252.0
    return {
        "ending_relative_wealth": float(daily["relative_wealth"].iloc[-1]),
        "annualized_relative_log_growth": float(daily["relative_log_return"].sum() / years),
        "share_positive_rolling_3m": float((quarter > 0.0).mean()),
        "rolling_3m_median": float(quarter.median()),
        "rolling_3m_fifth_percentile": float(quarter.quantile(0.05)),
        "minimum_ewma_relative_return": float(daily["ewma_relative_return"].min()),
        "mean_ewma_shortfall": float(np.maximum(-daily["ewma_relative_return"], 0.0).mean()),
    }


def run_strategy_comparison(
    data: pd.DataFrame,
    *,
    lag_order: int = 1,
    window_length: int = DEFAULT_WINDOW,
    rebalance_every: int = DEFAULT_REBALANCE,
    scenario_count: int = DEFAULT_SCENARIOS,
    seed: int = 29,
    condition_on_state: bool = True,
    config: StochasticMPCConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare VAR-MPC with the 60/40 proxy and existing rolling optimizer."""

    active = config or StochasticMPCConfig(block_length=rebalance_every)
    mpc = run_var_mpc(
        data,
        lag_order=lag_order,
        window_length=window_length,
        rebalance_every=rebalance_every,
        scenario_count=scenario_count,
        seed=seed,
        condition_on_state=condition_on_state,
        config=active,
    )
    legacy_daily, legacy_decisions = run_rolling_optimizer(
        data,
        window_length=window_length,
        rebalance_every=rebalance_every,
        cost_rate=active.transaction_cost_bps / 10_000.0,
        config=ControllerConfig(
            turnover_penalty=active.transaction_cost_bps / 10_000.0
        ),
    )
    dates = mpc.daily.index
    baseline = legacy_daily.loc[dates]
    daily = pd.DataFrame(
        {
            "VAR-MPC": mpc.daily["portfolio_return"],
            "Rolling optimizer": baseline["portfolio_return"],
            "60/40": mpc.daily["benchmark_return"],
        },
        index=dates,
    )
    wealth = (1.0 + daily).cumprod()
    relative = wealth.div(wealth["60/40"], axis=0)
    daily = pd.concat(
        [
            daily.add_prefix("return_"),
            wealth.add_prefix("wealth_"),
            relative.add_prefix("relative_wealth_"),
            mpc.daily[["ewma_relative_return"]],
        ],
        axis=1,
    )
    decision_rows = []
    for strategy, frame in (("VAR-MPC", mpc.decisions), ("Rolling optimizer", legacy_decisions)):
        current = frame.loc[frame.index.isin(dates)].copy()
        current.insert(0, "strategy", strategy)
        decision_rows.append(current)
    decisions = pd.concat(decision_rows).sort_index()
    metrics = []
    for name in ("VAR-MPC", "Rolling optimizer"):
        portfolio_log = np.log1p(daily[f"return_{name}"])
        benchmark_log = np.log1p(daily["return_60/40"])
        active_log = portfolio_log - benchmark_log
        years = len(daily) / 252.0
        horizons = rolling_horizon_returns(
            pd.DataFrame(
                {
                    "portfolio_return": np.expm1(portfolio_log),
                    "benchmark_return": np.expm1(benchmark_log),
                    "relative_log_return": active_log,
                    "ewma_relative_return": mpc.daily["ewma_relative_return"],
                },
                index=dates,
            )
        )
        quarter = horizons.loc[horizons["horizon"] == "3m", "relative_return"]
        metrics.append(
            {
                "strategy": name,
                "ending_relative_wealth": float(np.exp(active_log.sum())),
                "annualized_relative_log_growth": float(active_log.sum() / years),
                "share_positive_rolling_3m": float((quarter > 0.0).mean()),
                "rolling_3m_median": float(quarter.median()),
                "rolling_3m_fifth_percentile": float(quarter.quantile(0.05)),
            }
        )
    return daily, decisions, pd.DataFrame(metrics).set_index("strategy")


def evaluate_lag_orders(
    data: pd.DataFrame,
    *,
    orders: tuple[int, ...] = tuple(range(1, DEFAULT_LAGS + 1)),
    window_length: int = DEFAULT_WINDOW,
    rebalance_every: int = DEFAULT_REBALANCE,
    scenario_count: int = 128,
    seed: int = 31,
) -> pd.DataFrame:
    """Compare VAR orders with a constant-mean forecast on rolling origins.

    Each origin fits on the preceding ``window_length`` observations and scores
    21-day and 63-day factor-sum forecasts. Bootstrap intervals check marginal
    forecast coverage. The final test dates must not be passed to this function.
    """

    if window_length < 32 or rebalance_every < 1 or scenario_count < 20:
        raise ValueError("forecast-validation settings are invalid")
    if not orders or any(order < 1 for order in orders):
        raise ValueError("orders must contain positive VAR lag orders")
    series = data.loc[:, ["RF", *FACTORS]].dropna().to_numpy(dtype=float)
    max_horizon = 3 * rebalance_every
    if series.shape[0] <= window_length + max_horizon:
        raise ValueError("validation data must exceed the training window and forecast horizon")
    rng = np.random.default_rng(seed)
    horizons = {"21d": rebalance_every, "63d": max_horizon}
    output: dict[int, dict[str, list[float]]] = {
        order: {
            **{f"mse_{label}": [] for label in horizons},
            **{f"coverage90_{label}": [] for label in horizons},
            "bic": [],
            "stable": [],
        }
        for order in (0, *orders)
    }

    for origin in range(window_length, series.shape[0] - max_horizon + 1, rebalance_every):
        history = series[origin - window_length : origin]
        actual = series[origin : origin + max_horizon]
        mean = history.mean(axis=0)
        centered = history - mean
        for order in (0, *orders):
            if order == 0:
                forecast = np.repeat(mean[None, :], max_horizon, axis=0)
                sampled = centered[rng.integers(0, centered.shape[0], size=(scenario_count, max_horizon))]
                paths = forecast[None, :, :] + sampled
                q = np.cov(centered, rowvar=False, ddof=1)
                sign, logdet = np.linalg.slogdet(q)
                parameter_count = series.shape[1] + series.shape[1] * (series.shape[1] + 1) / 2
                effective_count = history.shape[0]
            else:
                try:
                    model = fit_var(history, order, names=("RF", *FACTORS))
                except (ValueError, np.linalg.LinAlgError):
                    continue
                output[order]["stable"].append(float(model.is_stable))
                if not model.is_stable:
                    continue
                forecast = model.forecast_mean_path(history, max_horizon)
                paths = model.simulate_paths(
                    history,
                    max_horizon,
                    scenario_count=scenario_count,
                    seed=seed + origin * 101 + order,
                )
                q = model.innovation_covariance
                sign, logdet = np.linalg.slogdet(q)
                parameter_count = series.shape[1] * (1 + series.shape[1] * order)
                parameter_count += series.shape[1] * (series.shape[1] + 1) / 2
                effective_count = history.shape[0] - order
            if sign <= 0 or not np.isfinite(logdet):
                continue
            output[order]["bic"].append(
                float(effective_count * logdet + parameter_count * np.log(effective_count))
            )
            for label, horizon in horizons.items():
                prediction_sum = forecast[:horizon].sum(axis=0)
                actual_sum = actual[:horizon].sum(axis=0)
                errors = prediction_sum - actual_sum
                scale = np.maximum(history.std(axis=0, ddof=1) * np.sqrt(horizon), 1e-12)
                output[order][f"mse_{label}"].append(float(np.mean((errors / scale) ** 2)))
                path_sums = paths[:, :horizon, :].sum(axis=1)
                lower, upper = np.quantile(path_sums, [0.05, 0.95], axis=0)
                covered = (actual_sum >= lower) & (actual_sum <= upper)
                output[order][f"coverage90_{label}"].append(float(np.mean(covered)))

    rows = []
    for order, scores in output.items():
        if not scores["mse_21d"]:
            continue
        rows.append(
            {
                "lag_order": order,
                "mean_scaled_mse_21d": float(np.mean(scores["mse_21d"])),
                "mean_scaled_mse_63d": float(np.mean(scores["mse_63d"])),
                "coverage90_21d": float(np.mean(scores["coverage90_21d"])),
                "coverage90_63d": float(np.mean(scores["coverage90_63d"])),
                "mean_bic": float(np.mean(scores["bic"])),
                "stable_fit_share": 1.0 if order == 0 else float(np.mean(scores["stable"])),
                "forecast_origins": len(scores["mse_21d"]),
            }
        )
    return pd.DataFrame(rows).set_index("lag_order").sort_index()


def tune_penalties(
    validation_data: pd.DataFrame,
    *,
    lag_order: int,
    risk_penalties: tuple[float, ...],
    shortfall_penalties: tuple[float, ...],
    window_length: int = DEFAULT_WINDOW,
    scenario_count: int = DEFAULT_SCENARIOS,
    seed: int = 37,
    condition_on_state: bool = True,
    ewma_target: float = 0.0,
    transaction_cost_bps: float = 10.0,
    horizon_risk_budget_ratios: tuple[tuple[int, float], ...] = (),
    ewma_input_bound: float | None = None,
    enforce_common_var_lyapunov: bool = False,
    maximum_one_way_turnover: float | None = None,
    minimum_expected_first_block_relative_log_growth: float | None = None,
) -> pd.DataFrame:
    """Evaluate a risk and EWMA penalty grid on a validation-only data slice."""

    rows = []
    for risk_penalty in risk_penalties:
        for shortfall_penalty in shortfall_penalties:
            config = StochasticMPCConfig(
                risk_penalty=risk_penalty,
                shortfall_penalty=shortfall_penalty,
                ewma_target=ewma_target,
                transaction_cost_bps=transaction_cost_bps,
                horizon_risk_budget_ratios=horizon_risk_budget_ratios,
                ewma_input_bound=ewma_input_bound,
                enforce_common_var_lyapunov=enforce_common_var_lyapunov,
                maximum_one_way_turnover=maximum_one_way_turnover,
                minimum_expected_first_block_relative_log_growth=(
                    minimum_expected_first_block_relative_log_growth
                ),
            )
            result = run_var_mpc(
                validation_data,
                lag_order=lag_order,
                window_length=window_length,
                scenario_count=scenario_count,
                seed=seed,
                condition_on_state=condition_on_state,
                config=config,
            )
            metrics = evaluate_result(result)
            row = {
                "risk_penalty": risk_penalty,
                "shortfall_penalty": shortfall_penalty,
                **metrics,
            }
            for band in CONTROL_BANDS:
                excess = result.decisions[f"risk_excess_{band}"]
                row[f"share_over_benchmark_{band}"] = float((excess > 0.0).mean())
                row[f"mean_risk_excess_{band}"] = float(excess.mean())
            rows.append(row)
    return pd.DataFrame(rows).set_index(["risk_penalty", "shortfall_penalty"])


def main() -> None:
    """Validate the VAR and run its MPC on a later test period."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/real_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/coursework"))
    parser.add_argument("--start", default="1963-07-01")
    parser.add_argument("--window-length", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--validation-days", type=int, default=1260)
    parser.add_argument("--scenario-count", type=int, default=DEFAULT_SCENARIOS)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--risk-penalty", type=float, default=1.0)
    parser.add_argument("--shortfall-penalty", type=float, default=1.0)
    parser.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=10.0,
        help="cost in basis points per unit of one-way turnover",
    )
    parser.add_argument(
        "--ewma-target",
        type=float,
        default=0.0,
        help="target relative log return per rebalance block",
    )
    parser.add_argument(
        "--ewma-input-bound",
        type=float,
        default=None,
        help="assumed bound on absolute block-return deviation from the EWMA target",
    )
    parser.add_argument(
        "--horizon-risk-budget",
        type=float,
        nargs=2,
        action="append",
        default=[],
        metavar=("DAYS", "BENCHMARK_RATIO"),
        help="hard risk limit for a holding horizon, as a ratio of benchmark variance",
    )
    parser.add_argument(
        "--enforce-common-var-lyapunov",
        action="store_true",
        help="reject rolling VAR fits that fail a common Lyapunov certificate",
    )
    parser.add_argument(
        "--max-one-way-turnover",
        type=float,
        default=None,
        help="hard upper bound on one-way turnover per planned block",
    )
    parser.add_argument(
        "--min-expected-first-block-relative-log-growth",
        type=float,
        default=None,
        help="hard lower bound on scenario-average relative log growth in the first block",
    )
    parser.add_argument("--risk-grid", type=float, nargs="+", default=[0.0, 0.1, 1.0, 10.0])
    parser.add_argument("--shortfall-grid", type=float, nargs="+", default=[0.0, 0.1, 1.0, 10.0])
    args = parser.parse_args()

    horizon_risk_budget_ratios = []
    for horizon_value, ratio in args.horizon_risk_budget:
        if not horizon_value.is_integer():
            raise ValueError("horizon risk budget days must be an integer")
        horizon_risk_budget_ratios.append((int(horizon_value), float(ratio)))
    horizon_risk_budget_ratios = tuple(horizon_risk_budget_ratios)

    data = download_fama_french_daily(args.cache_dir).loc[args.start:]
    validation_end = args.window_length + args.validation_days
    test_history_start = args.validation_days
    if validation_end + DEFAULT_REBALANCE >= len(data):
        raise ValueError("data must contain training, validation, and a later test period")
    validation_data = data.iloc[:validation_end]
    test_data = data.iloc[test_history_start:]
    lag_scores = evaluate_lag_orders(
        validation_data,
        window_length=args.window_length,
        rebalance_every=DEFAULT_REBALANCE,
        scenario_count=args.scenario_count,
        seed=args.seed + 1,
    )
    stable_candidates = lag_scores.loc[lag_scores.index > 0]
    if stable_candidates.empty:
        raise RuntimeError("no stable VAR order produced validation forecasts")
    lag_order = int(stable_candidates["mean_scaled_mse_63d"].idxmin())
    conditional_mean = bool(
        stable_candidates.loc[lag_order, "mean_scaled_mse_63d"]
        < lag_scores.loc[0, "mean_scaled_mse_63d"]
    )
    penalty_scores = tune_penalties(
        validation_data,
        lag_order=lag_order,
        risk_penalties=tuple(args.risk_grid),
        shortfall_penalties=tuple(args.shortfall_grid),
        window_length=args.window_length,
        scenario_count=args.scenario_count,
        seed=args.seed + 2,
        condition_on_state=conditional_mean,
        ewma_target=args.ewma_target,
        transaction_cost_bps=args.transaction_cost_bps,
        horizon_risk_budget_ratios=horizon_risk_budget_ratios,
        ewma_input_bound=args.ewma_input_bound,
        enforce_common_var_lyapunov=args.enforce_common_var_lyapunov,
        maximum_one_way_turnover=args.max_one_way_turnover,
        minimum_expected_first_block_relative_log_growth=(
            args.min_expected_first_block_relative_log_growth
        ),
    )
    config = StochasticMPCConfig(
        block_length=DEFAULT_REBALANCE,
        risk_penalty=args.risk_penalty,
        shortfall_penalty=args.shortfall_penalty,
        ewma_target=args.ewma_target,
        transaction_cost_bps=args.transaction_cost_bps,
        horizon_risk_budget_ratios=horizon_risk_budget_ratios,
        ewma_input_bound=args.ewma_input_bound,
        enforce_common_var_lyapunov=args.enforce_common_var_lyapunov,
        maximum_one_way_turnover=args.max_one_way_turnover,
        minimum_expected_first_block_relative_log_growth=(
            args.min_expected_first_block_relative_log_growth
        ),
    )
    comparison_daily, comparison_decisions, comparison_metrics = run_strategy_comparison(
        test_data,
        lag_order=lag_order,
        window_length=args.window_length,
        scenario_count=args.scenario_count,
        seed=args.seed,
        condition_on_state=conditional_mean,
        config=config,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lag_scores.to_csv(args.output_dir / "var_lag_validation.csv")
    penalty_scores.to_csv(args.output_dir / "var_penalty_validation.csv")
    comparison_daily.to_csv(args.output_dir / "var_mpc_comparison_daily.csv")
    comparison_decisions.to_csv(args.output_dir / "var_mpc_comparison_decisions.csv")
    comparison_metrics.to_csv(args.output_dir / "var_mpc_comparison_metrics.csv")
    horizon_table = comparison_horizon_returns(comparison_daily)
    horizon_table.to_csv(
        args.output_dir / "var_mpc_comparison_horizons.csv"
    )
    hindsight_regret = evaluate_hindsight_regret(
        test_data,
        comparison_decisions,
        lag_order=lag_order,
        window_length=args.window_length,
        config=config,
    )
    hindsight_regret.to_csv(args.output_dir / "var_mpc_hindsight_regret.csv")
    initial_history = test_data.iloc[: args.window_length]
    initial_profile = estimate_var_profile(
        initial_history.loc[:, list(FACTORS)],
        initial_history["RF"],
        lag_order=lag_order,
        holding_period=DEFAULT_REBALANCE,
        bands=CONTROL_BANDS,
        spectral_points=args.window_length,
    )
    regret_convergence = simulate_regret_convergence(
        initial_profile,
        initial_history,
        config=config,
        scenario_count=args.scenario_count,
        replicate_count=8,
        episode_count=64,
        seed=args.seed + 372,
    )
    regret_convergence.to_csv(args.output_dir / "var_mpc_regret_convergence.csv")
    table_paths = write_var_tables(
        args.output_dir,
        ewma_target=args.ewma_target,
    )
    figure_paths = write_var_figures(
        args.output_dir / "figures",
        comparison_daily,
        comparison_decisions,
        horizon_table,
        lag_scores,
        penalty_scores,
        initial_profile,
        initial_history,
    )
    figure_paths.extend(
        write_regret_convergence_figure(
            args.output_dir / "figures",
            regret_convergence,
        )
    )
    settings = {
        "factors": FACTORS,
        "forecast_series": ["RF", *FACTORS],
        "benchmark": "RF + 0.60 * (Mkt-RF)",
        "gross_portfolio_return": "RF + factor_weights.T @ factor_excess_returns",
        "transaction_cost_model": (
            "transaction_cost_bps per unit of one-way turnover at block start"
        ),
        "benchmark_cost_model": "frictionless 60/40 reference",
        "state_transition": f"causal VAR({lag_order}) fit on the trailing window",
        "selected_lag_order": lag_order,
        "conditional_mean_forecast": conditional_mean,
        "spectral_risk": "VAR transfer function and innovation covariance",
        "frequency_bands_period_days": CONTROL_BANDS,
        "rebalance_every_days": DEFAULT_REBALANCE,
        "prediction_horizon_days": DEFAULT_REBALANCE * config.prediction_blocks,
        "training_window_days": args.window_length,
        "validation_days": args.validation_days,
        "validation_end": str(validation_data.index[-1].date()),
        "test_start": str(test_data.index[args.window_length].date()),
        "risk_penalty": args.risk_penalty,
        "shortfall_penalty": args.shortfall_penalty,
        "ewma_target_relative_log_return_per_block": args.ewma_target,
        "ewma_input_bound_relative_log_deviation": args.ewma_input_bound,
        "joint_tracking_iss_bound": (
            "conditional on every realized block input satisfying ewma_input_bound"
            if args.ewma_input_bound is not None
            else None
        ),
        "horizon_risk_budget_ratios": horizon_risk_budget_ratios,
        "stability_contraction": config.stability_contraction,
        "stability_reference_motion_bound": config.stability_reference_motion_bound,
        "transaction_cost_bps_per_one_way_turnover": args.transaction_cost_bps,
        "validation_risk_penalties": args.risk_grid,
        "validation_shortfall_penalties": args.shortfall_grid,
        "scenario_count": args.scenario_count,
        "seed": args.seed,
        "hindsight_regret_episode_days": DEFAULT_REBALANCE * config.prediction_blocks,
        "hindsight_regret_episode_count": len(hindsight_regret),
        "regret_simulation_model": "frozen pre-test VAR and spectral covariance",
        "regret_simulation_replicates": 8,
        "regret_simulation_episodes_per_replicate": 64,
        "ewma_half_life_days": config.ewma_half_life_days,
        "risk_free_cash_weight": "one minus the sum of factor weights",
        "weights_start_at": 0.0,
        "wealth_start_at": 1.0,
        "figure_files": [path.name for path in figure_paths],
        "table_files": [path.name for path in table_paths],
    }
    (args.output_dir / "var_mpc_run_settings.json").write_text(json.dumps(settings, indent=2))
    print(f"Wrote VAR-MPC outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
