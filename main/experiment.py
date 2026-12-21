"""Run the causal spectral controller for factor return weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from main.controller import ControllerConfig, choose_weights
from main.model import DEFAULT_BANDS, estimate_risk_profile
from multihorizon_control.real_data import download_fama_french_daily

FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
REPORT_HORIZONS = (1, 21, 63, 252)


def run_experiment(
    data: pd.DataFrame,
    *,
    window_length: int = 2520,
    rebalance_every: int = 21,
    cost_rate: float = 0.001,
    config: ControllerConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-estimate weights before each block and record causal daily returns."""

    if window_length < 4 or rebalance_every < 1 or cost_rate < 0:
        raise ValueError("window length, rebalance interval, and cost rate are invalid")
    if config is None:
        config = ControllerConfig(turnover_penalty=cost_rate)
    data = data.loc[:, [*FACTORS, "RF"]].dropna()
    returns: list[dict[str, object]] = []
    decisions: list[dict[str, object]] = []
    previous = np.zeros(len(FACTORS))
    for decision_index in range(window_length, len(data), rebalance_every):
        history = data.iloc[decision_index - window_length:decision_index]
        profile = estimate_risk_profile(history.loc[:, FACTORS], history["RF"])
        weights = choose_weights(
            profile, previous, config, holding_period=rebalance_every
        )
        weight_change = weights - previous
        traded = 0.5 * (
            float(np.abs(weight_change).sum()) + abs(float(weight_change.sum()))
        )
        stop = min(decision_index + rebalance_every, len(data))
        block = data.iloc[decision_index:stop]
        cost = cost_rate * traded
        for offset, (date, row) in enumerate(block.iterrows()):
            portfolio = float(row["RF"] + weights @ row.loc[list(FACTORS)].to_numpy())
            benchmark = float(row["RF"] + config.benchmark_market_weight * row["Mkt-RF"])
            if offset == 0:
                portfolio = (1.0 - cost) * (1.0 + portfolio) - 1.0
            record: dict[str, object] = {
                "date": date,
                "risk_free_return": float(row["RF"]),
                "portfolio_return": portfolio,
                "benchmark_return": benchmark,
                "active_return": portfolio - benchmark,
            }
            returns.append(record)
        risk_record: dict[str, object] = {
            "date": data.index[decision_index],
            "turnover": traded,
            "cost": cost,
            "cash_weight": 1.0 - float(weights.sum()),
        }
        risk_record.update(dict(zip(FACTORS, weights)))
        for horizon, matrix in profile.horizon_covariances.items():
            risk_record[f"total_variance_{horizon}d"] = float(
                np.r_[1.0, weights] @ matrix @ np.r_[1.0, weights]
            )
            factor_covariance = matrix[1:, 1:]
            risk_record[f"factor_variance_{horizon}d"] = float(weights @ factor_covariance @ weights)
            for factor, contribution in zip(FACTORS, weights * (factor_covariance @ weights)):
                risk_record[f"factor_contribution_{horizon}d_{factor}"] = float(contribution)
        for band, matrix in profile.band_covariances.items():
            risk_record[f"total_variance_band_{band}"] = float(
                np.r_[1.0, weights] @ matrix @ np.r_[1.0, weights]
            )
            factor_covariance = matrix[1:, 1:]
            risk_record[f"factor_variance_band_{band}"] = float(weights @ factor_covariance @ weights)
            for factor, contribution in zip(FACTORS, weights * (factor_covariance @ weights)):
                risk_record[f"factor_contribution_band_{band}_{factor}"] = float(contribution)
        decisions.append(risk_record)
        previous = weights
    daily = pd.DataFrame(returns).set_index("date")
    daily["portfolio_wealth"] = (1.0 + daily["portfolio_return"]).cumprod()
    daily["benchmark_wealth"] = (1.0 + daily["benchmark_return"]).cumprod()
    daily["relative_wealth"] = daily["portfolio_wealth"] / daily["benchmark_wealth"]
    return daily, pd.DataFrame(decisions).set_index("date")


def horizon_returns(daily: pd.DataFrame) -> pd.DataFrame:
    """Return matched overlapping compounded results for the report horizons."""

    rows: list[pd.DataFrame] = []
    for horizon in REPORT_HORIZONS:
        portfolio_growth = (1.0 + daily["portfolio_return"]).rolling(horizon).apply(np.prod, raw=True)
        benchmark_growth = (1.0 + daily["benchmark_return"]).rolling(horizon).apply(np.prod, raw=True)
        frame = pd.DataFrame(
            {
                "horizon_days": horizon,
                "portfolio_return": portfolio_growth - 1.0,
                "benchmark_return": benchmark_growth - 1.0,
                "relative_return": portfolio_growth / benchmark_growth - 1.0,
            },
            index=daily.index,
        ).dropna()
        rows.append(frame)
    return pd.concat(rows).sort_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/real_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/coursework"))
    parser.add_argument("--start", default="1963-07-01")
    parser.add_argument("--window-length", type=int, default=2520)
    parser.add_argument("--rebalance-every", type=int, default=21)
    parser.add_argument("--cost-rate", type=float, default=0.001)
    args = parser.parse_args()
    frame = download_fama_french_daily(args.cache_dir).loc[args.start:]
    config = ControllerConfig(turnover_penalty=args.cost_rate)
    daily, decisions = run_experiment(
        frame,
        window_length=args.window_length,
        rebalance_every=args.rebalance_every,
        cost_rate=args.cost_rate,
        config=config,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output_dir / "daily_returns_and_wealth.csv")
    decisions.to_csv(args.output_dir / "decisions_and_spectral_risk.csv")
    horizon_returns(daily).to_csv(args.output_dir / "horizon_returns.csv")
    (args.output_dir / "run_settings.json").write_text(json.dumps({
        "factors": FACTORS, "benchmark": "RF + 0.60 * (Mkt-RF)",
        "portfolio_return": "RF + x.T @ factor_excess_returns",
        "cash_return": "RF", "risk_measure": "augmented spectral covariance variance",
        "bands_period_days": {
            "low": [64, "and above"],
            "medium": [16, "to below 64"],
            "high": [2, "to below 16"],
        },
        "risk_horizons_days": [1, 21, 63, 252], "shrinkage": 0.0,
        "return_units": "daily decimal returns", "window_length": args.window_length,
        "rebalance_every": args.rebalance_every, "cost_rate": args.cost_rate,
        "objective": "holding-block expected return and risk utility minus one turnover cost",
        "controller": config.__dict__, "wealth_start": 1.0,
        "accounting": "constant target weights within each block; frictionless intra-block rebalancing",
    }, indent=2))
    print(f"Wrote {len(daily)} daily observations and {len(decisions)} decisions to {args.output_dir}")


if __name__ == "__main__":
    main()
