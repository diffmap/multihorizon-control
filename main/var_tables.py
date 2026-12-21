"""Write LaTeX tables for the VAR-MPC paper."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _write_table(
    frame: pd.DataFrame,
    path: Path,
    digits: int = 3,
    *,
    integer_columns: tuple[str, ...] = (),
) -> None:
    """Write one compact LaTeX table from a numeric frame."""

    path.parent.mkdir(parents=True, exist_ok=True)
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_numeric_dtype(formatted[column]):
            if column in integer_columns:
                formatted[column] = formatted[column].map(
                    lambda value: "--" if pd.isna(value) else f"{value:.0f}"
                )
            else:
                formatted[column] = formatted[column].map(
                    lambda value: "--" if pd.isna(value) else f"{value:.{digits}f}"
                )
    column_format = "".join(
        "r" if pd.api.types.is_numeric_dtype(frame[column]) else "l"
        for column in frame.columns
    )
    latex = formatted.to_latex(
        index=False,
        escape=True,
        na_rep="--",
        column_format=column_format,
    )
    latex = latex.replace(
        r"\begin{tabular}{",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}",
    ).replace(r"\end{tabular}", r"\end{tabular*}")
    path.write_text(latex + "\n")


def write_var_tables(
    output_dir: str | Path,
    *,
    ewma_target: float = 0.0,
    bound_tolerance: float = 1e-4,
) -> list[Path]:
    """Create concise performance, validation, and regret tables."""

    output = Path(output_dir)
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(output / "var_mpc_comparison_metrics.csv", index_col=0)
    horizons = pd.read_csv(output / "var_mpc_comparison_horizons.csv", index_col=0)
    decisions = pd.read_csv(output / "var_mpc_comparison_decisions.csv", index_col=0)
    lag_scores = pd.read_csv(output / "var_lag_validation.csv", index_col=0)
    penalties = pd.read_csv(output / "var_penalty_validation.csv", index_col=[0, 1])
    regrets = pd.read_csv(output / "var_mpc_hindsight_regret.csv", index_col=0)

    paths = []
    metric_columns = [
        "ending_relative_wealth",
        "annualized_relative_log_growth",
        "share_positive_rolling_3m",
        "rolling_3m_median",
        "rolling_3m_fifth_percentile",
    ]
    metric_table = metrics[metric_columns].rename(
        columns={
            "ending_relative_wealth": "End wealth (x)",
            "annualized_relative_log_growth": "Annual log growth (%)",
            "share_positive_rolling_3m": "3m positive (%)",
            "rolling_3m_median": "3m median (%)",
            "rolling_3m_fifth_percentile": "3m 5th pct. (%)",
        }
    )
    metric_table["Annual log growth (%)"] *= 100.0
    metric_table["3m median (%)"] *= 100.0
    metric_table["3m 5th pct. (%)"] *= 100.0
    metric_table["3m positive (%)"] *= 100.0
    metric_table.index.name = "Strategy"
    metric_table = metric_table.reset_index()
    _write_table(metric_table, tables / "var_strategy_metrics.tex")
    paths.append(tables / "var_strategy_metrics.tex")

    horizon_rows = []
    for (strategy, horizon), group in horizons.groupby(["strategy", "horizon"]):
        values = group["relative_return"].dropna()
        horizon_rows.append(
            {
                "Strategy": strategy,
                "Horizon": horizon,
                "Median (%)": 100.0 * values.median(),
                "5th percentile (%)": 100.0 * values.quantile(0.05),
                "Share positive": (values > 0.0).mean(),
            }
        )
    horizon_table = pd.DataFrame(horizon_rows).set_index(["Strategy", "Horizon"])
    horizon_order = {label: index for index, label in enumerate(("3m", "1y", "3y", "5y", "10y"))}
    horizon_table["_order"] = [horizon_order[label] for _, label in horizon_table.index]
    horizon_table = horizon_table.sort_values("_order").drop(columns="_order")
    horizon_table["Share positive"] *= 100.0
    horizon_table = horizon_table.rename(
        columns={
            "5th percentile (%)": "5th pct. (%)",
            "Share positive": "Positive (%)",
        }
    ).reset_index()
    _write_table(horizon_table, tables / "var_horizon_metrics.tex")
    paths.append(tables / "var_horizon_metrics.tex")

    lag_scores = lag_scores.rename(
        columns={
            "mean_scaled_mse_21d": "Scaled MSE 21d",
            "mean_scaled_mse_63d": "Scaled MSE 63d",
            "coverage90_21d": "Cover 90 21d",
            "coverage90_63d": "Cover 90 63d",
            "mean_bic": "BIC per observation",
            "stable_fit_share": "Stable share",
            "forecast_origins": "Origins",
        }
    )
    lag_scores["BIC per observation"] = lag_scores["BIC per observation"] / (
        2520 - lag_scores.index.to_series().clip(lower=1)
    )
    lag_scores = lag_scores[
        ["Scaled MSE 63d", "Cover 90 63d", "Stable share", "Origins"]
    ]
    lag_scores = lag_scores.rename(
        columns={
            "Scaled MSE 63d": "63d scaled MSE",
            "Cover 90 63d": "90% coverage (%)",
            "Stable share": "Stable (%)",
            "Origins": "Origins",
        }
    )
    lag_scores["90% coverage (%)"] *= 100.0
    lag_scores["Stable (%)"] *= 100.0
    lag_scores.index.name = "VAR order"
    lag_scores = lag_scores.reset_index()
    _write_table(
        lag_scores,
        tables / "var_lag_validation.tex",
        integer_columns=("VAR order", "Origins"),
    )
    paths.append(tables / "var_lag_validation.tex")
    penalties = penalties[
        [
            "annualized_relative_log_growth",
            "rolling_3m_median",
            "rolling_3m_fifth_percentile",
            "share_positive_rolling_3m",
            "mean_risk_excess_annual",
            "mean_risk_excess_multi_year",
        ]
    ].rename(
        columns={
            "annualized_relative_log_growth": "Annual rel. growth (%)",
            "rolling_3m_median": "3m median (%)",
            "rolling_3m_fifth_percentile": "3m 5th pct. (%)",
            "share_positive_rolling_3m": "Share 3m positive",
            "mean_risk_excess_annual": "Annual risk excess",
            "mean_risk_excess_multi_year": "Multi-year risk excess",
        }
    )
    penalties["Annual rel. growth (%)"] *= 100.0
    penalties["3m median (%)"] *= 100.0
    penalties["3m 5th pct. (%)"] *= 100.0
    penalties["Share 3m positive"] *= 100.0
    penalties["Annual risk excess"] *= 1_000_000.0
    penalties["Multi-year risk excess"] *= 1_000_000.0
    penalties.index.names = ["Risk penalty", "EWMA penalty"]
    penalties = penalties.reset_index()
    penalties = penalties.rename(
        columns={
            "Annual rel. growth (%)": "Annual growth",
            "3m median (%)": "3m median",
            "3m 5th pct. (%)": "3m p5",
            "Share 3m positive": "3m positive",
            "Annual risk excess": "Annual risk delta",
            "Multi-year risk excess": "Long risk delta",
            "Risk penalty": "Risk",
            "EWMA penalty": "EWMA",
        }
    )
    _write_table(penalties, tables / "var_penalty_validation.tex")
    paths.append(tables / "var_penalty_validation.tex")

    factors = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    mpc_decisions = decisions[decisions["strategy"] == "VAR-MPC"]
    total_weight = mpc_decisions[factors].sum(axis=1)
    activity_rows = [
        {
            "Class": "Hard bound",
            "Condition": "Total exposure cap",
            "Share of decisions (%)": 100.0
            * float((total_weight >= 1.0 - bound_tolerance).mean()),
        }
    ]
    activity_rows.extend(
        {
            "Class": "Hard bound",
            "Condition": f"{factor} lower bound",
            "Share of decisions (%)": 100.0
            * float((mpc_decisions[factor] <= bound_tolerance).mean()),
        }
        for factor in factors
    )
    activity_rows.append(
        {
            "Class": "Soft target",
            "Condition": "EWMA below target",
            "Share of decisions (%)": 100.0
            * float((mpc_decisions["ewma_after"] < ewma_target).mean()),
        }
    )
    activity_rows.extend(
        {
            "Class": "Soft penalty",
            "Condition": f"{band} risk above benchmark",
            "Share of decisions (%)": 100.0
            * float((mpc_decisions[f"risk_excess_{band}"] > 0.0).mean()),
        }
        for band in ("weekly", "monthly", "quarterly", "annual", "multi_year")
    )
    activity = pd.DataFrame(activity_rows).set_index("Condition")
    activity.to_csv(output / "var_constraint_activity.csv")

    dual_columns = ["dual_exposure_budget", *(f"dual_nonnegative_{factor}" for factor in factors)]
    dual_labels = ["Total exposure cap", *(f"{factor} lower bound" for factor in factors)]
    dual_rows = []
    for column, label in zip(dual_columns, dual_labels):
        values = mpc_decisions[column].dropna()
        dual_rows.append(
            {
                "Constraint": label,
                "Mean": values.mean(),
                "Median": values.median(),
                "90th percentile": values.quantile(0.90),
                "Positive share (%)": 100.0 * float((values > 1e-8).mean()),
            }
        )
    dual_table = pd.DataFrame(dual_rows).set_index("Constraint")
    dual_table.to_csv(output / "var_constraint_duals.csv")

    regret_summary = pd.DataFrame(
        [
            {
                "Sample": "Historical test",
                "Episodes": len(regrets),
                "Mean": regrets["regret"].mean(),
                "Median": regrets["regret"].median(),
                "90th pct.": regrets["regret"].quantile(0.90),
                "Maximum": regrets["regret"].max(),
            }
        ]
    ).rename(columns={"Mean": "Mean regret", "Median": "Median regret"})
    _write_table(
        regret_summary,
        tables / "var_mpc_hindsight_regret.tex",
        digits=5,
        integer_columns=("Episodes",),
    )
    paths.append(tables / "var_mpc_hindsight_regret.tex")
    return paths
