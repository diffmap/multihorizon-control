"""Create paper figures for the VAR spectral MPC experiment."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from main.experiment import FACTORS
from main.model import FactorVARProfile


def _save(fig: plt.Figure, output: Path, name: str) -> None:
    """Save one figure in vector and raster formats, then close it."""

    fig.savefig(output / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_controller_structure_figure(output_dir: str | Path) -> list[Path]:
    """Draw the implemented forecast, shared-plan MPC, and feedback structure."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x: float, y: float, width: float, height: float, title: str, detail: str, color: str) -> None:
        ax.text(
            x + width / 2,
            y + height / 2,
            f"{title}\n{detail}",
            ha="center",
            va="center",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": color, "edgecolor": "#34495e"},
        )

    def arrow(start: tuple[float, float], end: tuple[float, float], label: str = "") -> None:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#34495e"})
        if label:
            ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.16, label, ha="center", fontsize=8)

    box(0.3, 3.0, 2.1, 1.1, "Observed returns", "RF and six factors", "#eaf2f8")
    box(3.1, 3.0, 2.4, 1.1, "Rolling VAR", "63-day scenarios; band risk", "#eaf2f8")
    box(6.1, 3.0, 2.2, 1.1, "Shared-plan MPC", "3 blocks; optimize weights", "#fef5e7")
    box(8.9, 3.0, 1.8, 1.1, "Allocation", "apply first 21-day block", "#e8f8f5")
    box(8.9, 0.7, 1.8, 1.1, "Return proxy", "factor weights + RF", "#e8f8f5")
    box(6.1, 0.7, 2.2, 1.1, "Portfolio state and output", "$q$: relative wealth (reported)\n$m$: EWMA return\n$w$: current weights", "#f4ecf7")
    arrow((2.4, 3.55), (3.1, 3.55), "fit")
    arrow((5.5, 3.55), (6.1, 3.55), "forecast")
    arrow((8.3, 3.55), (8.9, 3.55), "$w_{k+1}$")
    arrow((9.8, 3.0), (9.8, 1.8), "apply weights")
    arrow((8.9, 1.25), (8.3, 1.25), "update")
    arrow((7.2, 1.8), (7.2, 3.0))
    ax.text(7.4, 2.4, "$m_k,w_k$ feedback", ha="left", va="center", fontsize=8)
    ax.text(5.5, 4.55, "Exogenous return model and closed-loop allocation", ha="center", fontsize=13, weight="bold")
    ax.text(5.5, 0.15, "The policy uses $m$ and $w$. The state $q$ records relative wealth. Weights do not change VAR dynamics.", ha="center", fontsize=9)
    _save(fig, output, "controller_structure")
    return [output / "controller_structure.pdf", output / "controller_structure.png"]


def write_controller_state_figure(
    output_dir: str | Path,
    daily: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    block_length: int = 21,
    ewma_half_life: float = 63.0,
) -> list[Path]:
    """Plot the realized relative-wealth and EWMA state path and its phase plane."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    relative_daily = np.log1p(daily["return_VAR-MPC"].to_numpy(dtype=float)) - np.log1p(
        daily["return_60/40"].to_numpy(dtype=float)
    )
    block_count = len(relative_daily) // block_length
    block_returns = relative_daily[: block_count * block_length].reshape(block_count, block_length).sum(axis=1)
    q = np.r_[0.0, np.cumsum(block_returns)]
    rho = 2.0 ** (-block_length / ewma_half_life)
    m = np.zeros(block_count + 1)
    for index, value in enumerate(block_returns):
        m[index + 1] = rho * m[index] + (1.0 - rho) * value
    dates = pd.DatetimeIndex(pd.to_datetime(decisions.index[:block_count]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].plot(dates, q[1:], label="$q_k$: relative log wealth", color="#1b4f72", linewidth=1.3)
    axes[0].plot(dates, m[1:], label="$m_k$: EWMA state", color="#b9770e", linewidth=1.1)
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("State value (log-return units)")
    axes[0].set_title("Observed block-state evolution")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False)

    points = axes[1].scatter(q, m, c=np.arange(len(q)), cmap="viridis", s=13)
    axes[1].plot(q, m, color="#34495e", linewidth=0.55, alpha=0.65)
    axes[1].scatter(q[0], m[0], marker="o", color="#2ca02c", label="Initial state")
    axes[1].scatter(q[-1], m[-1], marker="X", color="#d62728", label="Final state")
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_xlabel("$q_k$: log wealth relative to benchmark")
    axes[1].set_ylabel("$m_k$: EWMA of block relative log return")
    axes[1].set_title("Observed state-plane trajectory")
    axes[1].grid(alpha=0.22)
    axes[1].legend(frameon=False)
    fig.colorbar(points, ax=axes[1], label="Block index")
    _save(fig, output, "controller_state_trajectory")
    return [output / "controller_state_trajectory.pdf", output / "controller_state_trajectory.png"]


def write_regret_convergence_figure(
    output_dir: str | Path,
    convergence: pd.DataFrame,
) -> list[Path]:
    """Plot average hindsight regret over independent frozen-VAR simulations."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    episodes = (
        convergence["episode"].to_numpy(dtype=int)
        if "episode" in convergence.columns
        else convergence.index.to_numpy(dtype=int)
    )
    mean = convergence["mean_average_regret"].to_numpy(dtype=float)
    lower = convergence["lower_5pct"].to_numpy(dtype=float)
    upper = convergence["upper_95pct"].to_numpy(dtype=float)
    axis.fill_between(episodes, lower, upper, color="#9ecae1", alpha=0.55, label="5th–95th percentile")
    axis.plot(episodes, mean, color="#1b4f72", linewidth=1.8, label="Mean across paths")
    axis.set_xlim(1, int(episodes[-1]))
    axis.set_xlabel("Non-overlapping 63-day episodes")
    axis.set_ylabel("Cumulative regret / episodes (objective units)")
    axis.set_title("Average hindsight regret under a frozen VAR")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    _save(fig, output, "regret_convergence")
    return [output / "regret_convergence.pdf", output / "regret_convergence.png"]


def write_var_eigenvalue_figure(
    output_dir: str | Path,
    profile: FactorVARProfile,
) -> list[Path]:
    """Draw companion eigenvalues with an unobstructed unit-circle reference."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = profile.model
    eigenvalues = np.linalg.eigvals(model.companion_matrix)
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    fig, ax = plt.subplots(figsize=(5.5, 5.0), constrained_layout=True)
    ax.plot(np.cos(theta), np.sin(theta), color="black", linestyle="--")
    ax.scatter(eigenvalues.real, eigenvalues.imag, color="#1b4f72", alpha=0.8)
    ax.axhline(0.0, color="grey", linewidth=0.6)
    ax.axvline(0.0, color="grey", linewidth=0.6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Real part")
    ax.set_ylabel("Imaginary part")
    ax.set_title(f"VAR({model.lag_order}) companion eigenvalues")
    ax.grid(alpha=0.2)
    _save(fig, output, "var_eigenvalues")
    return [output / "var_eigenvalues.pdf", output / "var_eigenvalues.png"]


def write_constraint_activity_figure(
    output_dir: str | Path,
    decisions: pd.DataFrame,
    *,
    tolerance: float = 1e-4,
) -> list[Path]:
    """Plot the frequency of active simplex bounds in VAR-MPC decisions."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    selected = decisions.loc[decisions["strategy"] == "VAR-MPC"]
    if selected.empty:
        raise ValueError("decisions must contain VAR-MPC rows")

    total_weight = selected[list(FACTORS)].sum(axis=1)
    labels = ["Total exposure cap", *FACTORS]
    active_share = [
        float((total_weight >= 1.0 - tolerance).mean()),
        *(float((selected[factor] <= tolerance).mean()) for factor in FACTORS),
    ]
    colors = ["#b9770e", *["#1b4f72"] * len(FACTORS)]
    positions = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    bars = axis.barh(positions, np.asarray(active_share) * 100.0, color=colors)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlim(0.0, 108.0)
    axis.set_xlabel("Test decisions with active bound (%)")
    axis.set_title(f"Active allocation bounds (tolerance {tolerance:g})")
    axis.grid(axis="x", alpha=0.25)
    for bar, share in zip(bars, active_share):
        axis.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{share:.1%}",
            va="center",
            ha="left",
        )
    _save(fig, output, "constraint_activity")
    return [
        output / "constraint_activity.pdf",
        output / "constraint_activity.png",
    ]


def write_constraint_dual_figure(
    output_dir: str | Path,
    decisions: pd.DataFrame,
) -> list[Path]:
    """Plot first-block dual multipliers through time and by factor bound."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    selected = decisions.loc[decisions["strategy"] == "VAR-MPC"].sort_index()
    budget = selected["dual_exposure_budget"]
    lower_bound_columns = [f"dual_nonnegative_{factor}" for factor in FACTORS]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    axes[0].plot(selected.index, budget, color="#b9770e", linewidth=1.0)
    axes[0].set_ylabel("Objective units per unit weight")
    axes[0].set_title("Total exposure cap multiplier")
    axes[0].grid(alpha=0.25)
    axes[1].boxplot(
        [selected[column].dropna().to_numpy() for column in lower_bound_columns],
        tick_labels=FACTORS,
        showfliers=False,
    )
    axes[1].set_ylabel("Objective units per unit weight")
    axes[1].set_title("Factor lower-bound multipliers")
    axes[1].grid(axis="y", alpha=0.25)
    _save(fig, output, "constraint_duals")
    return [output / "constraint_duals.pdf", output / "constraint_duals.png"]


def write_var_figures(
    output_dir: str | Path,
    daily: pd.DataFrame,
    decisions: pd.DataFrame,
    horizons: pd.DataFrame,
    lag_scores: pd.DataFrame,
    penalty_scores: pd.DataFrame,
    profile: FactorVARProfile,
    factor_history: pd.DataFrame,
) -> list[Path]:
    """Write benchmark, control, spectrum, and model-validation figures."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    paths.extend(write_controller_structure_figure(output))
    paths.extend(write_controller_state_figure(output, daily, decisions))

    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for name, column in (
        ("VAR-MPC", "relative_wealth_VAR-MPC"),
        ("Rolling optimizer", "relative_wealth_Rolling optimizer"),
    ):
        ax.plot(daily.index, daily[column], label=name, linewidth=1.5)
    ax.axhline(1.0, color="black", linewidth=1.0, linestyle="--", label="60/40 benchmark")
    ax.set_ylabel("Wealth relative to 60/40")
    ax.set_title("Cumulative benchmark-relative wealth")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, output, "relative_wealth")
    paths.extend([output / "relative_wealth.pdf", output / "relative_wealth.png"])

    selected = horizons[horizons["horizon"].isin(["3m", "1y"])]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    for axis, label in zip(axes, ("3m", "1y")):
        subset = selected[selected["horizon"] == label]
        for strategy in ("VAR-MPC", "Rolling optimizer"):
            values = subset[subset["strategy"] == strategy]
            axis.plot(values.index, values["relative_return"], label=strategy, linewidth=1.0)
        axis.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        axis.set_ylabel(f"{label} relative return")
        axis.grid(alpha=0.25)
    axes[0].set_title("Rolling benchmark-relative returns")
    axes[0].legend(frameon=False)
    _save(fig, output, "rolling_relative_returns")
    paths.extend([output / "rolling_relative_returns.pdf", output / "rolling_relative_returns.png"])

    horizon_labels = ("3m", "1y", "3y", "5y", "10y")
    strategies = {
        "VAR-MPC": ("portfolio_return", "#1b4f72"),
        "Rolling optimizer": ("portfolio_return", "#b9770e"),
        "60/40 benchmark": ("benchmark_return", "#4d4d4d"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for axis, label in zip(axes.flat, horizon_labels):
        subset = horizons[horizons["horizon"] == label]
        for strategy, (column, color) in strategies.items():
            if strategy == "60/40 benchmark":
                values = subset.loc[subset["strategy"] == "VAR-MPC", column].dropna()
            else:
                values = subset.loc[subset["strategy"] == strategy, column].dropna()
            values = values.to_numpy(dtype=float) * 100.0
            if values.size < 2 or np.std(values) <= 1e-12:
                continue
            lower, upper = np.min(values), np.max(values)
            padding = max((upper - lower) * 0.04, 0.05)
            grid = np.linspace(lower - padding, upper + padding, 400)
            density = gaussian_kde(values)(grid)
            axis.plot(grid, density, color=color, linewidth=1.6, label=strategy)
        axis.set_title(label)
        axis.set_xlabel("Compounded portfolio return (%)")
        axis.set_ylabel("Density")
        axis.grid(alpha=0.22)
    axes.flat[0].legend(frameon=False)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Rolling portfolio-return densities by horizon")
    _save(fig, output, "rolling_horizon_distributions")
    paths.extend([output / "rolling_horizon_distributions.pdf", output / "rolling_horizon_distributions.png"])

    var_decisions = decisions[decisions["strategy"] == "VAR-MPC"].sort_index()
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, constrained_layout=True)
    for axis, factor in zip(axes.flat, FACTORS):
        axis.plot(var_decisions.index, var_decisions[factor], linewidth=1.15)
        axis.set_title(factor)
        axis.set_ylabel("Weight")
        axis.grid(alpha=0.25)
    axes[-1, 0].set_xlabel("Decision date")
    axes[-1, 1].set_xlabel("Decision date")
    fig.suptitle("Controller weights for all six factor exposures")
    _save(fig, output, "factor_weights")
    paths.extend([output / "factor_weights.pdf", output / "factor_weights.png"])

    paths.extend(write_constraint_activity_figure(output, decisions))
    paths.extend(write_constraint_dual_figure(output, decisions))

    p = profile.model
    frequencies = np.geomspace(1.0 / max(len(factor_history), 2), 0.5, 768)
    omega = 2.0 * np.pi * frequencies
    spectral = p.spectral_density(omega)[:, 1:, 1:]
    period = 1.0 / frequencies
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True, constrained_layout=True)
    for axis, index, factor in zip(axes.flat, range(len(FACTORS)), FACTORS):
        axis.plot(period, np.maximum(spectral[:, index, index].real, 1e-18), linewidth=1.2)
        for boundary in (5.5, 21.5, 63.5, 252.5):
            axis.axvline(boundary, color="black", linestyle=":", alpha=0.5, linewidth=0.8)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(factor)
        axis.set_ylabel("Spectral density")
        axis.grid(alpha=0.2, which="both")
    axes[-1, 0].set_xlabel("Cycle period (trading days)")
    axes[-1, 1].set_xlabel("Cycle period (trading days)")
    fig.suptitle("VAR-implied spectrum for each factor return")
    _save(fig, output, "factor_var_spectra")
    paths.extend([output / "factor_var_spectra.pdf", output / "factor_var_spectra.png"])

    transfer = p.transfer_function(omega)
    gains = np.linalg.svd(transfer, compute_uv=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.5), constrained_layout=True)
    ax.plot(period, gains[:, 0], linewidth=1.4, label="Largest singular gain")
    ax.plot(period, gains[:, -1], linewidth=1.0, label="Smallest singular gain")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for boundary in (5.5, 21.5, 63.5, 252.5):
        ax.axvline(boundary, color="black", linestyle=":", alpha=0.45, linewidth=0.8)
    ax.set_xlabel("Cycle period (trading days)")
    ax.set_ylabel("Singular value of VAR transfer matrix")
    ax.set_title("Frequency response from joint return shocks to returns")
    ax.grid(alpha=0.2, which="both")
    ax.legend(frameon=False)
    _save(fig, output, "var_frequency_response")
    paths.extend([output / "var_frequency_response.pdf", output / "var_frequency_response.png"])

    band_names = tuple(profile.band_covariances)
    contributions = np.asarray(
        [
            [var_decisions[f"risk_contribution_{band}_{factor}"].mean() for band in band_names]
            for factor in FACTORS
        ]
    )
    bound = max(float(np.max(np.abs(contributions))), 1e-15)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    image = ax.imshow(contributions, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(len(band_names)), band_names)
    ax.set_yticks(range(len(FACTORS)), FACTORS)
    ax.set_title("Mean signed factor contributions to band variance")
    ax.set_xlabel("Frequency band")
    fig.colorbar(image, ax=ax, label="Daily variance contribution")
    _save(fig, output, "factor_band_risk_contributions")
    paths.extend([output / "factor_band_risk_contributions.pdf", output / "factor_band_risk_contributions.png"])

    paths.extend(write_var_eigenvalue_figure(output, p))

    order_rows = lag_scores.reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    ax.plot(order_rows["lag_order"], order_rows["mean_scaled_mse_21d"], marker="o", label="21-day")
    ax.plot(order_rows["lag_order"], order_rows["mean_scaled_mse_63d"], marker="o", label="63-day")
    ax.set_xlabel("VAR lag order; zero is the constant-mean baseline")
    ax.set_ylabel("Mean scaled forecast error")
    ax.set_title("Rolling-origin forecast error by VAR order")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, output, "var_order_validation")
    paths.extend([output / "var_order_validation.pdf", output / "var_order_validation.png"])

    tuning = penalty_scores.reset_index()
    if not tuning.empty:
        figure, axis = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
        scatter = axis.scatter(
            tuning["rolling_3m_fifth_percentile"],
            tuning["annualized_relative_log_growth"],
            c=tuning["mean_risk_excess_weekly"],
            cmap="viridis",
            s=55,
        )
        axis.axhline(0.0, color="black", linewidth=0.7, linestyle="--")
        axis.axvline(0.0, color="black", linewidth=0.7, linestyle=":")
        axis.set_xlabel("Validation fifth percentile of rolling 3-month relative return")
        axis.set_ylabel("Annualized relative log growth")
        axis.set_title("Risk and EWMA penalty validation trade-off")
        axis.grid(alpha=0.2)
        figure.colorbar(scatter, ax=axis, label="Mean weekly-band risk excess")
        _save(figure, output, "penalty_validation_frontier")
        paths.extend([output / "penalty_validation_frontier.pdf", output / "penalty_validation_frontier.png"])

    return paths


