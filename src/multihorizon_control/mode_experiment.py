"""Experiments for the mode model of the factor assets.

The script writes 5 results:

1. The out-of-sample calibration of h-day covariance forecasts. It compares
   the mode model with the earlier model of ``generating_process.py`` and with
   3 baselines.
2. The share of the variance of each asset in each frequency band, for the
   first and the last 10-year window.
3. The correlation of each asset with the market in each frequency band, from
   the model and from the periodogram.
4. The portfolios with the largest and the smallest 252-day variance ratio.
5. The 252-day variance ratio of each asset and of the extreme portfolios,
   from rolling fits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .generating_process import ProcessModelConfig, fit_process_model
from .generating_process import horizon_covariance as earlier_horizon_covariance
from .horizon_portfolio import frequency_covariances
from .mode_model import (
    DEFAULT_MODES,
    PERSISTENT_ONLY_MODES,
    ModeDecomposition,
    ModeModelConfig,
    fit_mode_factor_model,
    standardize,
)
from .process_experiment import (
    BASELINE,
    REPORT_HORIZONS,
    WINDOW_LENGTH,
    MethodSpec,
    calibration_table,
    period_ratios,
    run_forecast_test,
)
from .real_data import load_factor_universe

BANDS = {"Low": (64.0, np.inf), "Medium": (16.0, 64.0), "High": (2.0, 16.0)}

METHODS: dict[str, MethodSpec] = {
    "i.i.d. sample": MethodSpec("sample"),
    "Periodogram, s = 0.5": MethodSpec("periodogram", shrinkage=0.5),
    "GARCH i.i.d.": MethodSpec("model", ProcessModelConfig(autocorrelation=False)),
    "Earlier model": MethodSpec("model", ProcessModelConfig()),
    "Mode model, persistent only": MethodSpec(
        "model", fitter=lambda window: fit_mode_factor_model(window, ModeModelConfig(PERSISTENT_ONLY_MODES))
    ),
    "Mode model": MethodSpec("model", fitter=lambda window: fit_mode_factor_model(window)),
    "Mode model, ridge 10": MethodSpec("model", fitter=lambda window: fit_mode_factor_model(window, ModeModelConfig(ridge=10.0))),
}


def band_shares(decomposition: ModeDecomposition) -> pd.DataFrame:
    """Return the share of the daily variance of each asset in each frequency band.

    A flat spectrum has the shares 1/32 (low), 3/32 (medium), and 28/32 (high).
    """

    total = np.diag(decomposition.autocovariance(np.array([0]))[0])
    rows = {band: np.diag(decomposition.band_matrix(*periods)) / total for band, periods in BANDS.items()}
    return pd.DataFrame(rows, index=list(decomposition.assets)).T


def horizon_eigenportfolios(decomposition: ModeDecomposition, standardized: np.ndarray, horizon: int = 252) -> pd.DataFrame:
    """Return the portfolios with the largest and the smallest model h-day variance ratio.

    The variance ratio of x is x' Q_h x / (h x' Gamma(0) x). Its extremes are
    the extreme eigenvalues of the pencil (Q_h / h, Gamma(0)). The weights are
    on the standardized returns, with unit gross exposure. The column "Sample"
    is the in-sample variance ratio of the overlapping h-day sums.
    """

    from scipy.linalg import eigh

    covariance = decomposition.autocovariance(np.array([0]))[0]
    values, vectors = eigh(decomposition.horizon_matrix(horizon) / horizon, covariance)
    cumulative = np.cumsum(standardized, axis=0)
    sums = cumulative[horizon:] - cumulative[:-horizon]
    rows = {}
    for label, index in (("Largest ratio", -1), ("Smallest ratio", 0)):
        vector = vectors[:, index] / np.abs(vectors[:, index]).sum()
        vector = vector * np.sign(vector[np.argmax(np.abs(vector))])
        sample = np.var(sums @ vector) / (horizon * np.var(standardized @ vector))
        rows[label] = np.concatenate([vector, [values[index], sample]])
    return pd.DataFrame(rows, index=list(decomposition.assets) + ["Model", "Sample"]).T


def variance_ratios(
    decomposition: ModeDecomposition, standardized: np.ndarray, window: np.ndarray, horizon: int = 252
) -> pd.DataFrame:
    """Return the h-day variance ratio of each asset from the mode model, the earlier model, and the sample.

    ``window`` holds the raw returns. The earlier model fits its own GARCH gain
    and spectrum to them, and its ratio is that of its standardized returns.
    """

    model = np.diag(decomposition.horizon_matrix(horizon)) / (horizon * np.diag(decomposition.autocovariance(np.array([0]))[0]))
    earlier = fit_process_model(window, ProcessModelConfig()).spectrum
    earlier_ratio = np.diag(earlier_horizon_covariance(earlier, np.ones((horizon, window.shape[1])), horizon)) / (
        horizon * np.diag(earlier.autocovariance(np.array([0]))[0])
    )
    cumulative = np.cumsum(standardized, axis=0)
    sums = cumulative[horizon:] - cumulative[:-horizon]
    sample = sums.var(axis=0) / (horizon * standardized.var(axis=0))
    rows = {"Mode model": model, "Earlier model": earlier_ratio, "Sample": sample}
    return pd.DataFrame(rows, index=list(decomposition.assets)).T


def individual_mode_shares(decomposition: ModeDecomposition) -> pd.DataFrame:
    """Return diag(Gamma_m(0)) over diag(Gamma(0)) for each mode. These shares are not identified individually."""

    covariances = decomposition.mode_covariances()
    total = np.diag(covariances.sum(axis=0))
    rows = {spec.label: np.diag(covariance) / total for spec, covariance in zip(decomposition.specs, covariances)}
    return pd.DataFrame(rows, index=list(decomposition.assets)).T


def band_correlations(decomposition: ModeDecomposition, standardized: np.ndarray, reference: str = "Mkt-RF") -> pd.DataFrame:
    """Return the correlation of each asset with ``reference`` in each band, from the model and the periodogram."""

    assets = list(decomposition.assets)
    column = assets.index(reference)
    omega, parts = frequency_covariances(standardized)
    periods = np.divide(2.0 * np.pi, omega, out=np.full_like(omega, np.inf), where=omega > 0)
    rows = {}
    for band, (shortest, longest) in BANDS.items():
        for source in ("Model", "Periodogram"):
            if source == "Model":
                matrix = decomposition.band_matrix(shortest, longest)
            else:
                matrix = parts[(periods >= shortest) & (periods < longest) & (omega > 0)].sum(axis=0)
            scale = np.sqrt(np.diag(matrix))
            rows[f"{band}: {source}"] = matrix[column] / (scale[column] * scale)
    table = pd.DataFrame(rows, index=assets).T
    return table.drop(columns=[reference])


def rolling_variance_ratios(
    assets: pd.DataFrame, window_length: int = WINDOW_LENGTH, every: int = 252, horizon: int = 252
) -> pd.DataFrame:
    """Return the model h-day variance ratio of each asset from a fit at each refit date.

    The columns "Largest ratio" and "Smallest ratio" are the extreme ratios over
    all portfolios of the standardized returns.
    """

    from scipy.linalg import eigh

    returns = assets.to_numpy(float)
    rows, dates = [], []
    for time in range(window_length, len(returns) + 1, every):
        model = fit_mode_factor_model(returns[time - window_length : time], assets=tuple(assets.columns))
        decomposition = model.decomposition
        covariance = decomposition.autocovariance(np.array([0]))[0]
        horizon_matrix = decomposition.horizon_matrix(horizon) / horizon
        extremes = eigh(horizon_matrix, covariance, eigvals_only=True)[[-1, 0]]
        rows.append(np.concatenate([np.diag(horizon_matrix) / np.diag(covariance), extremes]))
        dates.append(assets.index[time - 1])
    columns = list(assets.columns) + ["Largest ratio", "Smallest ratio"]
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="date"), columns=columns)


def _write_calibration_figure(path: Path, table: pd.DataFrame) -> None:
    names = list(dict.fromkeys(table["method"]))
    colors = dict(zip(names, plt.get_cmap("tab10").colors))
    panels = (("Equal weight", "ratio"), ("Random long-short", "ratio"), ("Multivariate", "qlike_difference"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for axis, (group, column) in zip(axes, panels):
        part = table[table["group"] == group]
        for name in names:
            if column == "qlike_difference" and name == BASELINE:
                continue
            series = part[part["method"] == name].set_index("horizon")[column]
            axis.plot(series.index, series.to_numpy(), marker="o", markersize=3, color=colors[name], label=name)
        axis.axhline(1.0 if column == "ratio" else 0.0, color="black", linewidth=0.8)
        axis.set_xscale("log")
        horizons = sorted(part["horizon"].unique())
        axis.set_xticks(horizons, [str(h) for h in horizons])
        axis.set_xlabel("Horizon (days)", fontsize=8)
        axis.set_ylabel("Realized / forecast volatility" if column == "ratio" else "QLIKE minus i.i.d. sample", fontsize=8)
        axis.set_title(group, fontsize=9)
        axis.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 1.0))
    fig.savefig(path)
    plt.close(fig)


def _write_rolling_figure(path: Path, ratios: pd.DataFrame) -> None:
    fig, axis = plt.subplots(figsize=(10, 3.8))
    axis.fill_between(
        ratios.index, ratios["Smallest ratio"], ratios["Largest ratio"], color="grey", alpha=0.2, label="All portfolios"
    )
    assets = [column for column in ratios.columns if not column.endswith(" ratio")]
    for column, color in zip(assets, plt.get_cmap("tab10").colors):
        axis.plot(ratios.index, ratios[column], color=color, linewidth=1.3, label=column)
    axis.axhline(1.0, color="black", linewidth=0.8)
    axis.set_yscale("log")
    axis.set_ylabel("Model 252-day variance ratio")
    axis.set_xlabel("End of the 10-year fit window")
    axis.grid(alpha=0.25)
    axis.legend(ncol=8, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _write_mode_shapes_figure(path: Path) -> None:
    omega = np.geomspace(2 * np.pi / 5000, np.pi, 600)
    periods = 2 * np.pi / omega
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for axis, kind in zip(axes, ("persistent", "transient")):
        for spec in DEFAULT_MODES:
            if spec.kind == kind:
                axis.plot(periods, spec.shape(omega), linewidth=1.3, label=f"half-life {spec.half_life:g} d")
        axis.plot(periods, np.ones_like(omega), color="black", linewidth=0.8, linestyle="--", label="white")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_ylim(1e-3, 1e3)
        axis.invert_xaxis()
        for edge in (16, 64):
            axis.axvline(edge, color="grey", linewidth=0.6)
        axis.set_xlabel("Period (days)")
        axis.set_title(f"{kind.capitalize()} modes", fontsize=9)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    axes[0].set_ylabel("Spectral shape s(w)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_outputs(output: Path, assets: pd.DataFrame, calibration, rolling: pd.DataFrame) -> None:
    """Write the CSV files, the LaTeX tables, and the figures."""

    tables = output / "tables"
    figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    columns = tuple(assets.columns)
    returns = assets.to_numpy(float)

    table = calibration_table(calibration, list(columns))
    periods = period_ratios(calibration, list(columns))
    table.to_csv(output / "mode_calibration.csv", index=False)
    periods.to_csv(output / "mode_period_ratios.csv", index=False)
    windows = {"1963--1973": returns[:WINDOW_LENGTH], "2016--2026": returns[-WINDOW_LENGTH:]}
    shares, ratio_rows, correlation_rows, eigen_rows, mode_rows = [], [], [], [], []
    for label, window in windows.items():
        model = fit_mode_factor_model(window, assets=columns)
        standardized = standardize(window, model.garch)
        decomposition = model.decomposition
        shares.append(band_shares(decomposition).assign(window=label))
        ratio_rows.append(variance_ratios(decomposition, standardized, window).assign(window=label))
        mode_rows.append(individual_mode_shares(decomposition).assign(window=label))
        correlation_rows.append(band_correlations(decomposition, standardized).assign(window=label))
        eigen_rows.append(horizon_eigenportfolios(decomposition, standardized).assign(window=label))
    for name, frames in (
        ("mode_band_shares", shares),
        ("mode_variance_ratios", ratio_rows),
        ("mode_band_correlations", correlation_rows),
        ("mode_eigenportfolios", eigen_rows),
        ("mode_individual_shares", mode_rows),
    ):
        frame = pd.concat(frames).reset_index(names="row").set_index(["window", "row"])
        frame.to_csv(output / f"{name}.csv")
    rolling.to_csv(output / "mode_rolling_variance_ratios.csv")
    _write_calibration_figure(figures / "mode_calibration.pdf", table)
    _write_rolling_figure(figures / "mode_rolling_variance_ratios.pdf", rolling)
    _write_mode_shapes_figure(figures / "mode_shapes.pdf")
    write_tables(output)


GROUP_LABELS = {"Equal weight": "EW", "Random long-short": "L/S", "Random long-only": "L/O"}
PERIOD_LABELS = {"before 2001": "$<$2001", "2001 on": "$\\geq$2001"}


def _latex(frame: pd.DataFrame, path: Path, digits: int) -> None:
    """Write ``frame`` as a booktabs table with a fixed number of digits."""

    frame = frame.copy()
    frame.index.names = [None] * frame.index.nlevels
    frame.to_latex(path, escape=False, float_format=f"%.{digits}f", na_rep="--", multicolumn_format="c", multirow=False)


def write_tables(output: Path) -> None:
    """Write the LaTeX tables of the report from the CSV files in ``output``."""

    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(output / "mode_calibration.csv")
    periods = pd.read_csv(output / "mode_period_ratios.csv")
    focus = table[table["horizon"].isin(REPORT_HORIZONS)]
    ratios = focus[focus["group"].isin(GROUP_LABELS)].replace({"group": GROUP_LABELS})
    _latex(ratios.pivot_table(index="method", columns=["horizon", "group"], values="ratio", sort=False), tables / "mode_ratios.tex", 2)
    loss = focus[(focus["group"] == "Multivariate") & (focus["method"] != BASELINE)].rename(
        columns={"qlike_difference": "Loss", "t": "$t$"}
    )
    loss = loss.pivot_table(index="method", columns="horizon", values=["Loss", "$t$"], sort=False)
    _latex(loss.reindex(columns=["Loss", "$t$"], level=0), tables / "mode_losses.tex", 2)
    split = periods[periods["horizon"].isin((21, 252)) & periods["group"].isin(["Equal weight", "Random long-short"])]
    split = split.replace({"group": GROUP_LABELS, "period": PERIOD_LABELS})
    _latex(split.pivot_table(index="method", columns=["horizon", "group", "period"], values="ratio", sort=False), tables / "mode_period_ratios.tex", 2)
    for name, digits in (
        ("mode_band_shares", 3),
        ("mode_variance_ratios", 2),
        ("mode_band_correlations", 2),
        ("mode_eigenportfolios", 2),
        ("mode_individual_shares", 2),
    ):
        _latex(pd.read_csv(output / f"{name}.csv", index_col=[0, 1]), tables / f"{name}.tex", digits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--start", default="1963-07-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--cache-dir", default="data/real_cache")
    args = parser.parse_args()
    assets, _ = load_factor_universe(start=args.start, end=args.end, cache_dir=args.cache_dir)
    calibration = run_forecast_test(assets, METHODS)
    rolling = rolling_variance_ratios(assets)
    write_outputs(args.output_dir, assets, calibration, rolling)
    table = pd.read_csv(args.output_dir / "mode_calibration.csv")
    focus = table[table["horizon"].isin(REPORT_HORIZONS)]
    print(focus.pivot_table(index="method", columns=["group", "horizon"], values="ratio", sort=False).round(2).to_string())
    print(focus.pivot_table(index="method", columns=["group", "horizon"], values="qlike_difference", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
