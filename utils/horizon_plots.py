"""Shared figure of return densities across holding horizons."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def plot_horizon_densities(
    returns_by_horizon: Mapping[int, pd.DataFrame],
    names: list[str],
    colors: Mapping[str, str],
    path: Path,
    *,
    title: str,
    labels: Mapping[str, str] | None = None,
) -> None:
    """Plot one panel per horizon with a Gaussian kernel density for each strategy.

    ``returns_by_horizon[h]`` holds the ``h``-day returns in decimal units, with
    one column for each strategy. The x range of a panel is the 0.5 to 99.5
    percent quantile of all strategies. One legend below the panels names the
    strategies, so it covers no curve.
    """

    horizons = list(returns_by_horizon)
    columns = 3
    rows = int(np.ceil(len(horizons) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(10, 3.25 * rows), squeeze=False)
    for axis, horizon in zip(axes.flat, horizons):
        values = 100 * returns_by_horizon[horizon][names]
        low, high = np.nanpercentile(values.to_numpy(), [0.5, 99.5])
        grid = np.linspace(low, high, 400)
        densities = {name: gaussian_kde(values[name].dropna().to_numpy())(grid) for name in names}
        peak = max(density.max() for density in densities.values())
        for name in names:
            label = name if labels is None else labels.get(name, name)
            axis.plot(grid, densities[name], color=colors[name], linewidth=1.3, label=label)
        axis.axvline(0.0, color="black", linewidth=0.8, alpha=0.5)
        axis.set_xlim(low, high)
        axis.set_ylim(0.0, 1.05 * peak)
        axis.set_title(f"{horizon}-day return", fontsize=9)
        axis.set_xlabel("Percent", fontsize=8)
        axis.set_yticks([])
        axis.grid(alpha=0.25)
    for axis in list(axes.flat)[len(horizons) :]:
        axis.set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("Density")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    legend_rows = int(np.ceil(len(names) / 3))
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0.0, 0.035 * legend_rows + 0.01, 1.0, 1.0))
    fig.savefig(path)
    plt.close(fig)
