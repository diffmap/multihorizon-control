"""Build the analytical example and the tracking plot for the paper."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "moving_equilibrium"
OUT = ROOT / "reports" / "figures"
BLUE, TEAL, GOLD = "#1f4e79", "#00796e", "#b45309"


def axes():
    fig, ax = plt.subplots(figsize=(6.45, 2.38), layout="constrained")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b6c4ce")
    ax.grid(axis="y", color="#dae3ea", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    return fig, ax


def horizon_example():
    """Compute the variance of the sum from the exact AR(1) autocovariances."""
    fig, ax = axes()
    days = np.arange(1, 757)
    for phi, color, style in [(0.8, BLUE, "-"), (0, GOLD, "--"), (-0.8, TEAL, "-.")]:
        # Each lag j contributes (T - j) pairs to the variance at horizon T.
        variance = days + 2 * np.cumsum(np.r_[0, np.cumsum(phi ** days[:-1])])
        ax.plot(days, variance / days, style, color=color, lw=1.8, label=rf"$\phi={phi}$")
    ax.set(xscale="log", yscale="log", xlim=(1, 756), ylim=(0.08, 14),
           xlabel="Holding horizon (trading days)", ylabel="Variance per day")
    ax.set_xticks([1, 5, 21, 63, 252, 756], ["1", "5", "21", "63", "252", "756"])
    ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    fig.savefig(OUT / "horizons.pdf")
    plt.close(fig)


def tracking():
    """Reconstruct the bound from the weights and check the saved diagnostics."""
    settings = json.loads((DATA / "settings.json").read_text())
    data = pd.read_csv(DATA / "decisions.csv")
    factors = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    before = data[["reference_before_" + f for f in factors]].to_numpy()
    after = data[["reference_after_" + f for f in factors]].to_numpy()
    weights = data[factors].to_numpy()
    motion = np.linalg.norm(after - before, axis=1)
    error = np.linalg.norm(weights - after, axis=1)
    np.testing.assert_allclose(before[1:], after[:-1], atol=1e-10)
    np.testing.assert_allclose(motion, data.reference_motion, atol=1e-10)
    np.testing.assert_allclose(error, data.stability_reference_distance_after, atol=1e-10)
    kappa = settings["controller"]["stability_contraction"]
    initial = np.linalg.norm(before[0])
    distances = np.r_[initial, error]
    if np.any(error > kappa * distances[:-1] + motion + 1e-8):
        raise ValueError("A saved action violates the tracking inequality.")
    bound = [initial]
    for step in motion:
        bound.append(kappa * bound[-1] + step)
    fig, ax = axes()
    k = np.arange(len(distances))
    ax.plot(k, distances, color=TEAL, lw=1.8, label="Exposure error")
    ax.plot(k, bound, color=BLUE, lw=1.6, ls="--", label="Bound from recorded motion")
    ax.fill_between(k, distances, bound, color="#e4eff4")
    ax.set(xlim=(0, k[-1]), ylim=(0, None), ylabel="Euclidean distance",
           xlabel="Rebalance number", xticks=[0, 10, 20, 30, 40, 50, k[-1]])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
    fig.savefig(OUT / "tracking.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        horizon_example()
        tracking()
