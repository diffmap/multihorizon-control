"""Reconstruct conditional forecasts for the saved short illustration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from main.experiment import FACTORS
from main.model import CONTROL_BANDS, estimate_var_profile
from multihorizon_control.mean_square import TrackingLimits, tracking_moments, var_moments
from multihorizon_control.real_data import download_fama_french_daily
from multihorizon_control.var_process import VARMarkovState


def main():
    out = Path("outputs/new_form_horizon_run_short")
    settings = json.loads((out / "settings.json").read_text())
    data = download_fama_french_daily("data/real_cache").loc[settings["sample_start"]:]
    decisions = pd.read_csv(out / "decisions.csv", index_col=0, parse_dates=True)
    alpha = 2**(-1/3)
    rows = []
    for date, row in decisions.iterrows():
        i = data.index.get_loc(date)
        window = settings["window_length"]
        history = data.iloc[i-window:i]
        model = estimate_var_profile(
            history[list(FACTORS)], history.RF, lag_order=settings["lag_order"],
            holding_period=21, bands=CONTROL_BANDS, spectral_points=window,
        ).model
        state = VARMarkovState.from_history(history[list(model.names)].values, model.lag_order)
        days = min(21, len(data)-i)
        paths = model.simulate_paths_from_state(
            state, days, scenario_count=2048, seed=np.random.SeedSequence([settings["seed"], i, 1]),
        )
        rows.append(dict(date=date, days=days, observed_error=row.ewma_after,
                         **var_moments(model, state, days),
                         **tracking_moments(paths, row[list(FACTORS)].to_numpy(float), 0.6,
                                            row.transaction_cost_fraction, row.ewma_before, 0, alpha)))
    frame = pd.DataFrame(rows).set_index("date")
    frame.to_csv(out / "mean_square.csv")
    full = frame[frame.days == 21]
    limits = TrackingLimits(full.forecast_block_bias.abs().max(), full.forecast_block_sigma.max())
    print(len(full), limits, "illustrative limit", limits.rms(0, alpha))
    print("observed RMS", np.sqrt(np.mean(full.observed_error**2)),
          "forecast RMS", np.sqrt(full.forecast_ewma_mse.mean()))
    print("median ratios", (full.var_next_energy_bound / full.var_expected_next_energy).median(),
          (full.frozen_var_energy_limit / full.frozen_var_stationary_energy).median())


if __name__ == "__main__":
    main()
