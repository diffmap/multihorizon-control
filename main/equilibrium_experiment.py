"""Run the moving reference MPC with a market and RF benchmark."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from main.controller import StochasticMPCConfig
from main.equilibrium import EquilibriumConfig
from main.var_experiment import run_var_mpc
from multihorizon_control.real_data import download_fama_french_daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/real_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/moving_equilibrium"))
    parser.add_argument("--anchor", type=float, default=0.002)
    parser.add_argument("--smoothing", type=float, default=0.2)
    parser.add_argument("--max-motion", type=float, default=0.05)
    parser.add_argument("--risk-weights", type=float, nargs=3, default=[1, 2, 4])
    args = parser.parse_args()
    data = download_fama_french_daily(args.cache_dir).loc["2018-01-01":]
    config = StochasticMPCConfig(stability_reference_motion_bound=args.max_motion)
    policy = EquilibriumConfig(tuple(zip((63, 252, 756), args.risk_weights)),
                               args.anchor, args.smoothing, args.max_motion)
    settings = dict(window_length=1000, lag_order=4, scenario_count=8, seed=29)
    result = run_var_mpc(data, config=config, equilibrium=policy, **settings)
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    result.daily.to_csv(out / "daily.csv")
    result.decisions.to_csv(out / "decisions.csv")
    settings.update(controller=asdict(config), equilibrium=asdict(policy),
                    benchmark="60% market total return plus 40% RF",
                    start=str(data.index[0].date()), end=str(data.index[-1].date()))
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    print(result.decisions[["reference_motion", "Mkt-RF",
                            "stability_reference_distance_after"]].describe())


if __name__ == "__main__":
    main()
