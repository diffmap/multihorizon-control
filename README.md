# Multi-horizon factor control

This MFE coursework project implements a stochastic model predictive controller for six Fama–French factor return proxies. The controller uses a joint daily VAR for the factors and RF. It measures variance across five spectral period bands.

## Main files

- `spectral_factor_control.ipynb` explains the method and inspects its results.
- `report.pdf` presents the code-free paper.
- `reports/report.tex` contains the LaTeX source.
- `main/controller.py` defines the legacy rolling optimizer and the VAR-MPC controller.
- `main/model.py` estimates the VAR and its spectral risk profile.
- `main/var_experiment.py` runs validation and the chronological test.
- `src/multihorizon_control/var_process.py` fits the VAR, simulates scenarios, and computes spectra.
- `outputs/coursework/` stores results, tables, settings, and figures.
  The repository does not include `outputs/` or `data/`.
  Run the coursework experiment before you open the notebook.

## Controller

The modeled return is `RF + weights @ factor_excess_returns`. The benchmark return is `RF + 0.60 * (Mkt-RF)`. The residual weight earns RF as an accounting convention. All wealth paths start at 1.0. SMB, HML, and related factor returns include long-short spreads. These weights do not represent funded long-only holdings or their gross exposure.

The VAR models RF and six factor returns jointly. The controller state stores the VAR companion state and the rolling estimation window. A residual bootstrap samples full return vectors conditional on the companion state. The controller plans three 21-day blocks, applies the first block, then refits after observing new returns. It maximizes expected net benchmark-relative log growth. It penalizes spectral risk above the benchmark and EWMA shortfall below a configurable target. The default target is zero relative log return per 21-day block. Both adaptive strategies charge 10 basis points per unit of one-way factor-proxy turnover. The 60/40 proxy is a frictionless reference.

The factor weights are nonnegative and sum to at most one. By default, the MPC contracts the first planned weight toward the 60 percent market proxy by a factor of 0.95 at each rebalance. A caller can supply a moving reference path and a bound on reference movement. The controller also supports hard horizon risk ratios, a turnover limit, and a minimum expected first-block growth. An optional common Lyapunov check rejects rolling VAR fits that fail one shared certificate. An optional EWMA input bound records observed violations and reports a conditional joint tracking bound. The controller cannot enforce that bound for future returns. The default controller only guarantees exposure contraction when each solve succeeds. It does not prove stability of relative wealth or the full return feedback loop.

## Moving reference

Run `python -m main.equilibrium_experiment` from this directory with the project environment active.
The experiment loads the French daily factors and RF. It needs no separate bond data.
The benchmark resets daily to 60% market and 40% RF. RF represents one-month Treasury bills.
This proxy excludes the duration risk of longer bonds.

Pass `equilibrium=EquilibriumConfig()` to `run_var_mpc` to enable the same policy.
Omit this argument to keep the fixed reference.
The policy in `main/equilibrium.py` uses trailing mean returns and joint covariance estimates, including RF.
It divides each cumulative covariance by its horizon in trading days.
The option `--risk-weights 1 2 4` sets the penalties for 63, 252 and 756 days.
Use `--anchor 0.002` to set the quadratic penalty for deviations from the benchmark.
The controller solves the unconstrained linear system and projects infeasible targets onto the exposure budget in the quadratic metric.

The reference starts at the benchmark. The initial portfolio earns RF.
The options `--smoothing 0.2 --max-motion 0.05` move the reference 20% toward the optimum, subject to a Euclidean limit of 0.05.
Each successful action limits the next tracking error to 0.95 times the incoming error plus the actual reference movement.
The policy excludes external reference paths and the fixed benchmark fallback.
The experiment uses soft horizon preferences. Separate hard variance limits can make a trade infeasible.

The experiment writes `daily.csv`, `decisions.csv` and `settings.json` to `outputs/moving_equilibrium/`.
The decisions include the optimum, both references, executed weights and fitted variances for the portfolio, reference and benchmark.

## Analytical feedback for one block

`main.controller.analytical_target` returns the target weights for the quadratic mixture in Section 4.3.
Supply a candidate factor portfolio, joint scenarios, the current state, and a positive effort coefficient.
Pass the covariance matrices for the configured horizons in a dictionary keyed by trading days.
The controller clips the optimal candidate fraction to the contraction and variance limits.
The fixed benchmark must satisfy all limits. The function uses the same configuration restrictions as the benchmark fallback.
The quadratic objective uses symmetric EWMA error and trading effort. It omits the soft band penalty.
Use `target - state.factor_weights` as the trade in `advance_portfolio_state`.
The rolling experiment uses the three-block log-return MPC.

## Certificate for a specified operating envelope

`build_certificate` in `src/multihorizon_control/stability_certificate.py` solves for a common quadratic matrix across supplied VAR vertices.
The certificate covers their convex hull under an externally specified bound on innovations.
It derives an invariant state envelope and a bound for block log returns.
It rejects an envelope that permits nonpositive gross returns.
`certificate.save(path)` writes the matrix, limits, and scope to JSON.

Pass the result as `stability_certificate=certificate` to `run_var_mpc`.
The run rejects fitted models and observed innovations that violate the certificate.
The certificate does not establish that future market returns satisfy its assumptions.
The constrained fallback minimizes changes in exposures under the existing MPC constraints.
It cannot restore feasibility when those constraints conflict.
Recursive feasibility still requires a robust invariant admissible set.

For the restricted benchmark construction, pass `enforce_invariant_benchmark_fallback=True` with the certificate to `run_var_mpc`.
This mode requires a fixed benchmark reference and horizon variance ratios of at least one.
It also requires no expected-growth floor and no turnover cap below one.
The benchmark plan remains feasible inside the certified operating envelope.
The controller uses that plan if the numerical solve fails.
Certificate violations and rejected model fits still stop the run.
Section 6.1 of the paper states the invariant region and proof.

## Mean-square stability

`run_var_mpc` draws 256 additional conditional paths per decision by default.
Set `moment_scenarios` to change this count.
Pass `tracking_limits=TrackingLimits(bias, sigma)` from `multihorizon_control.mean_square` for finite and limiting EWMA bounds.
Use absolute conditional bias and conditional standard deviation in units of relative log return per block.
The forecast comparison cannot certify these assumptions.

Each fixed fit reports its exact stationary energy and a scalar upper bound.
With `enforce_common_var_lyapunov=True`, the run uses one metric on uncentered states.
Call `rolling_energy_limit(rate, drift, noise)` with uniform bounds on the squared contraction rate, intercept norm and noise trace.
Historical maxima only describe the observed fits.

Run `PYTHONPATH=src:. python -m main.replay_moments` with the saved short run and its original data.
The script writes `outputs/new_form_horizon_run_short/mean_square.csv` and summarizes complete blocks.

## Run the experiment

The project uses Conda. It does not create a virtual environment.

```bash
conda env create -f environment.yml
conda activate multihorizon
PYTHONPATH=src:. python -m main.var_experiment
```

The default experiment uses 128 scenarios and a 4 by 4 validation penalty grid. It reads daily factor files from `data/real_cache/` when available. Use `--scenario-count`, `--risk-grid`, and `--shortfall-grid` to set run size. The run writes validation tables, test metrics, factor weights, run settings, and figures to `outputs/coursework/`.

Open `spectral_factor_control.ipynb` from the project root to review the results. The paper uses a separate moving reference experiment.
The diagram uses TikZ. The other two figures use `main/paper_figures.py`.
The script checks the tracking inequality against the saved weights before it writes the tracking plot.
To regenerate the plots and build the paper, run these commands from the project root.
Skip the first command to reuse the saved decisions.

```bash
PYTHONPATH=src:. python -m main.equilibrium_experiment
python -m main.paper_figures
latexmk -cd -pdf -outdir=.. reports/report.tex
```

The repository configures `python -m pytest` to discover tests under `tests/`.
