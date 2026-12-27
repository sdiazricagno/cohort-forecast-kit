# Architecture

The kit is a single Python package driven entirely by a venture YAML file. Clone the repo, copy a preset, and change cohort definitions, economics, and stress cases. No model code needs to change for a new venture of the same kind.

## Pipeline

```
YAML config
    -> config.py        strict Pydantic schema
    -> data.py          synthetic generator or CSV/Parquet loader
    -> models.py        retention, Markov roll-rates, unit economics
    -> scenarios.py     deterministic stress + seeded Monte Carlo
    -> backtest.py      rolling-origin, point-in-time evaluation
    -> reporting.py     CSV / JSON / Markdown / charts
```

`cli.py` wires the same functions for `run`, `backtest`, `compare`, `validate-config`, and `generate-sample`.

## Config schema

Every file under `configs/` is a `KitConfig`:

| Block | Role |
|---|---|
| `venture` | Name, kind (`lending`, `subscription`, `ecommerce`), seed, currency, `as_of` date |
| `data` | `synthetic` parameters, or a `csv` / `parquet` path |
| `retention` | `empirical`, `weibull`, or `sbg`, plus discount rate and horizon |
| `markov` | Optional delinquency states, absorbing set, Laplace smoother |
| `economics` | CAC, margin, and venture-specific yield / ARPU / AOV |
| `scenarios` | Named shocks; a `base` case is required |
| `monte_carlo` | Draw count, seed, and shock sigmas |
| `backtest` | Minimum train window, horizon, step, target, drift rule |
| `forecast` | Forward horizon in months |

Unknown keys are rejected. Lending configs must enable Markov and supply a row-stochastic transition matrix for synthetic generation. Loaders refuse rows after `venture.as_of`, mismatched `period` values, and duplicate cohort-period keys.

## Data contract

The panel is one row per cohort per month:

- `cohort_id`, `cohort_start`, `period`, `obs_month`
- `n_acquired`, `n_active`, `revenue`, `contribution`

Lending adds `states` (balances by delinquency bucket) and `transitions` (from/to counts). Observation month must equal `cohort_start` plus `period` months.

## Models

- **Retention.** Empirical age curve, Weibull survival, or shifted-beta-geometric (sBG). Fits use only the panel passed in, so a backtest cutoff cannot see later months.
- **Markov roll-rates.** Transition counts with Laplace smoothing; absorbing rows are forced to identity. Projection is `n_{t+1} = n_t P`, which conserves accounts.
- **Unit economics.** Discounted cumulative contribution per acquired unit is LTV. CAC payback is the first age where that cumulative value covers CAC. LTV/CAC is the ratio of those two numbers. SaaS reports NRR on mature cohorts; lending reports net yield and charge-off share.

## Stress and backtest

Each scenario multiplies churn hazard, roll-forward rates, CAC, yield, or AOV. Unemployment and rate deltas scale those multipliers through configured elasticities. Monte Carlo redraws the same shocks with a seeded generator and writes p10/p50/p90 bands.

The backtester walks rolling origins. At cutoff `t` it fits on `obs_month <= t`, forecasts the next `horizon` months, and scores WAPE, MAE, RMSE, and bias against realized totals. Cohort drift compares retention at a fixed age for early versus later vintages.

## Replicating for a new venture

1. Copy the closest preset in `configs/`.
2. Set `venture.kind`, seed, and `as_of`.
3. Point `data` at synthetic parameters or a folder with `panel.csv` (and `states.csv` / `transitions.csv` for lending).
4. Fill `economics` and at least a `base` scenario plus one adverse case.
5. Run `cohort-forecast validate-config`, then `cohort-forecast run`.

Keep real production extracts out of git. The presets in this repo are 100% synthetic.
