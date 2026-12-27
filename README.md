# cohort-forecast-kit

Config-driven cohort retention, delinquency roll-rate, LTV/CAC, and stress-tested revenue forecasting. Clone the repo, point a YAML file at a new venture, and reuse the same models, backtests, and reports.

All bundled data is synthetic.

## Architecture

```mermaid
flowchart LR
    Y[configs/*.yaml] --> C[config.py]
    C --> D[data.py]
    D --> M[models.py]
    M --> S[scenarios.py]
    M --> B[backtest.py]
    S --> R[reporting.py]
    B --> R
    CLI[cohort-forecast CLI] --> C
    R --> O[CSV / JSON / Markdown / charts]
```

| Module | Responsibility |
|---|---|
| `config.py` | Pydantic v2 schema and YAML loader |
| `data.py` | Seeded synthetic cohorts, CSV/Parquet load, leakage checks |
| `models.py` | Empirical / Weibull / sBG retention, Markov roll-rates, LTV and payback |
| `scenarios.py` | Macro and churn stress, Monte Carlo bands, base-vs-scenario diffs |
| `backtest.py` | Rolling-origin temporal backtest and cohort drift |
| `reporting.py` | Tables and matplotlib charts |
| `cli.py` | `run`, `backtest`, `compare`, `validate-config`, `generate-sample` |

See [docs/architecture.md](docs/architecture.md) for the config schema and data contract.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q
python scripts/run_demo.py
```

The demo writes sample outputs under `outputs/demo/` for the three presets.

## CLI

```bash
cohort-forecast validate-config configs/fintech_lending.yaml
cohort-forecast generate-sample configs/saas_subscription.yaml --out data/saas
cohort-forecast run configs/fintech_lending.yaml --out outputs
cohort-forecast backtest configs/ecommerce_repeat.yaml --out outputs
cohort-forecast compare configs/fintech_lending.yaml configs/saas_subscription.yaml configs/ecommerce_repeat.yaml
```

`run` fits retention (and Markov roll-rates for lending), computes LTV/CAC and payback, applies every scenario, draws Monte Carlo bands, runs the backtest, and exports:

- `summary.json` / `summary.md`
- `scenario_diffs.csv`
- `retention_heatmap.png`
- `projection_fan.png`
- `backtest_actual_vs_predicted.png`

## Venture presets

| Config | Cohorts | Core models |
|---|---|---|
| `configs/fintech_lending.yaml` | Monthly originations | Markov roll-rates across Current / 30DPD / 60DPD / 90DPD / Charge-off / Paid-off, net yield, expected loss, unemployment and rate stress |
| `configs/saas_subscription.yaml` | Monthly signups | sBG retention, expansion/contraction, NRR, CAC payback, churn stress |
| `configs/ecommerce_repeat.yaml` | Acquisition vintages | Repeat-purchase decay, AOV and contribution margin, seasonal and retention stress |

## Adapting to a new venture

1. Copy the preset closest to the new book (`lending`, `subscription`, or `ecommerce`).
2. Change `venture.name`, `seed`, and `as_of`.
3. Either keep `data.source: synthetic` and edit the generator parameters, or set `data.source` to `csv` / `parquet` and point `data.path` at a folder with `panel.csv` (plus `states.csv` and `transitions.csv` for lending).
4. Set CAC, margin, and the venture-specific yield, ARPU, or AOV.
5. Keep a `base` scenario and add the shocks that matter (unemployment, rates, churn, CAC, seasonality).
6. Validate, then run:

```bash
cohort-forecast validate-config configs/new_venture.yaml
cohort-forecast run configs/new_venture.yaml --out outputs
```

Column names on external files must match the panel contract in [docs/architecture.md](docs/architecture.md). Fits never use rows after the backtest cutoff or after `venture.as_of`.

## Development

```bash
ruff check .
ruff format --check .
pytest
```

## License

MIT
