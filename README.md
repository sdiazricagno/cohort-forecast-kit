# Cohort forecast kit

**Santiago Diaz Ricagno, Lead Data Scientist**

A config-driven kit for two cohort problems that share the same backtest loop: subscription retention with LTV/CAC, and credit-vintage roll rates with a delinquency forecast. Each case is a YAML file. The runner builds a seeded synthetic panel, fits the forecasting object on history up to a cutoff, scores the next six months against the held-out path, and then reapplies the same machinery under a stress overlay.

The published numbers come from `configs/subscription.yaml` and `configs/credit.yaml`. The panels are synthetic.

## What the kit answers

| Config | Question | Hold-out result |
| --- | --- | --- |
| `subscription.yaml` | Can a months-on-book retention curve forecast the next six months of SaaS revenue, and what is LTV/CAC? | Monthly revenue MAPE **0.34%**, LTV/CAC **2.92x** |
| `credit.yaml` | Do estimated roll rates forecast vintage delinquency, and how much does a worse roll/cure mix lift DQ? | Monthly DQ MAPE **1.35%**, current→30 DPD **5.85%** |

Stress moves the unit economics and the credit book in the expected direction. A 25% higher churn hazard, 15% higher CAC and 5% lower ARPU cuts LTV/CAC from **2.92x** to **2.28x** and stretches undiscounted payback from 5 months to 6. Worsening roll-forward rates by 35% and cutting cures by 15% lifts horizon DQ from **$6.51m** to **$8.52m**.

## Method

**Subscription panel.** Eighteen monthly cohorts are originated over 24 months. Retention follows a floor-plus-exponential curve in age, with small cohort noise. Revenue is active customers times ARPU.

**Retention forecast.** The kit averages observed retention by months-on-book using only rows at or before the cutoff. Ages beyond the observed history decay the last fitted rate. Each cohort is then projected forward from its original size. ARPU is the median of `revenue / active` on the training window, so the hold-out months are not used to set the price.

**LTV/CAC.** LTV is discounted gross margin along the fitted retention curve. CAC is the mean origination cost on the training cohorts. Payback is the first age at which cumulative undiscounted margin recovers CAC.

**Credit panel.** Sixteen card vintages move through current, 30, 60, 90, default and prepaid. Month-to-month flows are recorded so the roll-rate matrix is estimated from transitions, then applied back to the cutoff stocks.

**Backtest.** The cutoff is the last month minus the configured horizon. Forecasts after the cutoff are scored with MAPE and bias at cohort/vintage level and after aggregating to calendar months.

**Stress.** Subscription stress resimulates the panel at a higher hazard and lower ARPU, then lifts CAC. Credit stress multiplies worsening rolls, shrinks cures, and renormalizes each row of the matrix.

## Results

### Subscription retention and revenue

![Fitted retention by months on book](docs/subscription_retention.png)

Retention starts at 100% and declines toward the low-50s by month 23. That curve, fit on months 0–17, is enough to forecast the last six months.

![Actual and forecast subscription revenue](docs/subscription_backtest.png)

Hold-out revenue is **$1.362m** against a forecast of **$1.364m**. Cohort-level revenue MAPE is **2.09%**. Monthly MAPE is **0.34%**, with a bias of **+0.14%**. Active-customer MAPE is **1.41%**.

| Metric | Base | Stress |
| --- | ---: | ---: |
| CAC | $182 | $209 |
| LTV | $531 | $477 |
| LTV/CAC | 2.92x | 2.28x |
| Payback | 5 months | 6 months |

### Credit roll rates and delinquency

![Estimated roll-rate matrix](docs/credit_roll_matrix.png)

The estimated matrix recovers the generator: current accounts stay current with high probability, and 90 DPD rolls to default at **30.0%**. Current to 30 DPD is **5.85%**.

![Actual and forecast DQ balance](docs/credit_backtest.png)

On the six-month hold-out, vintage-level DQ MAPE is **5.75%**. After summing vintages by month, MAPE falls to **1.35%**. Open-balance MAPE is **1.35%**. The forecast is slightly high: bias is **+1.25%**.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python run_forecast.py
pytest
```

`python run_forecast.py` fits both published configs, writes charts to `docs/`, and dumps metrics to `docs/results.json`. The same entry point is `python -m cohort_forecast configs/subscription.yaml`.

| Path | Role |
| --- | --- |
| `configs/` | Subscription and credit case files, including stress overlays |
| `src/cohort_forecast/` | Panel generators, retention, roll rates, backtest, charts, CLI |
| `run_forecast.py` | Reproduces the published run |
| `tests/` | Curve shape, matrix rows, stress direction, backtest error |
| `docs/` | Charts and the metrics dump |

## Limitations

The retention model is a single age curve. It does not carry cohort quality, price changes, or seasonality. That is why the synthetic hold-out error is small: the generator is close to the estimator.

LTV uses a constant ARPU and gross margin. Expansion revenue, refunds and variable servicing cost are omitted. Payback is undiscounted.

Roll rates are estimated from recorded bucket flows. A stock-only delinquency tape would not identify the same matrix. The stress is a mechanical change to those rates, with no macro overlay and no cure lag beyond one month.

Both panels are synthetic and short. The backtest is a six-month hold-out on one cutoff, which is a regression check rather than a full rolling-origin study.

## License

MIT. See [LICENSE](LICENSE).
