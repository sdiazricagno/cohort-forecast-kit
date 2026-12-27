import numpy as np
import pandas as pd


def retention_curve(panel: pd.DataFrame, cutoff: int) -> pd.Series:
    hist = panel[panel["month"] <= cutoff]
    curve = hist.groupby("age")["retention"].mean().sort_index()
    if curve.empty:
        raise ValueError("no history available to fit a retention curve")
    max_age = int(panel["age"].max())
    ages = np.arange(0, max_age + 1)
    values = []
    last = 1.0
    for age in ages:
        last = float(curve.loc[age]) if age in curve.index else last * 0.985
        values.append(last)
    out = pd.Series(values, index=ages, name="retention")
    out.iloc[0] = 1.0
    return out.clip(lower=0.01, upper=1.0)


def forecast_subscription(panel: pd.DataFrame, curve: pd.Series, cutoff: int, horizon: int) -> pd.DataFrame:
    last_month = int(panel["month"].max())
    end = min(last_month, cutoff + horizon)
    hist = panel[panel["month"] <= cutoff]
    arpu = float((hist["revenue"] / hist["active"]).median())
    rows = []
    starters = panel.groupby("cohort")["starters"].first()
    for cohort, n0 in starters.items():
        for month in range(int(cohort), end + 1):
            age = month - int(cohort)
            if age < 0 or age not in curve.index:
                continue
            active = float(n0) * float(curve.loc[age])
            rows.append(
                {
                    "cohort": int(cohort),
                    "month": month,
                    "age": age,
                    "active_hat": active,
                    "revenue_hat": active * arpu,
                    "split": "train" if month <= cutoff else "forecast",
                }
            )
    return pd.DataFrame(rows)


def ltv_cac(panel: pd.DataFrame, curve: pd.Series, spec: dict) -> dict:
    margin = float(spec["gross_margin"])
    arpu = float(spec["arpu"])
    cac = float(panel.groupby("cohort")["cac"].first().mean())
    r = float(spec["discount_rate"]) / 12.0
    ltv = 0.0
    for age, retain in curve.items():
        ltv += (arpu * margin * float(retain)) / ((1.0 + r) ** int(age))
    return {
        "cac": cac,
        "ltv": ltv,
        "ltv_cac": ltv / cac if cac else float("nan"),
        "payback_months": _payback(curve, arpu, margin, cac),
    }


def _payback(curve: pd.Series, arpu: float, margin: float, cac: float) -> float:
    cum = 0.0
    for age, retain in curve.items():
        cum += arpu * margin * float(retain)
        if cum >= cac:
            return float(age)
    return float("nan")
