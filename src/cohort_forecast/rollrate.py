import numpy as np
import pandas as pd

from cohort_forecast.simulate import BUCKETS, OPEN


def estimate_roll_matrix(flows: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    hist = flows[flows["month"] < cutoff]
    table = hist.pivot_table(index="src", columns="dest", values="amount", aggfunc="sum", fill_value=0.0)
    table = table.reindex(index=OPEN, columns=BUCKETS, fill_value=0.0)
    rates = table.div(table.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    for src in OPEN:
        if float(rates.loc[src].sum()) == 0.0:
            rates.loc[src, src] = 1.0
    return rates


def apply_stress(matrix: pd.DataFrame, roll_worsen: float = 1.0, cure_mult: float = 1.0) -> pd.DataFrame:
    stressed = matrix.copy()
    worsen_cols = {"current": ["dpd30"], "dpd30": ["dpd60"], "dpd60": ["dpd90"], "dpd90": ["default"]}
    cure_cols = {"dpd30": ["current"], "dpd60": ["current", "dpd30"], "dpd90": ["current", "dpd30", "dpd60"]}
    for src, cols in worsen_cols.items():
        stressed.loc[src, cols] = stressed.loc[src, cols] * roll_worsen
    for src, cols in cure_cols.items():
        stressed.loc[src, cols] = stressed.loc[src, cols] * cure_mult
    stressed = stressed.clip(lower=0.0)
    stressed = stressed.div(stressed.sum(axis=1), axis=0)
    return stressed


def forecast_credit(panel: pd.DataFrame, matrix: pd.DataFrame, cutoff: int, horizon: int) -> pd.DataFrame:
    last_month = int(panel["month"].max())
    end = min(last_month, cutoff + horizon)
    rates = matrix.to_numpy(dtype=float)
    rows = []
    for vintage, group in panel.groupby("vintage"):
        group = group.sort_values("month")
        start = group[group["month"] == cutoff]
        if start.empty:
            first = group.iloc[0]
            state = first[BUCKETS].to_numpy(dtype=float)
            month = int(first["month"])
        else:
            state = start.iloc[0][BUCKETS].to_numpy(dtype=float)
            month = cutoff
        while month <= end:
            rec = {
                "vintage": int(vintage),
                "month": month,
                "split": "train" if month <= cutoff else "forecast",
            }
            for name, value in zip(BUCKETS, state, strict=True):
                rec[f"{name}_hat"] = float(value)
            rec["open_hat"] = float(state[:4].sum())
            rec["dq_hat"] = float(state[1:4].sum())
            rows.append(rec)
            nxt = np.zeros(6)
            for i in range(4):
                nxt += state[i] * rates[i]
            nxt[4] += state[4]
            nxt[5] += state[5]
            state = nxt
            month += 1
    return pd.DataFrame(rows)
