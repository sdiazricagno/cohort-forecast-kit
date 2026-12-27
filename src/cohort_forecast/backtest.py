import numpy as np
import pandas as pd


def mape(actual: np.ndarray, pred: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.abs(actual) > 1e-9
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(pred[mask] - actual[mask]) / np.abs(actual[mask])))


def bias(actual: np.ndarray, pred: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    denom = np.mean(np.abs(actual))
    if denom <= 1e-9:
        return float("nan")
    return float(np.mean(pred - actual) / denom)


def score_subscription(panel: pd.DataFrame, forecast: pd.DataFrame, cutoff: int) -> dict:
    actual = panel[panel["month"] > cutoff][["cohort", "month", "revenue", "active"]]
    merged = actual.merge(forecast, on=["cohort", "month"], how="inner")
    monthly = merged.groupby("month")[["revenue", "revenue_hat"]].sum()
    return {
        "n_rows": int(len(merged)),
        "revenue_mape": mape(merged["revenue"], merged["revenue_hat"]),
        "revenue_bias": bias(merged["revenue"], merged["revenue_hat"]),
        "active_mape": mape(merged["active"], merged["active_hat"]),
        "monthly_revenue_mape": mape(monthly["revenue"], monthly["revenue_hat"]),
        "actual_forecast_revenue": float(merged["revenue"].sum()),
        "predicted_forecast_revenue": float(merged["revenue_hat"].sum()),
    }


def score_credit(panel: pd.DataFrame, forecast: pd.DataFrame, cutoff: int) -> dict:
    actual = panel[panel["month"] > cutoff][["vintage", "month", "dq_balance", "open_balance", "default"]]
    merged = actual.merge(forecast, on=["vintage", "month"], how="inner")
    monthly = merged.groupby("month")[["dq_balance", "dq_hat"]].sum()
    return {
        "n_rows": int(len(merged)),
        "dq_mape": mape(merged["dq_balance"], merged["dq_hat"]),
        "dq_bias": bias(merged["dq_balance"], merged["dq_hat"]),
        "open_mape": mape(merged["open_balance"], merged["open_hat"]),
        "monthly_dq_mape": mape(monthly["dq_balance"], monthly["dq_hat"]),
        "actual_forecast_dq": float(merged["dq_balance"].sum()),
        "predicted_forecast_dq": float(merged["dq_hat"].sum()),
    }
