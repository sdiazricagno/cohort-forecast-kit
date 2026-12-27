from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from cohort_forecast.config import KitConfig
from cohort_forecast.data import Dataset, add_months, split_as_of
from cohort_forecast.models import fit_retention, predict_survival


@dataclass(frozen=True)
class BacktestResult:
    predictions: pd.DataFrame
    metrics: dict[str, float]
    drift: pd.DataFrame
    cutoffs: list[date]


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denom = float(np.sum(np.abs(actual)))
    if denom <= 0:
        return 0.0
    return float(np.sum(np.abs(actual - predicted)) / denom)


def bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(predicted - actual))


def rolling_cutoffs(panel: pd.DataFrame, min_train_months: int, horizon: int, step: int) -> list[date]:
    months = sorted(pd.to_datetime(panel["obs_month"]).dt.date.unique())
    if len(months) < min_train_months + horizon:
        raise ValueError("not enough history for the configured backtest window")
    cutoffs = []
    last_origin = len(months) - horizon - 1
    for idx in range(min_train_months - 1, last_origin + 1, step):
        cutoffs.append(months[idx])
    return cutoffs


def assert_no_leakage(train: pd.DataFrame, test: pd.DataFrame, cutoff: date) -> None:
    train_max = pd.to_datetime(train["obs_month"]).max().date()
    test_min = pd.to_datetime(test["obs_month"]).min().date()
    if train_max > cutoff:
        raise AssertionError(f"train obs_month {train_max} is after cutoff {cutoff}")
    if test_min <= cutoff:
        raise AssertionError(f"test obs_month {test_min} is not after cutoff {cutoff}")
    if train_max >= test_min:
        raise AssertionError("train and test windows overlap")


def _target_series(panel: pd.DataFrame, target: str) -> pd.DataFrame:
    if target == "delinquency_rate":
        if "delinquency_rate" not in panel.columns:
            raise ValueError("delinquency_rate target requires a delinquency_rate column")
        rows = []
        for month, group in panel.groupby("obs_month"):
            weights = np.maximum(group["n_active"].to_numpy(dtype=float), 1.0)
            actual = float(np.average(group["delinquency_rate"].to_numpy(dtype=float), weights=weights))
            rows.append({"obs_month": month, "actual": actual})
        return pd.DataFrame(rows)
    return panel.groupby("obs_month", as_index=False)[target].sum().rename(columns={target: "actual"})


def _forecast_target(
    train: pd.DataFrame,
    cutoff: date,
    horizon: int,
    target: str,
    model: str,
) -> pd.DataFrame:
    retention = fit_retention(train, model)
    survival = predict_survival(retention, int(train["period"].max()) + horizon)
    rows = []
    cohorts = train.groupby("cohort_id", as_index=False).agg(
        n_acquired=("n_acquired", "first"),
        last_period=("period", "max"),
        last_active=("n_active", "last"),
        last_revenue=("revenue", "last"),
    )
    active = train.loc[train["n_active"] > 0]
    rev_per = float((active["revenue"] / active["n_active"]).median()) if len(active) else 0.0
    delinq = None
    if target == "delinquency_rate" and "delinquency_rate" in train.columns:
        delinq = float(train["delinquency_rate"].tail(6).mean())
    for step in range(1, horizon + 1):
        month = add_months(cutoff, step)
        pred_active = 0.0
        pred_revenue = 0.0
        for row in cohorts.itertuples(index=False):
            age = int(row.last_period) + step
            surv_now = survival[min(int(row.last_period), len(survival) - 1)]
            surv_fut = survival[min(age, len(survival) - 1)]
            n_act = float(row.last_active) * (surv_fut / max(surv_now, 1e-6))
            pred_active += n_act
            pred_revenue += n_act * rev_per
        if target == "revenue":
            predicted = pred_revenue
        elif target == "n_active":
            predicted = pred_active
        else:
            predicted = delinq if delinq is not None else 0.0
        rows.append({"obs_month": month, "predicted": predicted, "cutoff": cutoff, "step": step})
    return pd.DataFrame(rows)


def cohort_drift(panel: pd.DataFrame, age: int, threshold: float) -> pd.DataFrame:
    frame = panel.loc[panel["period"] == age, ["cohort_id", "cohort_start", "n_active", "n_acquired"]].copy()
    if frame.empty:
        return pd.DataFrame(columns=["cohort_id", "retention", "baseline", "delta", "drift_flag"])
    frame["retention"] = frame["n_active"] / frame["n_acquired"]
    frame = frame.sort_values("cohort_start")
    baseline = float(frame["retention"].iloc[: max(len(frame) // 2, 1)].mean())
    frame["baseline"] = baseline
    frame["delta"] = frame["retention"] - baseline
    frame["drift_flag"] = frame["delta"].abs() > threshold
    return frame.reset_index(drop=True)


def run_backtest(config: KitConfig, dataset: Dataset) -> BacktestResult:
    panel = dataset.panel
    cutoffs = rolling_cutoffs(
        panel,
        config.backtest.min_train_months,
        config.backtest.horizon,
        config.backtest.step,
    )
    target = config.backtest.target
    actuals = _target_series(panel, target)
    actuals["obs_month"] = pd.to_datetime(actuals["obs_month"]).dt.date
    pieces = []
    for cutoff in cutoffs:
        train_ds = split_as_of(dataset, cutoff)
        test = panel.loc[
            (pd.to_datetime(panel["obs_month"]).dt.date > cutoff)
            & (pd.to_datetime(panel["obs_month"]).dt.date <= add_months(cutoff, config.backtest.horizon))
        ]
        assert_no_leakage(train_ds.panel, test, cutoff)
        forecast = _forecast_target(
            train_ds.panel, cutoff, config.backtest.horizon, target, config.retention.model
        )
        merged = forecast.merge(actuals, on="obs_month", how="left")
        pieces.append(merged)
    predictions = pd.concat(pieces, ignore_index=True).dropna(subset=["actual"])
    actual = predictions["actual"].to_numpy(dtype=float)
    predicted = predictions["predicted"].to_numpy(dtype=float)
    metrics = {
        "wape": wape(actual, predicted),
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "bias": bias(actual, predicted),
        "n_forecasts": float(len(predictions)),
        "n_cutoffs": float(len(cutoffs)),
    }
    drift = cohort_drift(panel, config.backtest.drift_age, config.backtest.drift_threshold)
    return BacktestResult(predictions=predictions, metrics=metrics, drift=drift, cutoffs=cutoffs)
