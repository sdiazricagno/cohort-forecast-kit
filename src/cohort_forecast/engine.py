from pathlib import Path
from typing import Any

import pandas as pd

from cohort_forecast.backtest import score_credit, score_subscription
from cohort_forecast.config import load_config
from cohort_forecast.retention import forecast_subscription, ltv_cac, retention_curve
from cohort_forecast.rollrate import apply_stress, estimate_roll_matrix, forecast_credit
from cohort_forecast.simulate import simulate_credit_with_flows, simulate_subscription


def run_config(config: dict[str, Any]) -> dict[str, Any]:
    horizon = int(config["horizon"])
    if config["kind"] == "subscription":
        panel = simulate_subscription(config)
        cutoff = int(panel["month"].max()) - horizon
        curve = retention_curve(panel, cutoff)
        forecast = forecast_subscription(panel, curve, cutoff, horizon)
        metrics = score_subscription(panel, forecast, cutoff)
        unit = ltv_cac(panel[panel["month"] <= cutoff], curve, config["panel"])
        stressed_cfg = dict(config)
        stressed_panel_cfg = dict(config["panel"])
        stress = config.get("stress") or {}
        stressed_panel_cfg["hazard"] = float(config["panel"]["hazard"]) * float(
            stress.get("hazard_mult", 1.0)
        )
        stressed_panel_cfg["arpu"] = float(config["panel"]["arpu"]) * float(stress.get("arpu_mult", 1.0))
        stressed_cfg["panel"] = stressed_panel_cfg
        stressed_panel = simulate_subscription(stressed_cfg)
        stressed_curve = retention_curve(stressed_panel, cutoff)
        stressed_unit = ltv_cac(
            stressed_panel[stressed_panel["month"] <= cutoff], stressed_curve, stressed_panel_cfg
        )
        stressed_unit["cac"] *= float(stress.get("cac_mult", 1.0))
        stressed_unit["ltv_cac"] = stressed_unit["ltv"] / stressed_unit["cac"]
        return {
            "name": config["name"],
            "kind": "subscription",
            "cutoff": cutoff,
            "horizon": horizon,
            "panel": panel,
            "forecast": forecast,
            "curve": curve,
            "metrics": {**metrics, **unit},
            "stress": stressed_unit,
        }

    panel, flows = simulate_credit_with_flows(config)
    cutoff = int(panel["month"].max()) - horizon
    matrix = estimate_roll_matrix(flows, cutoff)
    forecast = forecast_credit(panel, matrix, cutoff, horizon)
    metrics = score_credit(panel, forecast, cutoff)
    stress = config.get("stress") or {}
    stressed = apply_stress(
        matrix,
        roll_worsen=float(stress.get("roll_worsen", 1.0)),
        cure_mult=float(stress.get("cure_mult", 1.0)),
    )
    stressed_forecast = forecast_credit(panel, stressed, cutoff, horizon)
    last = stressed_forecast[stressed_forecast["month"] == cutoff + horizon]
    base_last = forecast[forecast["month"] == cutoff + horizon]
    metrics["roll_current_to_dpd30"] = float(matrix.loc["current", "dpd30"])
    metrics["roll_dpd90_to_default"] = float(matrix.loc["dpd90", "default"])
    return {
        "name": config["name"],
        "kind": "credit",
        "cutoff": cutoff,
        "horizon": horizon,
        "panel": panel,
        "forecast": forecast,
        "matrix": matrix,
        "metrics": metrics,
        "stress": {
            "dq_horizon": float(last["dq_hat"].sum()) if not last.empty else float("nan"),
            "base_dq_horizon": float(base_last["dq_hat"].sum()) if not base_last.empty else float("nan"),
            "default_horizon": float(last["default_hat"].sum()) if not last.empty else float("nan"),
        },
        "stressed_forecast": stressed_forecast,
    }


def run_path(path: str | Path) -> dict[str, Any]:
    return run_config(load_config(path))


def monthly_subscription(result: dict) -> pd.DataFrame:
    actual = result["panel"].groupby("month")["revenue"].sum()
    pred = result["forecast"].groupby("month")["revenue_hat"].sum()
    return pd.DataFrame({"actual": actual, "forecast": pred})
