from pathlib import Path

from cohort_forecast.config import load_config
from cohort_forecast.engine import run_config
from cohort_forecast.retention import retention_curve
from cohort_forecast.simulate import simulate_credit, simulate_subscription

ROOT = Path(__file__).resolve().parents[1]


def test_subscription_retention_starts_at_one_and_declines():
    config = load_config(ROOT / "configs/subscription.yaml")
    panel = simulate_subscription(config)
    curve = retention_curve(panel, cutoff=12)
    assert abs(curve.loc[0] - 1.0) < 1e-12
    assert curve.loc[6] < curve.loc[1]
    result = run_config(config)
    assert result["metrics"]["ltv_cac"] > 1.0
    assert result["stress"]["ltv_cac"] < result["metrics"]["ltv_cac"]
    assert result["metrics"]["revenue_mape"] < 0.25


def test_credit_roll_matrix_rows_sum_to_one():
    config = load_config(ROOT / "configs/credit.yaml")
    result = run_config(config)
    row_sums = result["matrix"].sum(axis=1)
    assert ((row_sums - 1.0).abs() < 1e-9).all()
    assert result["metrics"]["dq_mape"] < 0.6
    assert result["stress"]["dq_horizon"] > result["stress"]["base_dq_horizon"]
    assert result["metrics"]["dq_mape"] < 0.25
    panel = simulate_credit(config)
    assert (panel["open_balance"] >= 0).all()
    assert result["metrics"]["roll_dpd90_to_default"] > 0.2
