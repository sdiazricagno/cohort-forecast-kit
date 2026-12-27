from datetime import date

import pandas as pd
import pytest

from cohort_forecast.backtest import assert_no_leakage, rolling_cutoffs, run_backtest
from cohort_forecast.data import split_as_of


def test_rolling_origin_has_no_leakage(lending_config, lending_data) -> None:
    cutoffs = rolling_cutoffs(
        lending_data.panel,
        lending_config.backtest.min_train_months,
        lending_config.backtest.horizon,
        lending_config.backtest.step,
    )
    assert cutoffs
    for cutoff in cutoffs:
        train = split_as_of(lending_data, cutoff).panel
        test = lending_data.panel.loc[pd.to_datetime(lending_data.panel["obs_month"]).dt.date > cutoff]
        assert_no_leakage(train, test, cutoff)
        assert pd.to_datetime(train["obs_month"]).max().date() <= cutoff


def test_leakage_detector_flags_overlap() -> None:
    train = pd.DataFrame({"obs_month": [date(2024, 1, 1), date(2024, 3, 1)]})
    test = pd.DataFrame({"obs_month": [date(2024, 3, 1)]})
    with pytest.raises(AssertionError):
        assert_no_leakage(train, test, date(2024, 2, 1))


def test_backtest_metrics_are_finite(saas_config, saas_data) -> None:
    result = run_backtest(saas_config, saas_data)
    for key in ("wape", "mae", "rmse", "bias"):
        assert key in result.metrics
        assert pd.notna(result.metrics[key])
    assert result.metrics["n_forecasts"] > 0
    assert not result.predictions.empty
