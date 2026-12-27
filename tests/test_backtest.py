import numpy as np

from cohort_forecast.backtest import bias, mape


def test_mape_and_bias_zero_on_perfect_forecast():
    actual = np.array([10.0, 20.0, 30.0])
    assert mape(actual, actual) == 0.0
    assert bias(actual, actual) == 0.0
    assert mape(actual, actual * 1.1) > 0.09
