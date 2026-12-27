import numpy as np

from cohort_forecast.models import (
    apply_absorbing,
    discounted_cumulative,
    estimate_markov,
    fit_retention,
    ltv_cac_ratio,
    payback_period,
    predict_survival,
    project_markov,
    row_stochastic,
    unit_economics,
)


def test_markov_row_stochastic_conservation(lending_config, lending_data) -> None:
    fit = apply_absorbing(
        estimate_markov(
            lending_data.transitions, lending_config.markov.states, lending_config.markov.laplace
        ),
        lending_config.markov.absorbing,
    )
    assert row_stochastic(fit.matrix)
    start = np.array([1000.0, 40.0, 15.0, 8.0, 0.0, 0.0])
    path = project_markov(start, fit.matrix, 12)
    totals = path.sum(axis=1)
    assert np.allclose(totals, totals[0], atol=1e-6)
    assert np.allclose(fit.matrix[4], [0, 0, 0, 0, 1, 0])
    assert np.allclose(fit.matrix[5], [0, 0, 0, 0, 0, 1])


def test_retention_curves_decrease(saas_data, saas_config) -> None:
    fit = fit_retention(saas_data.panel, saas_config.retention.model)
    surv = predict_survival(fit, 12)
    assert surv[0] == 1.0
    assert surv[-1] < surv[1]
    assert np.all(surv >= 0) and np.all(surv <= 1)


def test_lending_preset_ltv_covers_cac(lending_config, lending_data) -> None:
    econ = unit_economics(lending_config, lending_data.panel, lending_data.states)
    assert econ.ltv > econ.cac
    assert econ.net_yield is not None and econ.net_yield > 0
    assert econ.expected_loss is not None and 0 < econ.expected_loss < 0.2


def test_ltv_cac_and_payback_identities(saas_config, saas_data) -> None:
    econ = unit_economics(saas_config, saas_data.panel, saas_data.states)
    assert econ.ltv_cac == ltv_cac_ratio(econ.ltv, econ.cac)
    curve = econ.cumulative_cm
    recomputed = payback_period(curve, econ.cac)
    assert recomputed == econ.payback_months
    if econ.payback_months is not None:
        t = econ.payback_months
        assert curve[t] >= econ.cac
        if t > 0:
            assert curve[t - 1] < econ.cac


def test_discounted_cumulative_identity() -> None:
    cashflows = np.array([10.0, 10.0, 10.0])
    cum = discounted_cumulative(cashflows, 0.0)
    assert np.allclose(cum, [10.0, 20.0, 30.0])
    assert payback_period(cum, 20.0) == 1
    assert payback_period(cum, 31.0) is None
