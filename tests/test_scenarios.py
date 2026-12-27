from cohort_forecast.models import fit_models, latest_state_vector
from cohort_forecast.scenarios import run_scenarios, scenario_diff_table


def test_adverse_scenario_reduces_ltv(saas_config, saas_data) -> None:
    fitted = fit_models(saas_config, saas_data.panel, saas_data.transitions)
    results, diffs, bands = run_scenarios(saas_config, saas_data.panel, fitted["retention"], fitted["markov"])
    base = next(r for r in results if r.name == "base")
    shock = next(r for r in results if r.name == "churn_shock")
    assert shock.ltv < base.ltv
    assert shock.survival[-1] < base.survival[-1]
    row = diffs.loc[diffs["scenario"] == "churn_shock"].iloc[0]
    assert row["ltv_delta"] < 0
    assert set(bands.columns) >= {"p10", "p50", "p90", "base"}
    assert (bands["p10"] <= bands["p90"]).all()


def test_scenario_diff_base_is_zero(lending_config, lending_data) -> None:
    fitted = fit_models(lending_config, lending_data.panel, lending_data.transitions)
    start = latest_state_vector(lending_data.states, lending_config.markov.states)
    results, diffs, _ = run_scenarios(
        lending_config, lending_data.panel, fitted["retention"], fitted["markov"], start
    )
    base = diffs.loc[diffs["scenario"] == "base"].iloc[0]
    assert abs(base["ltv_delta"]) < 1e-9
    assert abs(base["revenue_delta"]) < 1e-9
    table = scenario_diff_table(results)
    assert list(table["scenario"]) == [s.name for s in lending_config.scenarios]


def test_monte_carlo_is_deterministic(saas_config, saas_data) -> None:
    fitted = fit_models(saas_config, saas_data.panel, saas_data.transitions)
    _, _, bands_a = run_scenarios(saas_config, saas_data.panel, fitted["retention"], fitted["markov"])
    _, _, bands_b = run_scenarios(saas_config, saas_data.panel, fitted["retention"], fitted["markov"])
    assert bands_a["p50"].tolist() == bands_b["p50"].tolist()
