import pandas as pd
import pytest

from cohort_forecast.data import generate_dataset, load_dataset, validate_dataset


def test_seed_reproducibility(lending_config) -> None:
    a = generate_dataset(lending_config)
    b = generate_dataset(lending_config)
    pd.testing.assert_frame_equal(a.panel, b.panel)
    pd.testing.assert_frame_equal(a.states, b.states)
    pd.testing.assert_frame_equal(a.transitions, b.transitions)


def test_temporal_ordering(lending_data) -> None:
    panel = lending_data.panel
    starts = pd.to_datetime(panel["cohort_start"])
    obs = pd.to_datetime(panel["obs_month"])
    assert (obs >= starts).all()
    expected = (obs.dt.year - starts.dt.year) * 12 + (obs.dt.month - starts.dt.month)
    assert (expected.to_numpy() == panel["period"].to_numpy()).all()


def test_no_future_observations(lending_config, lending_data) -> None:
    as_of = pd.Timestamp(lending_config.venture.as_of)
    assert (pd.to_datetime(lending_data.panel["obs_month"]) <= as_of).all()
    assert (pd.to_datetime(lending_data.transitions["obs_month"]) <= as_of).all()


def test_loader_rejects_leakage(lending_config, lending_data) -> None:
    leaked = lending_data.panel.copy()
    leaked.loc[leaked.index[-1], "obs_month"] = lending_config.venture.as_of.replace(year=2027)
    leaked.loc[leaked.index[-1], "period"] = 99
    with pytest.raises(ValueError, match="period|leakage|obs_month"):
        validate_dataset(
            type(lending_data)(
                panel=leaked, states=lending_data.states, transitions=lending_data.transitions
            ),
            lending_config,
        )


def test_saas_and_ecommerce_generate(saas_config, ecommerce_config) -> None:
    saas = load_dataset(saas_config)
    ecom = load_dataset(ecommerce_config)
    assert saas.panel["n_acquired"].min() > 0
    assert ecom.panel["revenue"].min() >= 0
    assert saas.states is None
