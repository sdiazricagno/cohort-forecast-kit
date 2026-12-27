from pathlib import Path

import pytest
from pydantic import ValidationError

from cohort_forecast.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "name",
    ["fintech_lending.yaml", "saas_subscription.yaml", "ecommerce_repeat.yaml"],
)
def test_presets_validate(name: str) -> None:
    config = load_config(CONFIGS / name)
    assert config.scenarios[0].name == "base"
    assert config.venture.seed >= 0


def test_unknown_field_rejected(tmp_path: Path) -> None:
    raw = (CONFIGS / "saas_subscription.yaml").read_text(encoding="utf-8")
    path = tmp_path / "bad.yaml"
    path.write_text(raw + "\nnot_a_real_field: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_lending_requires_markov(tmp_path: Path) -> None:
    raw = (CONFIGS / "fintech_lending.yaml").read_text(encoding="utf-8")
    path = tmp_path / "bad.yaml"
    path.write_text(raw.replace("enabled: true", "enabled: false"), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_matrix_must_be_stochastic(tmp_path: Path) -> None:
    raw = (CONFIGS / "fintech_lending.yaml").read_text(encoding="utf-8")
    path = tmp_path / "bad.yaml"
    path.write_text(
        raw.replace("0.938, 0.022, 0.000, 0.000, 0.000, 0.040", "0.938, 0.022, 0.000, 0.000, 0.000, 0.010")
    )
    with pytest.raises(ValidationError):
        load_config(path)
