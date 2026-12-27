from pathlib import Path

import pytest

from cohort_forecast.config import load_config
from cohort_forecast.data import load_dataset

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


@pytest.fixture(scope="session")
def lending_config():
    return load_config(CONFIGS / "fintech_lending.yaml")


@pytest.fixture(scope="session")
def saas_config():
    return load_config(CONFIGS / "saas_subscription.yaml")


@pytest.fixture(scope="session")
def ecommerce_config():
    return load_config(CONFIGS / "ecommerce_repeat.yaml")


@pytest.fixture(scope="session")
def lending_data(lending_config):
    return load_dataset(lending_config)


@pytest.fixture(scope="session")
def saas_data(saas_config):
    return load_dataset(saas_config)
