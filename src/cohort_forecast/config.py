from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

VentureKind = Literal["lending", "subscription", "ecommerce"]
RetentionModel = Literal["empirical", "weibull", "sbg"]
DataSource = Literal["synthetic", "csv", "parquet"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VentureMeta(StrictModel):
    name: str
    kind: VentureKind
    seed: int = 42
    currency: str = "USD"
    as_of: date


class SyntheticParams(StrictModel):
    start_month: date
    n_cohorts: int = Field(ge=4)
    max_age: int = Field(ge=3)
    cohort_size: int = Field(ge=20)
    size_jitter: float = Field(default=0.08, ge=0.0, le=0.5)
    avg_balance: float | None = Field(default=None, gt=0)
    arpu: float | None = Field(default=None, gt=0)
    aov: float | None = Field(default=None, gt=0)
    monthly_churn: float | None = Field(default=None, gt=0, lt=1)
    expansion_rate: float = Field(default=0.0, ge=0.0, le=0.5)
    contraction_rate: float = Field(default=0.0, ge=0.0, le=0.5)
    repeat_rate: float | None = Field(default=None, gt=0, lt=1)
    repeat_decay: float = Field(default=0.12, ge=0.0, le=1.0)
    seasonal_amplitude: float = Field(default=0.0, ge=0.0, le=0.8)
    transition_matrix: list[list[float]] | None = None
    unemployment_path: list[float] | None = None
    rate_path: list[float] | None = None


class DataConfig(StrictModel):
    source: DataSource = "synthetic"
    path: str | None = None
    synthetic: SyntheticParams | None = None

    @model_validator(mode="after")
    def _source_fields(self) -> DataConfig:
        if self.source == "synthetic" and self.synthetic is None:
            raise ValueError("synthetic data requires data.synthetic")
        if self.source != "synthetic" and not self.path:
            raise ValueError(f"{self.source} data requires data.path")
        return self


class RetentionConfig(StrictModel):
    model: RetentionModel = "weibull"
    discount_rate_annual: float = Field(default=0.12, ge=0.0, le=0.5)
    horizon_months: int = Field(default=24, ge=3, le=120)


class MarkovConfig(StrictModel):
    enabled: bool = False
    states: list[str] = Field(default_factory=list)
    absorbing: list[str] = Field(default_factory=list)
    performing: list[str] = Field(default_factory=list)
    delinquent: list[str] = Field(default_factory=list)
    laplace: float = Field(default=0.5, ge=0.0)

    @model_validator(mode="after")
    def _states(self) -> MarkovConfig:
        if not self.enabled:
            return self
        if len(self.states) < 2:
            raise ValueError("markov.states must list at least two states")
        unknown = set(self.absorbing + self.performing + self.delinquent) - set(self.states)
        if unknown:
            raise ValueError(f"markov references unknown states: {sorted(unknown)}")
        return self


class EconomicsConfig(StrictModel):
    cac: float = Field(gt=0)
    gross_margin: float = Field(gt=0, le=1)
    net_interest_yield_annual: float | None = Field(default=None, ge=0, le=1)
    cost_of_funds_annual: float = Field(default=0.0, ge=0, le=1)
    servicing_rate_annual: float = Field(default=0.0, ge=0, le=1)
    recovery_rate: float = Field(default=0.0, ge=0, le=1)
    expected_loss_rate: float | None = Field(default=None, ge=0, le=1)
    arpu: float | None = Field(default=None, gt=0)
    aov: float | None = Field(default=None, gt=0)


class ScenarioConfig(StrictModel):
    name: str
    retention_mult: float = Field(default=1.0, gt=0, le=2)
    churn_mult: float = Field(default=1.0, gt=0, le=3)
    roll_forward_mult: float = Field(default=1.0, gt=0, le=3)
    unemployment_delta: float = Field(default=0.0, ge=-0.1, le=0.2)
    rate_delta: float = Field(default=0.0, ge=-0.1, le=0.2)
    unemployment_elasticity: float = Field(default=0.0, ge=0, le=20)
    rate_elasticity: float = Field(default=0.0, ge=-10, le=10)
    cac_mult: float = Field(default=1.0, gt=0, le=3)
    aov_mult: float = Field(default=1.0, gt=0, le=3)
    yield_mult: float = Field(default=1.0, gt=0, le=2)
    seasonal_stress: float = Field(default=0.0, ge=-0.5, le=0.5)


class MonteCarloConfig(StrictModel):
    n_draws: int = Field(default=120, ge=10, le=5000)
    seed: int = 42
    retention_sigma: float = Field(default=0.04, ge=0, le=0.5)
    roll_sigma: float = Field(default=0.06, ge=0, le=0.5)
    revenue_sigma: float = Field(default=0.05, ge=0, le=0.5)


class BacktestConfig(StrictModel):
    min_train_months: int = Field(default=8, ge=3)
    horizon: int = Field(default=4, ge=1, le=24)
    step: int = Field(default=2, ge=1)
    target: Literal["revenue", "n_active", "delinquency_rate"] = "revenue"
    drift_age: int = Field(default=3, ge=1)
    drift_threshold: float = Field(default=0.05, ge=0, le=1)


class ForecastConfig(StrictModel):
    horizon: int = Field(default=12, ge=1, le=60)


class KitConfig(StrictModel):
    venture: VentureMeta
    data: DataConfig
    retention: RetentionConfig = Field(default_factory=RetentionConfig)
    markov: MarkovConfig = Field(default_factory=MarkovConfig)
    economics: EconomicsConfig
    scenarios: list[ScenarioConfig]
    monte_carlo: MonteCarloConfig = Field(default_factory=MonteCarloConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    output_dir: str = "outputs"
    base_dir: Path = Field(default=Path("."), exclude=True)

    @model_validator(mode="after")
    def _venture_rules(self) -> KitConfig:
        if not self.scenarios:
            raise ValueError("at least one scenario is required")
        names = [s.name for s in self.scenarios]
        if len(names) != len(set(names)):
            raise ValueError("scenario names must be unique")
        if "base" not in names:
            raise ValueError("scenarios must include a 'base' case")
        kind = self.venture.kind
        if kind == "lending":
            if not self.markov.enabled:
                raise ValueError("lending ventures require markov.enabled")
            if self.economics.net_interest_yield_annual is None:
                raise ValueError("lending ventures require economics.net_interest_yield_annual")
            if self.data.source == "synthetic":
                syn = self.data.synthetic
                assert syn is not None
                if syn.avg_balance is None:
                    raise ValueError("lending synthetic data requires avg_balance")
                if syn.transition_matrix is None:
                    raise ValueError("lending synthetic data requires transition_matrix")
                _validate_matrix(syn.transition_matrix, self.markov.states)
        if kind == "subscription" and self.data.source == "synthetic":
            syn = self.data.synthetic
            assert syn is not None
            if syn.arpu is None or syn.monthly_churn is None:
                raise ValueError("subscription synthetic data requires arpu and monthly_churn")
        if kind == "ecommerce" and self.data.source == "synthetic":
            syn = self.data.synthetic
            assert syn is not None
            if syn.aov is None or syn.repeat_rate is None:
                raise ValueError("ecommerce synthetic data requires aov and repeat_rate")
        return self

    def resolve(self, relative: str) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else (self.base_dir / path).resolve()


def _validate_matrix(matrix: list[list[float]], states: list[str]) -> None:
    n = len(states)
    if len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError("transition_matrix must be square with one row per markov state")
    for i, row in enumerate(matrix):
        if any(p < 0 for p in row):
            raise ValueError(f"transition_matrix row {i} has a negative probability")
        total = sum(row)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"transition_matrix row {i} sums to {total:.6f}, expected 1")


def load_config(path: str | Path) -> KitConfig:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    config = KitConfig.model_validate(raw)
    config.base_dir = path.parent.parent if path.parent.name == "configs" else path.parent
    return config
