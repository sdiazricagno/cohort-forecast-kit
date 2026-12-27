from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cohort_forecast.config import KitConfig, ScenarioConfig
from cohort_forecast.models import (
    MarkovFit,
    RetentionFit,
    discounted_cumulative,
    ltv_cac_ratio,
    payback_period,
    predict_survival,
    project_markov,
    row_stochastic,
)


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    survival: np.ndarray
    revenue_path: np.ndarray
    ltv: float
    cac: float
    ltv_cac: float
    payback_months: int | None
    delinquency_path: np.ndarray | None
    markov: np.ndarray | None


def apply_scenario_survival(base: np.ndarray, scenario: ScenarioConfig) -> np.ndarray:
    hazard_mult = scenario.churn_mult / max(scenario.retention_mult, 1e-6)
    hazard_mult *= 1.0 + scenario.unemployment_elasticity * scenario.unemployment_delta
    hazard_mult *= 1.0 + scenario.rate_elasticity * scenario.rate_delta
    hazard_mult = float(np.clip(hazard_mult, 0.2, 3.0))
    out = np.empty_like(base)
    out[0] = base[0]
    for t in range(1, len(base)):
        prev = max(base[t - 1], 1e-9)
        step_surv = np.clip(base[t] / prev, 1e-6, 1.0)
        hazard = 1.0 - step_surv
        stressed = np.clip(1.0 - hazard * hazard_mult, 0.0, 1.0)
        out[t] = out[t - 1] * stressed
    if scenario.seasonal_stress:
        ages = np.arange(len(out))
        out *= 1.0 + scenario.seasonal_stress * np.sin(ages * np.pi / 6.0)
        out = np.clip(out, 0.0, 1.0)
        out[0] = min(1.0, max(out[0], base[0]))
    return out


def apply_scenario_markov(matrix: np.ndarray, config: KitConfig, scenario: ScenarioConfig) -> np.ndarray:
    stressed = matrix.copy()
    roll = scenario.roll_forward_mult
    roll *= 1.0 + scenario.unemployment_elasticity * scenario.unemployment_delta
    roll *= 1.0 + max(scenario.rate_elasticity, 0.0) * scenario.rate_delta
    roll = float(np.clip(roll, 0.3, 3.0))
    states = config.markov.states
    performing = set(config.markov.performing)
    delinquent = set(config.markov.delinquent)
    absorbing = set(config.markov.absorbing)
    for i, src in enumerate(states):
        if src in absorbing:
            continue
        for j, dst in enumerate(states):
            worse = (src in performing and dst in delinquent) or (
                src in delinquent
                and dst in delinquent | absorbing
                and dst != src
                and "paid" not in dst.lower()
            )
            if worse:
                stressed[i, j] *= roll
        stressed[i] = stressed[i] / stressed[i].sum()
    if not row_stochastic(stressed):
        raise ValueError("stressed Markov matrix is not row-stochastic")
    return stressed


def scenario_cashflows(
    config: KitConfig,
    panel: pd.DataFrame,
    survival: np.ndarray,
    scenario: ScenarioConfig,
) -> np.ndarray:
    acquired = float(panel.groupby("cohort_id")["n_acquired"].first().mean())
    active = panel.loc[panel["n_active"] > 0]
    rev_per = (
        float((active["revenue"] / active["n_active"]).median()) * scenario.aov_mult * scenario.yield_mult
    )
    gm = config.economics.gross_margin
    horizon = len(survival) - 1
    cm = survival * acquired * rev_per * gm / acquired
    return cm[: horizon + 1]


def evaluate_scenario(
    config: KitConfig,
    panel: pd.DataFrame,
    retention: RetentionFit,
    markov: MarkovFit | None,
    scenario: ScenarioConfig,
    start_state: np.ndarray | None = None,
) -> ScenarioResult:
    horizon = config.forecast.horizon
    base_surv = predict_survival(retention, horizon)
    survival = apply_scenario_survival(base_surv, scenario)
    cashflows = scenario_cashflows(config, panel, survival, scenario)
    cumulative = discounted_cumulative(cashflows, config.retention.discount_rate_annual)
    cac = config.economics.cac * scenario.cac_mult
    ltv = float(cumulative[-1])
    delinquency = None
    stressed_matrix = None
    if markov is not None and start_state is not None:
        stressed_matrix = apply_scenario_markov(markov.matrix, config, scenario)
        path = project_markov(start_state, stressed_matrix, horizon)
        delinq_idx = [markov.states.index(s) for s in config.markov.delinquent]
        live_idx = [markov.states.index(s) for s in config.markov.performing + config.markov.delinquent]
        live = path[:, live_idx].sum(axis=1)
        delinquency = path[:, delinq_idx].sum(axis=1) / np.maximum(live, 1.0)
    revenue_path = cashflows * float(panel.groupby("cohort_id")["n_acquired"].first().mean())
    return ScenarioResult(
        name=scenario.name,
        survival=survival,
        revenue_path=revenue_path,
        ltv=ltv,
        cac=cac,
        ltv_cac=ltv_cac_ratio(ltv, cac),
        payback_months=payback_period(cumulative, cac),
        delinquency_path=delinquency,
        markov=stressed_matrix,
    )


def scenario_diff_table(results: list[ScenarioResult]) -> pd.DataFrame:
    base = next(r for r in results if r.name == "base")
    rows = []
    for result in results:
        rows.append(
            {
                "scenario": result.name,
                "ltv": result.ltv,
                "cac": result.cac,
                "ltv_cac": result.ltv_cac,
                "payback_months": result.payback_months,
                "ltv_delta": result.ltv - base.ltv,
                "ltv_cac_delta": result.ltv_cac - base.ltv_cac,
                "terminal_survival": float(result.survival[-1]),
                "survival_delta": float(result.survival[-1] - base.survival[-1]),
                "revenue_horizon": float(result.revenue_path.sum()),
                "revenue_delta": float(result.revenue_path.sum() - base.revenue_path.sum()),
                "terminal_delinquency": (
                    None if result.delinquency_path is None else float(result.delinquency_path[-1])
                ),
            }
        )
    return pd.DataFrame(rows)


def monte_carlo_bands(
    config: KitConfig,
    panel: pd.DataFrame,
    retention: RetentionFit,
    markov: MarkovFit | None,
    scenario: ScenarioConfig,
    start_state: np.ndarray | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.monte_carlo.seed)
    horizon = config.forecast.horizon
    draws = []
    base = evaluate_scenario(config, panel, retention, markov, scenario, start_state)
    for _ in range(config.monte_carlo.n_draws):
        ret_shock = float(rng.normal(0.0, config.monte_carlo.retention_sigma))
        rev_shock = float(rng.normal(0.0, config.monte_carlo.revenue_sigma))
        shocked = scenario.model_copy(
            update={
                "retention_mult": max(0.2, scenario.retention_mult * (1.0 + ret_shock)),
                "aov_mult": max(0.2, scenario.aov_mult * (1.0 + rev_shock)),
                "roll_forward_mult": max(
                    0.2,
                    scenario.roll_forward_mult
                    * (1.0 + float(rng.normal(0.0, config.monte_carlo.roll_sigma))),
                ),
            }
        )
        result = evaluate_scenario(config, panel, retention, markov, shocked, start_state)
        draws.append(result.revenue_path)
    stacked = np.vstack(draws)
    months = np.arange(horizon + 1)
    return pd.DataFrame(
        {
            "period": months,
            "p10": np.quantile(stacked, 0.10, axis=0),
            "p50": np.quantile(stacked, 0.50, axis=0),
            "p90": np.quantile(stacked, 0.90, axis=0),
            "base": base.revenue_path,
        }
    )


def run_scenarios(
    config: KitConfig,
    panel: pd.DataFrame,
    retention: RetentionFit,
    markov: MarkovFit | None,
    start_state: np.ndarray | None = None,
) -> tuple[list[ScenarioResult], pd.DataFrame, pd.DataFrame]:
    results = [
        evaluate_scenario(config, panel, retention, markov, scenario, start_state)
        for scenario in config.scenarios
    ]
    diffs = scenario_diff_table(results)
    base = next(s for s in config.scenarios if s.name == "base")
    bands = monte_carlo_bands(config, panel, retention, markov, base, start_state)
    return results, diffs, bands
