from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln

from cohort_forecast.config import KitConfig


@dataclass(frozen=True)
class RetentionFit:
    model: str
    ages: np.ndarray
    survival: np.ndarray
    params: dict[str, float]


@dataclass(frozen=True)
class MarkovFit:
    states: list[str]
    matrix: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class UnitEconomics:
    ltv: float
    cac: float
    ltv_cac: float
    payback_months: int | None
    cumulative_cm: np.ndarray
    nrr: float | None
    net_yield: float | None
    expected_loss: float | None


def monthly_discount(annual: float) -> float:
    return (1.0 + annual) ** (1.0 / 12.0) - 1.0


def empirical_retention(panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    frame = panel.copy()
    frame["retention"] = frame["n_active"] / frame["n_acquired"]
    grouped = frame.groupby("period", as_index=False)["retention"].mean()
    ages = grouped["period"].to_numpy(dtype=float)
    survival = grouped["retention"].to_numpy(dtype=float)
    survival = np.clip(survival, 1e-6, 1.0)
    if ages[0] == 0:
        survival[0] = min(1.0, max(survival[0], 1e-6))
    return ages, survival


def weibull_survival(ages: np.ndarray, shape: float, scale: float) -> np.ndarray:
    t = np.maximum(ages, 0.0)
    return np.exp(-((t / scale) ** shape))


def fit_weibull(ages: np.ndarray, survival: np.ndarray) -> dict[str, float]:
    mask = ages > 0
    x = ages[mask]
    y = np.clip(survival[mask], 1e-6, 1.0 - 1e-9)

    def loss(theta: np.ndarray) -> float:
        shape, scale = np.exp(theta)
        pred = weibull_survival(x, shape, scale)
        return float(np.mean((pred - y) ** 2))

    result = minimize(loss, x0=np.log([1.1, 12.0]), method="Nelder-Mead")
    shape, scale = np.exp(result.x)
    return {"shape": float(shape), "scale": float(scale)}


def sbg_survival(ages: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    t = np.maximum(ages, 0.0)
    return np.exp(betaln(alpha, beta + t) - betaln(alpha, beta))


def fit_sbg(ages: np.ndarray, survival: np.ndarray) -> dict[str, float]:
    mask = ages > 0
    x = ages[mask]
    y = np.clip(survival[mask], 1e-6, 1.0 - 1e-9)

    def loss(theta: np.ndarray) -> float:
        alpha, beta = np.exp(theta)
        pred = sbg_survival(x, alpha, beta)
        return float(np.mean((pred - y) ** 2))

    result = minimize(loss, x0=np.log([0.8, 3.5]), method="Nelder-Mead")
    alpha, beta = np.exp(result.x)
    return {"alpha": float(alpha), "beta": float(beta)}


def fit_retention(panel: pd.DataFrame, model: str) -> RetentionFit:
    ages, survival = empirical_retention(panel)
    if model == "empirical":
        return RetentionFit(model=model, ages=ages, survival=survival, params={})
    if model == "weibull":
        params = fit_weibull(ages, survival)
        fitted = weibull_survival(ages, params["shape"], params["scale"])
        fitted[ages == 0] = survival[ages == 0]
        return RetentionFit(model=model, ages=ages, survival=fitted, params=params)
    if model == "sbg":
        params = fit_sbg(ages, survival)
        fitted = sbg_survival(ages, params["alpha"], params["beta"])
        fitted[ages == 0] = survival[ages == 0]
        return RetentionFit(model=model, ages=ages, survival=fitted, params=params)
    raise ValueError(f"unknown retention model {model!r}")


def predict_survival(fit: RetentionFit, horizon: int) -> np.ndarray:
    ages = np.arange(horizon + 1, dtype=float)
    if fit.model == "weibull":
        surv = weibull_survival(ages, fit.params["shape"], fit.params["scale"])
        surv[0] = 1.0
        return surv
    if fit.model == "sbg":
        surv = sbg_survival(ages, fit.params["alpha"], fit.params["beta"])
        surv[0] = 1.0
        return surv
    last = float(fit.survival[-1])
    out = np.empty(horizon + 1, dtype=float)
    for t in range(horizon + 1):
        if t < len(fit.survival):
            out[t] = fit.survival[t]
        else:
            decay = fit.survival[-1] / max(fit.survival[-2], 1e-6) if len(fit.survival) > 1 else 0.95
            out[t] = last * (decay ** (t - len(fit.survival) + 1))
    return np.clip(out, 0.0, 1.0)


def retention_heatmap(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy()
    frame["retention"] = frame["n_active"] / frame["n_acquired"]
    heat = frame.pivot_table(index="cohort_id", columns="period", values="retention", aggfunc="mean")
    return heat.sort_index()


def estimate_markov(transitions: pd.DataFrame, states: list[str], laplace: float = 0.5) -> MarkovFit:
    index = {s: i for i, s in enumerate(states)}
    counts = np.full((len(states), len(states)), laplace, dtype=float)
    for src, dst, n in transitions[["from_state", "to_state", "n_accounts"]].itertuples(index=False):
        counts[index[src], index[dst]] += float(n)
    for i, state in enumerate(states):
        if state in _absorbing_guess(states, transitions):
            counts[i, :] = 0.0
            counts[i, i] = 1.0
    matrix = counts / counts.sum(axis=1, keepdims=True)
    return MarkovFit(states=states, matrix=matrix, counts=counts)


def _absorbing_guess(states: list[str], transitions: pd.DataFrame) -> set[str]:
    absorbing: set[str] = set()
    for state in states:
        outbound = transitions.loc[transitions["from_state"] == state]
        if outbound.empty:
            continue
        stay = outbound.loc[outbound["to_state"] == state, "n_accounts"].sum()
        total = outbound["n_accounts"].sum()
        if total > 0 and stay / total > 0.995:
            absorbing.add(state)
    return absorbing


def apply_absorbing(fit: MarkovFit, absorbing: list[str]) -> MarkovFit:
    matrix = fit.matrix.copy()
    counts = fit.counts.copy()
    for state in absorbing:
        i = fit.states.index(state)
        matrix[i, :] = 0.0
        matrix[i, i] = 1.0
        counts[i, :] = 0.0
        counts[i, i] = 1.0
    return MarkovFit(states=fit.states, matrix=matrix, counts=counts)


def row_stochastic(matrix: np.ndarray, atol: float = 1e-8) -> bool:
    if np.any(matrix < -atol):
        return False
    return bool(np.allclose(matrix.sum(axis=1), 1.0, atol=atol))


def project_markov(start: np.ndarray, matrix: np.ndarray, horizon: int) -> np.ndarray:
    path = np.zeros((horizon + 1, matrix.shape[0]), dtype=float)
    path[0] = start
    for t in range(horizon):
        path[t + 1] = path[t] @ matrix
    return path


def latest_state_vector(states: pd.DataFrame, state_names: list[str]) -> np.ndarray:
    last = states["obs_month"].max()
    snap = states.loc[states["obs_month"] == last]
    totals = snap.groupby("state")["n_accounts"].sum()
    return np.array([float(totals.get(name, 0.0)) for name in state_names], dtype=float)


def contribution_curve(panel: pd.DataFrame) -> np.ndarray:
    frame = panel.copy()
    frame["cm_per"] = frame["contribution"] / frame["n_acquired"]
    grouped = frame.groupby("period")["cm_per"].mean()
    max_age = int(grouped.index.max())
    curve = np.zeros(max_age + 1, dtype=float)
    for age, value in grouped.items():
        curve[int(age)] = float(value)
    return curve


def discounted_cumulative(cashflows: np.ndarray, annual_rate: float) -> np.ndarray:
    r = monthly_discount(annual_rate)
    discounted = cashflows / (1.0 + r) ** np.arange(len(cashflows))
    return np.cumsum(discounted)


def payback_period(cumulative_cm: np.ndarray, cac: float) -> int | None:
    hits = np.where(cumulative_cm >= cac)[0]
    if len(hits) == 0:
        return None
    return int(hits[0])


def ltv_cac_ratio(ltv: float, cac: float) -> float:
    return ltv / cac


def net_revenue_retention(panel: pd.DataFrame) -> float | None:
    if "mrr" not in panel.columns:
        return None
    start = panel.loc[panel["period"] == 0, ["cohort_id", "mrr"]].rename(columns={"mrr": "mrr0"})
    last = panel.sort_values("period").groupby("cohort_id", as_index=False).tail(1)[["cohort_id", "mrr"]]
    merged = start.merge(last, on="cohort_id")
    # Restrict to cohorts with at least 12 months when available.
    ages = panel.groupby("cohort_id")["period"].max()
    mature = ages[ages >= 12].index
    if len(mature):
        merged = merged.loc[merged["cohort_id"].isin(mature)]
    denom = float(merged["mrr0"].sum())
    if denom <= 0:
        return None
    return float(merged["mrr"].sum() / denom)


def lending_net_yield(panel: pd.DataFrame) -> float | None:
    if "performing_balance" not in panel.columns:
        return None
    bal = float(panel["performing_balance"].sum())
    if bal <= 0:
        return None
    return float(panel["contribution"].sum() / bal * 12.0)


def expected_loss_rate(states: pd.DataFrame | None, absorbing_loss: str | None) -> float | None:
    if states is None or absorbing_loss is None:
        return None
    snap_month = states["obs_month"].max()
    snap = states.loc[states["obs_month"] == snap_month]
    total = float(snap["n_accounts"].sum())
    if total <= 0:
        return None
    lost = float(snap.loc[snap["state"] == absorbing_loss, "n_accounts"].sum())
    return lost / total


def unit_economics(config: KitConfig, panel: pd.DataFrame, states: pd.DataFrame | None) -> UnitEconomics:
    curve = contribution_curve(panel)
    horizon = config.retention.horizon_months
    if len(curve) < horizon + 1:
        tail = curve[-1] if len(curve) else 0.0
        curve = np.pad(curve, (0, horizon + 1 - len(curve)), constant_values=tail * 0.97)
    else:
        curve = curve[: horizon + 1]
    cumulative = discounted_cumulative(curve, config.retention.discount_rate_annual)
    ltv = float(cumulative[-1])
    cac = float(config.economics.cac)
    loss_state = None
    if config.markov.enabled:
        loss_state = next((s for s in config.markov.absorbing if "charge" in s.lower()), None)
    return UnitEconomics(
        ltv=ltv,
        cac=cac,
        ltv_cac=ltv_cac_ratio(ltv, cac),
        payback_months=payback_period(cumulative, cac),
        cumulative_cm=cumulative,
        nrr=net_revenue_retention(panel),
        net_yield=lending_net_yield(panel),
        expected_loss=expected_loss_rate(states, loss_state),
    )


def forecast_revenue(
    panel: pd.DataFrame,
    survival: np.ndarray,
    horizon: int,
    revenue_per_active: float | None = None,
) -> pd.DataFrame:
    last_month = pd.to_datetime(panel["obs_month"]).max()
    hist = (
        panel.groupby("obs_month", as_index=False)[["revenue", "n_active", "n_acquired"]]
        .sum()
        .sort_values("obs_month")
    )
    if revenue_per_active is None:
        active = panel.loc[panel["n_active"] > 0]
        revenue_per_active = float((active["revenue"] / active["n_active"]).median())
    rows = []
    cohorts = panel.groupby("cohort_id", as_index=False).agg(
        cohort_start=("cohort_start", "first"),
        n_acquired=("n_acquired", "first"),
        last_period=("period", "max"),
        last_active=("n_active", "last"),
    )
    for step in range(1, horizon + 1):
        month = (last_month + pd.offsets.MonthBegin(step)).date()
        revenue = 0.0
        active = 0.0
        for row in cohorts.itertuples(index=False):
            age = int(row.last_period) + step
            surv_now = survival[min(int(row.last_period), len(survival) - 1)]
            surv_fut = survival[min(age, len(survival) - 1)]
            scale = surv_fut / max(surv_now, 1e-6)
            n_act = float(row.last_active) * scale
            active += n_act
            revenue += n_act * revenue_per_active
        rows.append({"obs_month": month, "revenue": revenue, "n_active": active, "step": step})
    return pd.DataFrame(rows), hist


def fit_models(config: KitConfig, panel: pd.DataFrame, transitions: pd.DataFrame | None) -> dict:
    retention = fit_retention(panel, config.retention.model)
    markov = None
    if config.markov.enabled:
        if transitions is None or transitions.empty:
            raise ValueError("markov fit requires transitions")
        markov = apply_absorbing(
            estimate_markov(transitions, config.markov.states, config.markov.laplace),
            config.markov.absorbing,
        )
        if not row_stochastic(markov.matrix):
            raise ValueError("estimated Markov matrix is not row-stochastic")
    return {"retention": retention, "markov": markov}
