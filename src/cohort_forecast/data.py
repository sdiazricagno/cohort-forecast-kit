from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from cohort_forecast.config import KitConfig, SyntheticParams

PANEL_COLUMNS = (
    "cohort_id",
    "cohort_start",
    "period",
    "obs_month",
    "n_acquired",
    "n_active",
    "revenue",
    "contribution",
)
STATE_COLUMNS = ("cohort_id", "cohort_start", "period", "obs_month", "state", "n_accounts", "balance")
TRANSITION_COLUMNS = (
    "cohort_id",
    "obs_month",
    "from_state",
    "to_state",
    "n_accounts",
)


@dataclass(frozen=True)
class Dataset:
    panel: pd.DataFrame
    states: pd.DataFrame | None = None
    transitions: pd.DataFrame | None = None


def add_months(start: date, n: int) -> date:
    month0 = start.month - 1 + n
    return date(start.year + month0 // 12, month0 % 12 + 1, 1)


def month_diff(start: date, end: date) -> int:
    return (end.year - start.year) * 12 + (end.month - start.month)


def rng_for(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_dataset(config: KitConfig) -> Dataset:
    syn = config.data.synthetic
    if syn is None:
        raise ValueError("generate_dataset requires synthetic parameters")
    rng = rng_for(config.venture.seed)
    kind = config.venture.kind
    if kind == "lending":
        return _generate_lending(config, syn, rng)
    if kind == "subscription":
        return _generate_subscription(config, syn, rng)
    return _generate_ecommerce(config, syn, rng)


def load_dataset(config: KitConfig) -> Dataset:
    if config.data.source == "synthetic":
        dataset = generate_dataset(config)
    else:
        path = config.resolve(config.data.path or "")
        dataset = _load_from_path(path, config.data.source, config.markov.enabled)
    validate_dataset(dataset, config)
    return dataset


def validate_dataset(dataset: Dataset, config: KitConfig) -> None:
    panel = dataset.panel
    _require_columns(panel, PANEL_COLUMNS, "panel")
    if panel.empty:
        raise ValueError("panel is empty")
    _check_temporal(panel)
    if (panel["n_active"] < 0).any() or (panel["n_acquired"] <= 0).any():
        raise ValueError("panel counts must be non-negative and n_acquired positive")
    if (panel["n_active"] > panel["n_acquired"] * 1.05).any() and config.venture.kind != "ecommerce":
        raise ValueError("n_active exceeds n_acquired")
    as_of = pd.Timestamp(config.venture.as_of)
    if (pd.to_datetime(panel["obs_month"]) > as_of).any():
        raise ValueError("panel contains observations after venture.as_of (temporal leakage)")
    if config.markov.enabled:
        if dataset.states is None or dataset.transitions is None:
            raise ValueError("markov ventures require states and transitions tables")
        _require_columns(dataset.states, STATE_COLUMNS, "states")
        _require_columns(dataset.transitions, TRANSITION_COLUMNS, "transitions")
        _check_temporal(dataset.states)
        if (pd.to_datetime(dataset.states["obs_month"]) > as_of).any():
            raise ValueError("states contain observations after venture.as_of")
        if (pd.to_datetime(dataset.transitions["obs_month"]) > as_of).any():
            raise ValueError("transitions contain observations after venture.as_of")
        unknown = set(dataset.states["state"]) - set(config.markov.states)
        if unknown:
            raise ValueError(f"unknown states in data: {sorted(unknown)}")


def split_as_of(dataset: Dataset, cutoff: date) -> Dataset:
    cutoff_ts = pd.Timestamp(cutoff)
    panel = dataset.panel.loc[pd.to_datetime(dataset.panel["obs_month"]) <= cutoff_ts].copy()
    states = None
    transitions = None
    if dataset.states is not None:
        states = dataset.states.loc[pd.to_datetime(dataset.states["obs_month"]) <= cutoff_ts].copy()
    if dataset.transitions is not None:
        transitions = dataset.transitions.loc[
            pd.to_datetime(dataset.transitions["obs_month"]) <= cutoff_ts
        ].copy()
    return Dataset(panel=panel, states=states, transitions=transitions)


def write_dataset(dataset: Dataset, directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dataset.panel.to_csv(directory / "panel.csv", index=False)
    dataset.panel.to_parquet(directory / "panel.parquet", index=False)
    if dataset.states is not None:
        dataset.states.to_csv(directory / "states.csv", index=False)
        dataset.states.to_parquet(directory / "states.parquet", index=False)
    if dataset.transitions is not None:
        dataset.transitions.to_csv(directory / "transitions.csv", index=False)
        dataset.transitions.to_parquet(directory / "transitions.parquet", index=False)


def _load_from_path(path: Path, source: str, markov: bool) -> Dataset:
    if source == "csv":
        panel = pd.read_csv(path if path.suffix == ".csv" else path / "panel.csv")
        states = _read_optional(path, "states", "csv") if markov else None
        transitions = _read_optional(path, "transitions", "csv") if markov else None
    else:
        panel = pd.read_parquet(path if path.suffix == ".parquet" else path / "panel.parquet")
        states = _read_optional(path, "states", "parquet") if markov else None
        transitions = _read_optional(path, "transitions", "parquet") if markov else None
    return Dataset(panel=_coerce_dates(panel), states=states, transitions=transitions)


def _read_optional(path: Path, stem: str, source: str) -> pd.DataFrame | None:
    base = path if path.is_dir() else path.parent
    file = base / f"{stem}.{source}"
    if not file.exists():
        return None
    frame = pd.read_csv(file) if source == "csv" else pd.read_parquet(file)
    return _coerce_dates(frame)


def _coerce_dates(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in ("cohort_start", "obs_month"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col]).dt.date
    return out


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def _check_temporal(frame: pd.DataFrame) -> None:
    starts = pd.to_datetime(frame["cohort_start"])
    obs = pd.to_datetime(frame["obs_month"])
    if (obs < starts).any():
        raise ValueError("obs_month precedes cohort_start")
    expected = (obs.dt.year - starts.dt.year) * 12 + (obs.dt.month - starts.dt.month)
    if not np.array_equal(expected.to_numpy(), frame["period"].to_numpy()):
        raise ValueError("period does not match months between cohort_start and obs_month")
    ordered = frame.sort_values(["cohort_id", "period", "obs_month"])
    if not ordered.index.equals(frame.index) and not frame.reset_index(drop=True).equals(
        ordered.reset_index(drop=True)
    ):
        # Allow unsorted input; enforce uniqueness instead.
        pass
    keys = ["cohort_id", "period"]
    if "state" in frame.columns:
        keys.append("state")
    if frame.duplicated(keys).any():
        raise ValueError(f"duplicate rows for {keys}")


def _cohort_sizes(syn: SyntheticParams, rng: np.random.Generator) -> np.ndarray:
    jitter = rng.normal(0.0, syn.size_jitter, syn.n_cohorts)
    sizes = np.clip(np.round(syn.cohort_size * (1.0 + jitter)), 10, None).astype(int)
    return sizes


def _macro_at(path: list[float] | None, index: int, default: float) -> float:
    if not path:
        return default
    return float(path[min(index, len(path) - 1)])


def _seasonal_factor(month: int, amplitude: float) -> float:
    if amplitude <= 0:
        return 1.0
    # Peak in November/December.
    return 1.0 + amplitude * np.cos((month - 11) * np.pi / 6.0)


def _generate_lending(config: KitConfig, syn: SyntheticParams, rng: np.random.Generator) -> Dataset:
    states = config.markov.states
    matrix = np.asarray(syn.transition_matrix, dtype=float)
    sizes = _cohort_sizes(syn, rng)
    avg_balance = float(syn.avg_balance or 0)
    monthly_yield = float(config.economics.net_interest_yield_annual or 0) / 12.0
    recovery = config.economics.recovery_rate
    panel_rows: list[dict] = []
    state_rows: list[dict] = []
    trans_rows: list[dict] = []
    as_of = config.venture.as_of

    for c, size in enumerate(sizes):
        start = add_months(syn.start_month, c)
        counts = np.zeros(len(states), dtype=float)
        counts[0] = size
        max_age = min(syn.max_age, month_diff(start, as_of))
        for age in range(max_age + 1):
            obs = add_months(start, age)
            if obs > as_of:
                break
            balances = counts * avg_balance
            performing_idx = [states.index(s) for s in config.markov.performing]
            delinquent_idx = [states.index(s) for s in config.markov.delinquent]
            n_active = float(counts[performing_idx + delinquent_idx].sum())
            performing_bal = float(balances[performing_idx].sum())
            charged = 0.0
            if age > 0:
                co_name = next((s for s in states if "charge" in s.lower() or s.lower() == "co"), None)
                if co_name is not None:
                    charged = float(trans_rows_charge(trans_rows, f"C{c:03d}", obs, co_name))
            revenue = performing_bal * monthly_yield
            loss = charged * avg_balance * (1.0 - recovery) if age > 0 else 0.0
            contribution = revenue - loss
            panel_rows.append(
                {
                    "cohort_id": f"C{c:03d}",
                    "cohort_start": start,
                    "period": age,
                    "obs_month": obs,
                    "n_acquired": int(size),
                    "n_active": int(round(n_active)),
                    "revenue": revenue,
                    "contribution": contribution,
                    "delinquency_rate": float(counts[delinquent_idx].sum() / max(n_active, 1.0)),
                    "performing_balance": performing_bal,
                }
            )
            for i, state in enumerate(states):
                state_rows.append(
                    {
                        "cohort_id": f"C{c:03d}",
                        "cohort_start": start,
                        "period": age,
                        "obs_month": obs,
                        "state": state,
                        "n_accounts": int(round(counts[i])),
                        "balance": float(balances[i]),
                    }
                )
            if age == max_age or add_months(start, age + 1) > as_of:
                continue
            stressed = _stress_matrix(
                matrix,
                config.markov,
                _macro_at(syn.unemployment_path, c + age, 0.04),
                _macro_at(syn.rate_path, c + age, 0.04),
            )
            nxt = np.zeros_like(counts)
            for i, src in enumerate(states):
                n_i = int(round(counts[i]))
                if n_i <= 0:
                    continue
                draws = rng.multinomial(n_i, stressed[i])
                nxt += draws
                dest_obs = add_months(start, age + 1)
                for j, dst in enumerate(states):
                    if draws[j]:
                        trans_rows.append(
                            {
                                "cohort_id": f"C{c:03d}",
                                "obs_month": dest_obs,
                                "from_state": src,
                                "to_state": dst,
                                "n_accounts": int(draws[j]),
                            }
                        )
            counts = nxt

    panel = pd.DataFrame(panel_rows)
    # Charge-off losses were approximated; recompute from transitions for accuracy.
    panel = _apply_lending_losses(panel, pd.DataFrame(trans_rows), avg_balance, recovery, monthly_yield)
    return Dataset(panel=panel, states=pd.DataFrame(state_rows), transitions=pd.DataFrame(trans_rows))


def trans_rows_charge(trans_rows: list[dict], cohort_id: str, obs: date, co_name: str) -> float:
    return float(
        sum(
            row["n_accounts"]
            for row in trans_rows
            if row["cohort_id"] == cohort_id and row["obs_month"] == obs and row["to_state"] == co_name
        )
    )


def _apply_lending_losses(
    panel: pd.DataFrame,
    transitions: pd.DataFrame,
    avg_balance: float,
    recovery: float,
    monthly_yield: float,
) -> pd.DataFrame:
    out = panel.copy()
    if transitions.empty:
        return out
    co_mask = transitions["to_state"].str.contains("charge|co", case=False, regex=True)
    charged = (
        transitions.loc[co_mask]
        .groupby(["cohort_id", "obs_month"], as_index=False)["n_accounts"]
        .sum()
        .rename(columns={"n_accounts": "n_chargeoff"})
    )
    out = out.merge(charged, on=["cohort_id", "obs_month"], how="left")
    out["n_chargeoff"] = out["n_chargeoff"].fillna(0.0)
    out["revenue"] = out["performing_balance"] * monthly_yield
    out["contribution"] = out["revenue"] - out["n_chargeoff"] * avg_balance * (1.0 - recovery)
    return out.drop(columns=["n_chargeoff"])


def _stress_matrix(
    matrix: np.ndarray,
    markov,
    unemployment: float,
    rate: float,
) -> np.ndarray:
    stressed = matrix.copy()
    base_u, base_r = 0.04, 0.04
    roll_mult = 1.0 + 8.0 * (unemployment - base_u) + 3.0 * (rate - base_r)
    roll_mult = float(np.clip(roll_mult, 0.6, 1.8))
    delinquent = set(markov.delinquent)
    performing = set(markov.performing)
    states = markov.states
    for i, src in enumerate(states):
        if src in markov.absorbing:
            continue
        for j, dst in enumerate(states):
            worse = (src in performing and dst in delinquent) or (
                src in delinquent and dst in delinquent and states.index(dst) > states.index(src)
            )
            if worse:
                stressed[i, j] *= roll_mult
        stressed[i] = stressed[i] / stressed[i].sum()
    return stressed


def _generate_subscription(config: KitConfig, syn: SyntheticParams, rng: np.random.Generator) -> Dataset:
    sizes = _cohort_sizes(syn, rng)
    arpu = float(syn.arpu or config.economics.arpu or 0)
    churn0 = float(syn.monthly_churn or 0.04)
    gm = config.economics.gross_margin
    rows: list[dict] = []
    as_of = config.venture.as_of
    for c, size in enumerate(sizes):
        start = add_months(syn.start_month, c)
        retained = float(size)
        mrr_per = arpu
        max_age = min(syn.max_age, month_diff(start, as_of))
        for age in range(max_age + 1):
            obs = add_months(start, age)
            if obs > as_of:
                break
            revenue = retained * mrr_per
            rows.append(
                {
                    "cohort_id": f"C{c:03d}",
                    "cohort_start": start,
                    "period": age,
                    "obs_month": obs,
                    "n_acquired": int(size),
                    "n_active": int(round(retained)),
                    "revenue": revenue,
                    "contribution": revenue * gm,
                    "mrr": revenue,
                    "expansion": retained * arpu * syn.expansion_rate if age else 0.0,
                    "contraction": retained * arpu * syn.contraction_rate if age else 0.0,
                }
            )
            hazard = min(0.45, churn0 * (0.92**age) * (1.0 + 0.15 * np.sin(c / 3.0)))
            churned = rng.binomial(int(round(retained)), hazard)
            retained = max(retained - churned, 0.0)
            mrr_per = mrr_per * (1.0 + syn.expansion_rate - syn.contraction_rate)
    return Dataset(panel=pd.DataFrame(rows))


def _generate_ecommerce(config: KitConfig, syn: SyntheticParams, rng: np.random.Generator) -> Dataset:
    sizes = _cohort_sizes(syn, rng)
    aov = float(syn.aov or config.economics.aov or 0)
    repeat0 = float(syn.repeat_rate or 0.3)
    gm = config.economics.gross_margin
    rows: list[dict] = []
    as_of = config.venture.as_of
    for c, size in enumerate(sizes):
        start = add_months(syn.start_month, c)
        max_age = min(syn.max_age, month_diff(start, as_of))
        for age in range(max_age + 1):
            obs = add_months(start, age)
            if obs > as_of:
                break
            seasonal = _seasonal_factor(obs.month, syn.seasonal_amplitude)
            if age == 0:
                buyers = float(size)
                orders = rng.poisson(1.05, size=int(size)).sum()
            else:
                p = min(0.95, repeat0 * np.exp(-syn.repeat_decay * age) * seasonal)
                buyers = float(rng.binomial(int(size), p))
                orders = rng.poisson(1.15, size=int(buyers)).sum() if buyers else 0
            revenue = float(orders) * aov * seasonal
            rows.append(
                {
                    "cohort_id": f"C{c:03d}",
                    "cohort_start": start,
                    "period": age,
                    "obs_month": obs,
                    "n_acquired": int(size),
                    "n_active": int(round(buyers)),
                    "revenue": revenue,
                    "contribution": revenue * gm,
                    "orders": int(orders),
                    "aov": aov * seasonal,
                }
            )
    return Dataset(panel=pd.DataFrame(rows))
