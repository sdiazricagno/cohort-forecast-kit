import numpy as np
import pandas as pd


def simulate_subscription(config: dict) -> pd.DataFrame:
    spec = config["panel"]
    rng = np.random.default_rng(int(config["seed"]))
    n_cohorts = int(spec["n_cohorts"])
    n_months = int(spec["n_months"])
    floor = float(spec["retention_floor"])
    hazard = float(spec["hazard"])
    arpu = float(spec["arpu"])
    rows = []
    for cohort in range(n_cohorts):
        starters = max(int(rng.normal(spec["customers_mean"], spec["customers_sd"])), 50)
        cac = float(spec["cac"]) * float(rng.normal(1.0, 0.04))
        for month in range(cohort, n_months):
            age = month - cohort
            retain = floor + (1.0 - floor) * np.exp(-hazard * age)
            retain *= float(rng.normal(1.0, 0.015))
            retain = float(np.clip(retain, 0.05, 1.0 if age == 0 else 0.99))
            if age == 0:
                retain = 1.0
            active = starters * retain
            revenue = active * arpu * float(rng.normal(1.0, 0.02))
            rows.append(
                {
                    "cohort": cohort,
                    "month": month,
                    "age": age,
                    "starters": starters,
                    "active": active,
                    "retention": active / starters,
                    "revenue": revenue,
                    "cac": cac,
                }
            )
    return pd.DataFrame(rows)


BUCKETS = ["current", "dpd30", "dpd60", "dpd90", "default", "prepaid"]
OPEN = ["current", "dpd30", "dpd60", "dpd90"]


def _base_matrix() -> np.ndarray:
    # rows: from current, dpd30, dpd60, dpd90; cols: current, dpd30, dpd60, dpd90, default, prepaid
    return np.array(
        [
            [0.90, 0.06, 0.00, 0.00, 0.00, 0.04],
            [0.35, 0.40, 0.20, 0.00, 0.00, 0.05],
            [0.10, 0.20, 0.40, 0.25, 0.00, 0.05],
            [0.05, 0.05, 0.15, 0.40, 0.30, 0.05],
        ],
        dtype=float,
    )


def simulate_credit(config: dict) -> pd.DataFrame:
    panel, _ = simulate_credit_with_flows(config)
    return panel


def simulate_credit_with_flows(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    spec = config["panel"]
    rng = np.random.default_rng(int(config["seed"]))
    n_vintages = int(spec["n_vintages"])
    n_months = int(spec["n_months"])
    matrix = _base_matrix()
    rows = []
    flows = []
    for vintage in range(n_vintages):
        accounts = max(int(rng.normal(spec["accounts_mean"], 80)), 200)
        balance = accounts * float(spec["balance_mean"]) * float(rng.normal(1.0, 0.03))
        state = np.array([balance, 0.0, 0.0, 0.0, 0.0, 0.0])
        for month in range(vintage, n_months):
            age = month - vintage
            rec = {
                "vintage": vintage,
                "month": month,
                "age": age,
                "accounts": accounts,
            }
            for name, value in zip(BUCKETS, state, strict=True):
                rec[name] = float(value)
            rec["open_balance"] = float(state[:4].sum())
            rec["dq_balance"] = float(state[1:4].sum())
            rows.append(rec)
            if month + 1 < n_months:
                shocked = matrix + rng.normal(0.0, 0.008, size=matrix.shape)
                shocked = np.clip(shocked, 0.0, None)
                shocked = shocked / shocked.sum(axis=1, keepdims=True)
                nxt = np.zeros(6)
                for i, src in enumerate(OPEN):
                    moved = state[i] * shocked[i]
                    nxt += moved
                    for j, dest in enumerate(BUCKETS):
                        flows.append(
                            {
                                "vintage": vintage,
                                "month": month,
                                "src": src,
                                "dest": dest,
                                "amount": float(moved[j]),
                            }
                        )
                nxt[4] += state[4]
                nxt[5] += state[5]
                state = nxt
    return pd.DataFrame(rows), pd.DataFrame(flows)
