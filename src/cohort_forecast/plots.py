from pathlib import Path

import matplotlib.pyplot as plt


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_result(result: dict, output_dir: Path) -> list[Path]:
    written: list[Path] = []
    if result["kind"] == "subscription":
        curve = result["curve"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(curve.index, curve.values, marker="o")
        ax.set_xlabel("Months on book")
        ax.set_ylabel("Retention")
        ax.set_title(f"{result['name']}: fitted retention curve")
        path = output_dir / "subscription_retention.png"
        _save(fig, path)
        written.append(path)

        actual = result["panel"].groupby("month")["revenue"].sum() / 1e3
        pred = result["forecast"].groupby("month")["revenue_hat"].sum() / 1e3
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(actual.index, actual.values, label="Actual")
        ax.plot(pred.index, pred.values, label="Forecast", linestyle="--")
        ax.axvline(result["cutoff"], color="black", linewidth=0.8, linestyle=":")
        ax.set_xlabel("Month")
        ax.set_ylabel("Revenue, USD thousand")
        ax.set_title(f"{result['name']}: revenue backtest")
        ax.legend()
        path = output_dir / "subscription_backtest.png"
        _save(fig, path)
        written.append(path)
    else:
        matrix = result["matrix"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        im = ax.imshow(matrix.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(matrix.index)), matrix.index)
        ax.set_title(f"{result['name']}: estimated roll rates")
        fig.colorbar(im, ax=ax, fraction=0.046)
        path = output_dir / "credit_roll_matrix.png"
        _save(fig, path)
        written.append(path)

        actual = result["panel"].groupby("month")["dq_balance"].sum() / 1e6
        pred = result["forecast"].groupby("month")["dq_hat"].sum() / 1e6
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(actual.index, actual.values, label="Actual DQ")
        ax.plot(pred.index, pred.values, label="Forecast DQ", linestyle="--")
        ax.axvline(result["cutoff"], color="black", linewidth=0.8, linestyle=":")
        ax.set_xlabel("Month")
        ax.set_ylabel("DQ balance, USD million")
        ax.set_title(f"{result['name']}: delinquency backtest")
        ax.legend()
        path = output_dir / "credit_backtest.png"
        _save(fig, path)
        written.append(path)
    return written
