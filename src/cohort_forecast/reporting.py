from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cohort_forecast.backtest import BacktestResult
from cohort_forecast.models import UnitEconomics, retention_heatmap
from cohort_forecast.scenarios import ScenarioResult


def export_run(
    output_dir: str | Path,
    *,
    venture: str,
    economics: UnitEconomics,
    diffs: pd.DataFrame,
    bands: pd.DataFrame,
    heatmap: pd.DataFrame,
    scenarios: list[ScenarioResult],
    backtest: BacktestResult | None = None,
    markov_matrix: np.ndarray | None = None,
    markov_states: list[str] | None = None,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    summary = {
        "venture": venture,
        "ltv": economics.ltv,
        "cac": economics.cac,
        "ltv_cac": economics.ltv_cac,
        "payback_months": economics.payback_months,
        "nrr": economics.nrr,
        "net_yield": economics.net_yield,
        "expected_loss": economics.expected_loss,
        "scenarios": diffs.to_dict(orient="records"),
    }
    if backtest is not None:
        summary["backtest"] = backtest.metrics
    json_path = output_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    paths["summary_json"] = json_path

    diffs.to_csv(output_dir / "scenario_diffs.csv", index=False)
    bands.to_csv(output_dir / "monte_carlo_bands.csv", index=False)
    heatmap.to_csv(output_dir / "retention_heatmap.csv")
    paths["scenario_diffs"] = output_dir / "scenario_diffs.csv"

    md = _markdown_summary(venture, economics, diffs, backtest)
    md_path = output_dir / "summary.md"
    md_path.write_text(md, encoding="utf-8")
    paths["summary_md"] = md_path

    paths["heatmap"] = _plot_heatmap(heatmap, output_dir / "retention_heatmap.png", venture)
    base = next(s for s in scenarios if s.name == "base")
    paths["fan"] = _plot_fan(bands, base, output_dir / "projection_fan.png", venture)
    if backtest is not None:
        backtest.predictions.to_csv(output_dir / "backtest_predictions.csv", index=False)
        backtest.drift.to_csv(output_dir / "cohort_drift.csv", index=False)
        paths["backtest"] = _plot_backtest(
            backtest.predictions, output_dir / "backtest_actual_vs_predicted.png", venture
        )
    if markov_matrix is not None and markov_states is not None:
        matrix_df = pd.DataFrame(markov_matrix, index=markov_states, columns=markov_states)
        matrix_df.to_csv(output_dir / "markov_matrix.csv")
    return paths


def _markdown_summary(
    venture: str,
    economics: UnitEconomics,
    diffs: pd.DataFrame,
    backtest: BacktestResult | None,
) -> str:
    payback = "n/a" if economics.payback_months is None else str(economics.payback_months)
    lines = [
        f"# {venture} forecast summary",
        "",
        f"- LTV: {economics.ltv:,.2f}",
        f"- CAC: {economics.cac:,.2f}",
        f"- LTV/CAC: {economics.ltv_cac:,.2f}",
        f"- CAC payback (months): {payback}",
    ]
    if economics.nrr is not None:
        lines.append(f"- NRR: {economics.nrr:.3f}")
    if economics.net_yield is not None:
        lines.append(f"- Net yield: {economics.net_yield:.3f}")
    if economics.expected_loss is not None:
        lines.append(f"- Charge-off share: {economics.expected_loss:.3f}")
    lines.extend(["", "## Scenario diffs", "", _frame_markdown(diffs), ""])
    if backtest is not None:
        m = backtest.metrics
        lines.extend(
            [
                "## Backtest",
                "",
                f"- WAPE: {m['wape']:.3f}",
                f"- MAE: {m['mae']:.3f}",
                f"- RMSE: {m['rmse']:.3f}",
                f"- Bias: {m['bias']:.3f}",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def _plot_heatmap(heatmap: pd.DataFrame, path: Path, venture: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    data = heatmap.to_numpy(dtype=float)
    image = ax.imshow(data, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_title(f"{venture}: cohort retention")
    ax.set_xlabel("Months on book")
    ax.set_ylabel("Cohort")
    ax.set_yticks(range(len(heatmap.index)))
    ax.set_yticklabels(list(heatmap.index), fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _plot_fan(bands: pd.DataFrame, base: ScenarioResult, path: Path, venture: str) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = bands["period"].to_numpy()
    ax.fill_between(x, bands["p10"], bands["p90"], color="#9ecae1", alpha=0.7, label="p10–p90")
    ax.plot(x, bands["p50"], color="#08519c", label="p50")
    ax.plot(x, base.revenue_path, color="#e6550d", linestyle="--", label="base")
    if base.delinquency_path is not None:
        ax2 = ax.twinx()
        ax2.plot(x, base.delinquency_path, color="#756bb1", label="delinquency")
        ax2.set_ylabel("Delinquency rate")
        ax2.set_ylim(0, max(0.2, float(np.nanmax(base.delinquency_path)) * 1.3))
    ax.set_title(f"{venture}: revenue projection fan")
    ax.set_xlabel("Forecast month")
    ax.set_ylabel("Contribution / revenue proxy")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _plot_backtest(predictions: pd.DataFrame, path: Path, venture: str) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    frame = predictions.sort_values(["cutoff", "step"])
    ax.plot(range(len(frame)), frame["actual"], label="actual", color="#08519c")
    ax.plot(range(len(frame)), frame["predicted"], label="predicted", color="#e6550d")
    ax.set_title(f"{venture}: rolling-origin backtest")
    ax.set_xlabel("Forecast point")
    ax.set_ylabel("Target")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def heatmap_from_panel(panel: pd.DataFrame) -> pd.DataFrame:
    return retention_heatmap(panel)


def _frame_markdown(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for record in frame.itertuples(index=False):
        cells = []
        for value in record:
            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append("" if value is None else str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])
