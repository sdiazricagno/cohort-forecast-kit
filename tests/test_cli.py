from pathlib import Path

from cohort_forecast.cli import main

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_validate_config_cli() -> None:
    assert main(["validate-config", str(CONFIGS / "saas_subscription.yaml")]) == 0


def test_generate_sample_cli(tmp_path: Path) -> None:
    out = tmp_path / "sample"
    assert main(["generate-sample", str(CONFIGS / "ecommerce_repeat.yaml"), "--out", str(out)]) == 0
    assert (out / "panel.csv").exists()
    assert (out / "panel.parquet").exists()


def test_run_and_backtest_cli(tmp_path: Path) -> None:
    out = tmp_path / "run"
    cfg = str(CONFIGS / "saas_subscription.yaml")
    assert main(["run", cfg, "--out", str(out), "--skip-backtest"]) == 0
    assert (out / "saas_subscription" / "summary.json").exists()
    assert (out / "saas_subscription" / "retention_heatmap.png").exists()
    assert main(["backtest", cfg, "--out", str(out)]) == 0
    assert (out / "saas_subscription" / "backtest_metrics.json").exists()


def test_invalid_config_cli(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("venture: {}\n", encoding="utf-8")
    assert main(["validate-config", str(path)]) == 1
