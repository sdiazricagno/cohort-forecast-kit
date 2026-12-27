from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from cohort_forecast.backtest import run_backtest
from cohort_forecast.config import load_config
from cohort_forecast.data import generate_dataset, load_dataset, write_dataset
from cohort_forecast.models import fit_models, latest_state_vector, unit_economics
from cohort_forecast.reporting import export_run, heatmap_from_panel
from cohort_forecast.scenarios import run_scenarios


def cmd_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(f"ok {config.venture.name} ({config.venture.kind})")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    dataset = generate_dataset(config)
    out = Path(args.out)
    write_dataset(dataset, out)
    print(f"wrote synthetic sample to {out}")
    return 0


def _run_one(config_path: str, output_dir: Path, do_backtest: bool) -> dict:
    config = load_config(config_path)
    dataset = load_dataset(config)
    fitted = fit_models(config, dataset.panel, dataset.transitions)
    economics = unit_economics(config, dataset.panel, dataset.states)
    start_state = None
    if dataset.states is not None:
        start_state = latest_state_vector(dataset.states, config.markov.states)
    results, diffs, bands = run_scenarios(
        config, dataset.panel, fitted["retention"], fitted["markov"], start_state
    )
    backtest = run_backtest(config, dataset) if do_backtest else None
    markov = fitted["markov"]
    export_run(
        output_dir,
        venture=config.venture.name,
        economics=economics,
        diffs=diffs,
        bands=bands,
        heatmap=heatmap_from_panel(dataset.panel),
        scenarios=results,
        backtest=backtest,
        markov_matrix=None if markov is None else markov.matrix,
        markov_states=None if markov is None else markov.states,
    )
    payload = {
        "venture": config.venture.name,
        "kind": config.venture.kind,
        "ltv": economics.ltv,
        "cac": economics.cac,
        "ltv_cac": economics.ltv_cac,
        "payback_months": economics.payback_months,
        "nrr": economics.nrr,
        "net_yield": economics.net_yield,
    }
    if backtest is not None:
        payload["backtest"] = backtest.metrics
    return payload


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    out = Path(args.out or config.output_dir) / config.venture.name
    payload = _run_one(args.config, out, do_backtest=not args.skip_backtest)
    print(json.dumps(payload, indent=2, default=str))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    dataset = load_dataset(config)
    result = run_backtest(config, dataset)
    out = Path(args.out or config.output_dir) / config.venture.name
    out.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(out / "backtest_predictions.csv", index=False)
    result.drift.to_csv(out / "cohort_drift.csv", index=False)
    (out / "backtest_metrics.json").write_text(json.dumps(result.metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result.metrics, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    rows = []
    root = Path(args.out or "outputs/compare")
    for config_path in args.configs:
        config = load_config(config_path)
        payload = _run_one(config_path, root / config.venture.name, do_backtest=True)
        rows.append(payload)
    table = pd.json_normalize(rows)
    root.mkdir(parents=True, exist_ok=True)
    table.to_csv(root / "compare.csv", index=False)
    print(table.to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cohort-forecast")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-config", help="validate a venture YAML config")
    validate.add_argument("config")
    validate.set_defaults(func=cmd_validate)

    generate = sub.add_parser("generate-sample", help="write a synthetic cohort sample")
    generate.add_argument("config")
    generate.add_argument("--out", required=True)
    generate.set_defaults(func=cmd_generate)

    run = sub.add_parser("run", help="fit, forecast, stress, and export a venture")
    run.add_argument("config")
    run.add_argument("--out")
    run.add_argument("--skip-backtest", action="store_true")
    run.set_defaults(func=cmd_run)

    backtest = sub.add_parser("backtest", help="run the rolling-origin backtest")
    backtest.add_argument("config")
    backtest.add_argument("--out")
    backtest.set_defaults(func=cmd_backtest)

    compare = sub.add_parser("compare", help="run and compare multiple venture configs")
    compare.add_argument("configs", nargs="+")
    compare.add_argument("--out")
    compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1
