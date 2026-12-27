import argparse
import json
from pathlib import Path

from cohort_forecast.engine import run_path
from cohort_forecast.plots import plot_result


def _clean(value):
    if isinstance(value, float):
        return None if value != value else round(value, 6)
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cohort-forecast")
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--output", default="docs")
    parser.add_argument("--results-json", default="")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args(argv)

    summary = []
    for path in args.configs:
        result = run_path(path)
        metrics = {k: _clean(v) for k, v in result["metrics"].items()}
        stress = {k: _clean(v) for k, v in result["stress"].items()}
        print(f"{result['name']} [{result['kind']}] cutoff={result['cutoff']} horizon={result['horizon']}")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
        print("  stress:")
        for key, value in stress.items():
            print(f"    {key}: {value}")
        if not args.skip_plots:
            plot_result(result, Path(args.output))
        summary.append(
            {
                "config": str(path),
                "name": result["name"],
                "kind": result["kind"],
                "cutoff": result["cutoff"],
                "metrics": metrics,
                "stress": stress,
            }
        )
    if args.results_json:
        Path(args.results_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0
