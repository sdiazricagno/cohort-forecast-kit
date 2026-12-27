import sys

from cohort_forecast.cli import main

CONFIGS = ["configs/subscription.yaml", "configs/credit.yaml"]

if __name__ == "__main__":
    raise SystemExit(main([*CONFIGS, "--results-json", "docs/results.json", *sys.argv[1:]]))
