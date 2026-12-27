from __future__ import annotations

from pathlib import Path

from cohort_forecast.cli import main

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    ROOT / "configs" / "fintech_lending.yaml",
    ROOT / "configs" / "saas_subscription.yaml",
    ROOT / "configs" / "ecommerce_repeat.yaml",
]


def run() -> int:
    out = ROOT / "outputs" / "demo"
    code = 0
    for config in CONFIGS:
        code = max(code, main(["run", str(config), "--out", str(out)]))
    code = max(code, main(["compare", *[str(c) for c in CONFIGS], "--out", str(out / "compare")]))
    return code


if __name__ == "__main__":
    raise SystemExit(run())
