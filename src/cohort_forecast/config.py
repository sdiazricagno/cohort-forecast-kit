from pathlib import Path
from typing import Any

import yaml

KINDS = {"subscription", "credit"}


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    kind = data.get("kind")
    if kind not in KINDS:
        raise ValueError(f"{path}: kind must be one of {sorted(KINDS)}")
    data.setdefault("name", path.stem)
    data.setdefault("seed", 42)
    data.setdefault("horizon", 6)
    data.setdefault("stress", {})
    return data
