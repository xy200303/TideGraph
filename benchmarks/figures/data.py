"""Benchmark result paths, JSON loading, and schema sanity validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = ROOT / "benchmarks" / "results" / "latest_benchmark_results.json"
FIG_DIR = ROOT / "docs" / "benchmarks" / "figures"


def load_benchmark_data(json_path: Path = JSON_PATH) -> dict[str, Any]:
    if not json_path.exists():
        raise FileNotFoundError(f"Missing benchmark JSON: {json_path}")
    data: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    for required in ("rust", "python_competitors"):
        if required not in data:
            raise KeyError(f"Missing top-level section {required!r} in {json_path}")
    return data
