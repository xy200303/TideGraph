"""Join the two benchmark JSON files into one table.

Usage:
    python compare.py results/tg-1m.json results/gs-1m.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    tidegraph = load(Path(sys.argv[1]))
    graphscope = load(Path(sys.argv[2]))

    print(f"dataset: {tidegraph.get('dataset')}")
    print(
        f"tidegraph {tidegraph.get('version')} vs graphscope {graphscope.get('version')}"
        f" | workers={graphscope.get('workers')}"
    )
    print()
    print(f"{'stage':<28}{'tidegraph ms':>14}{'graphscope ms':>16}{'tg / gs':>10}")
    print("-" * 68)

    def row(label: str, tg: float | None, gs: float | None) -> None:
        if tg is None or gs is None:
            print(f"{label:<28}{'-' if tg is None else f'{tg:.2f}':>14}{'-' if gs is None else f'{gs:.2f}':>16}{'':>10}")
            return
        ratio = gs / tg if tg else float("nan")
        print(f"{label:<28}{tg:>14.2f}{gs:>16.2f}{ratio:>10.2f}")

    row("cold start", tidegraph.get("cold_start_ms"), graphscope.get("cold_start_ms"))
    row("load / project", tidegraph.get("load_ms"), graphscope.get("project_ms"))

    tg_algos = tidegraph.get("algorithms", {})
    gs_algos = graphscope.get("algorithms", {})
    for name in ("pagerank", "wcc", "bfs", "triangles", "louvain"):
        tg_entry = tg_algos.get(name, {})
        gs_entry = gs_algos.get(name, {})
        row(
            name,
            tg_entry.get("median_ms") if isinstance(tg_entry, dict) else None,
            gs_entry.get("median_ms") if isinstance(gs_entry, dict) and "median_ms" in gs_entry else None,
        )
    print()
    for name, entry in gs_algos.items():
        if isinstance(entry, dict) and "unsupported" in entry:
            print(f"graphscope does not support {name}: {entry['unsupported']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
