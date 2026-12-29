"""Compute cost per operation from alternating, paired release builds."""

import json
import math
from pathlib import Path
from statistics import median
import sys


def check(path):
    run = json.loads(Path(path).read_text(encoding="utf8"))
    if len(run["pairs"]) != 20 or run["capacity_bytes"] != 64 << 20:
        raise ValueError("unexpected sweep")
    rows = []
    for i, pair in enumerate(run["pairs"]):
        libs = ["foyer", "lru"]
        if [arm["library"] for arm in pair] != (libs[::-1] if i % 2 else libs):
            raise ValueError("unexpected arm order")
        rows.append({arm["library"]: arm for arm in pair})
    print(Path(path).name, "ns per operation (median, p95)")
    for phase in ["hot", "replace", "pressure"]:
        field = phase + "_ns"
        for library in libs:
            values = sorted(row[library][field] / run[phase] for row in rows)
            if values[0] <= 0:
                raise ValueError("invalid duration")
            print(
                phase,
                library,
                round(median(values), 2),
                round(values[math.ceil(0.95 * len(values)) - 1], 2),
            )
        ratios = [row["foyer"][field] / row["lru"][field] for row in rows]
        print(
            "paired median Foyer/lru",
            round(median(ratios), 2),
            "lru faster",
            sum(x > 1 for x in ratios),
        )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(name)
