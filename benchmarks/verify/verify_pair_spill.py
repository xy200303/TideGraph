"""Recheck the standalone Top-K spill runs with two graph sizes per policy."""

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

CASES = [("union", 32801), ("mutual", 32801), ("mutual", 131101), ("union", 131101)]


def verify(rows):
    if len(rows) != len(CASES) * 2:
        raise ValueError("expected two fresh processes for each policy and size")
    for run, (policy, nodes) in zip(rows, CASES + CASES[::-1], strict=True):
        k, tile = 9, 1024
        # The first K nodes connect to all other nodes in union mode.
        # The remaining nodes have K neighbors each. Mutual retains a clique.
        edges = k * (nodes - 1) + (nodes - k) * k if policy == "union" else k * (k + 1)
        if not (
            run["policy"] == policy
            and run["nodes"] == run["verified_rows"] == nodes
            and run["top_k"] == k
            and run["tile_nodes"] == tile
            and run["entries"] == edges
            and run["pair_bucket_peak_entries"] == (nodes + tile) * k
            and run["pair_sort_bytes"] == nodes * k * 12 + 4096
            and run["host_limit_bytes"] == 20 << 20
            and run["usable_bytes"] == 16 << 20
            and 0 < run["reserved_peak_bytes"] <= run["usable_bytes"]
            and 0
            < run["largest_allocation_bytes"]
            <= run["peak_heap_bytes"]
            <= run["usable_bytes"]
            and run["largest_allocation_bytes"] < nodes * k * 12
            and (run["peak_rss_bytes"] is None or run["peak_rss_bytes"] > 0)
            and run["build_us"] > 0
        ):
            raise ValueError(f"inconsistent measurement {run}")
    for policy, nodes in CASES:
        group = [r for r in rows if r["policy"] == policy and r["nodes"] == nodes]
        print(
            policy,
            nodes,
            "median us",
            statistics.median(r["build_us"] for r in group),
            "max heap bytes",
            max(r["peak_heap_bytes"] for r in group),
            "max RSS bytes",
            max(
                (r["peak_rss_bytes"] for r in group if r["peak_rss_bytes"]),
                default=None,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--run", type=Path, metavar="EXECUTABLE")
    args = parser.parse_args()
    if args.run:
        env = dict(os.environ, RAYON_NUM_THREADS="2")
        samples = []
        for name, size in CASES + CASES[::-1]:
            cmd = [args.run.resolve(strict=True), name, str(size)]
            samples.append(
                json.loads(subprocess.check_output(cmd, env=env, timeout=300))
            )
        verify(samples)
        with args.report.open("x", encoding="utf-8") as output:
            json.dump(samples, output, indent=2)
            output.write("\n")
    else:
        verify(json.loads(args.report.read_text(encoding="utf-8")))
