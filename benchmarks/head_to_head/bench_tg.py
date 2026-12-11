"""TideGraph side of the head-to-head benchmark.

Measures cold start (process import -> first algorithm result), load time, per-algorithm median
time over `--runs` warm iterations, and peak resident memory. Writes JSON so `compare.py` can join
it with the GraphScope run.

Usage:
    python bench_tg.py --csv data/1m/edges.csv --runs 5 --out results/tg-1m.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path


def peak_rss_mb() -> float | None:
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    return None


def timed(fn, runs: int) -> dict[str, float]:
    fn()  # warm-up, also uploads the CSR to VRAM when a GPU is present
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "median_ms": round(statistics.median(samples), 2),
        "min_ms": round(min(samples), 2),
        "max_ms": round(max(samples), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=0, help="0 keeps the rayon default")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.threads:
        os.environ["RAYON_NUM_THREADS"] = str(args.threads)

    started = time.perf_counter()
    import tidegraph as tg

    load_start = time.perf_counter()
    graph = tg.import_csv(str(args.csv), has_header=True, directed=False)
    load_ms = (time.perf_counter() - load_start) * 1000.0
    first_ready_ms = (time.perf_counter() - started) * 1000.0

    algorithms = {
        "pagerank": lambda: graph.pagerank(alpha=0.85, max_iters=50, tol_l1=1e-6, engine="cpu"),
        "wcc": lambda: graph.wcc(engine="cpu"),
        "bfs": lambda: graph.bfs(0, engine="cpu"),
        "triangles": lambda: graph.triangles(engine="cpu"),
        "louvain": lambda: graph.louvain(resolution=1.0, engine="cpu"),
    }
    results = {name: timed(run, args.runs) for name, run in algorithms.items()}

    payload = {
        "engine": "tidegraph",
        "version": tg.__version__,
        "dataset": str(args.csv),
        "nodes": graph.num_nodes,
        "edges": graph.num_edges,
        "threads": args.threads or "rayon default",
        "cold_start_ms": round(first_ready_ms, 2),
        "load_ms": round(load_ms, 2),
        "peak_rss_mb": peak_rss_mb(),
        "algorithms": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
