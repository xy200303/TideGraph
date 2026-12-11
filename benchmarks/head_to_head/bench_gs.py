"""GraphScope side of the head-to-head benchmark.

GraphScope needs Linux or macOS plus Docker: the standalone client still starts every engine in a
container on localhost (`cluster_type="hosts"`). On Windows run this inside WSL2. Minimum for the
standalone deployment is 4 cores and 8 GB of RAM.

Usage (inside WSL2 with Docker running):
    pip install graphscope
    python bench_gs.py --data data/1m --workers 1 --runs 5 --out results/gs-1m.json

The data directory must be readable by the containers; GraphScope mounts the client's working
directory, so run this from the repository checkout or copy `--data` under your home directory.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def timed(fn, runs: int) -> dict[str, float]:
    fn()  # warm-up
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
    parser.add_argument("--data", type=Path, required=True, help="directory with edges.csv/nodes.csv")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import graphscope

    started = time.perf_counter()
    session = graphscope.session(cluster_type="hosts", num_workers=args.workers)
    session_start_ms = (time.perf_counter() - started) * 1000.0

    graph = session.g(directed=False)
    graph = graph.add_vertices(str(args.data / "nodes.csv"), label="node", vid_field="id")
    graph = graph.add_edges(
        str(args.data / "edges.csv"),
        label="edge",
        src_label="node",
        dst_label="node",
        src_field="src",
        dst_field="dst",
    )

    # The analytical engine works on a projected simple graph; measure that step on its own.
    project_start = time.perf_counter()
    projected = graph.project(vertices={"node": []}, edges={"edge": []})
    project_ms = (time.perf_counter() - project_start) * 1000.0

    algorithms: dict[str, dict[str, float] | dict[str, str]] = {}
    candidates = {
        "pagerank": lambda: graphscope.pagerank(projected),
        "wcc": lambda: graphscope.wcc(projected),
        "bfs": lambda: graphscope.bfs(projected, 0),
        "louvain": lambda: graphscope.louvain(projected),
        # Triangle counting exists in recent releases only; record what the installed version offers.
        "triangles": lambda: graphscope.triangles(projected),
    }
    for name, run in candidates.items():
        try:
            algorithms[name] = timed(run, args.runs)
        except Exception as error:  # noqa: BLE001 - version differences are expected here
            algorithms[name] = {"unsupported": f"{type(error).__name__}: {error}"}

    payload = {
        "engine": "graphscope",
        "version": getattr(graphscope, "__version__", "unknown"),
        "dataset": str(args.data),
        "workers": args.workers,
        "session_start_ms": round(session_start_ms, 2),
        "project_ms": round(project_ms, 2),
        "cold_start_ms": round(session_start_ms + project_ms, 2),
        "algorithms": algorithms,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))

    session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
