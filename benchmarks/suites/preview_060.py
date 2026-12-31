"""Measure a clean TG checkout. Use a release extension with the gpu feature.
The graph, oracle, and every warmup run outside the timed sections.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import igraph as ig
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

import tidegraph as tg
import tidegraph._native as native

N = 32768
SEED = 60811
REPS = 15
WARMUP = 3


def edges():
    # The cycle spans every vertex. A shared target creates a hot incoming row.
    rng = random.Random(SEED)
    for u in range(N):
        row = {(u + 1) % N}
        if u and u % 4 == 0:
            row.add(0)
        while len(row) < 8:
            v = rng.randrange(N)
            if v != u:
                row.add(v)
        for v in sorted(row):
            yield (u, v)


def reference(pairs):
    src, dst = np.asarray(pairs).T
    a = csr_matrix((np.ones(len(src)), (src, dst)), shape=(N, N))
    dist = shortest_path(a, method="D", unweighted=True, directed=True, indices=0)
    rank = np.full(N, 1 / N)
    for _ in range(200):
        update = 0.85 * (a.T @ (rank / 8)) + 0.15 / N
        if np.abs(update - rank).sum() <= 1e-13:
            return dist, update
        rank = update
    raise ValueError("Reference iteration did not converge")


def measure(calls, check):
    times = {k: [] for k in calls}
    errors = {k: 0.0 for k in calls}
    order = list(calls)
    rng = random.Random(SEED)
    rounds = []
    for i in range(-WARMUP, REPS):
        rng.shuffle(order)
        if i >= 0:
            rounds.append(order.copy())
        for key in order:
            start = perf_counter_ns()
            value = calls[key]()
            elapsed = (perf_counter_ns() - start) / 1e6
            err = check(value)
            del value
            if i >= 0:
                times[key].append(elapsed)
                errors[key] = max(errors[key], err)
    return {
        "rounds": rounds,
        "cases": {
            k: {
                "samples_ms": vs,
                "p50_ms": statistics.median(vs),
                "p95_ms": sorted(vs)[math.ceil(REPS * 0.95) - 1],
                "max_error": errors[k],
            }
            for k, vs in times.items()
        },
    }


def run(tmp):
    pairs = list(edges())
    distances, rank = reference(pairs)
    graph = tg.import_edges([(u, v, 1.0) for u, v in pairs], directed=True)
    other = ig.Graph(n=N, edges=pairs, directed=True)
    prefix = str(tmp / "graph")
    graph.export_ipc(prefix)
    lazy = tg.import_ipc(prefix, mode="lazy", chunk_nodes=4096)
    if not lazy.is_disk_scanned or graph.num_edges != len(pairs):
        raise ValueError("Unexpected storage layout")
    cluster = tg.register_inproc_cluster(2, name="preview_cpu", worker_engine="cpu")
    paths = {
        "cpu": (graph, "cpu"),
        "lazy": (lazy, "cpu"),
        "wgpu": (graph, "wgpu"),
        "inproc": (graph, cluster.name),
    }
    bfs = {k: lambda g=g, e=e: g.bfs(0, engine=e) for k, (g, e) in paths.items()}
    pagerank = {
        k: lambda g=g, e=e: g.pagerank(0.85, 100, 1e-7, engine=e)
        for k, (g, e) in paths.items()
    }
    bfs["igraph"] = lambda: other.distances(source=[0], mode="out", weights=None)[0]
    pagerank["igraph"] = lambda: other.pagerank(
        damping=0.85, directed=True, implementation="prpack"
    )

    def check_distance(values):
        if not np.array_equal(values, distances):
            raise ValueError("Distance mismatch")
        return 0

    def check_rank(values):
        actual = np.asarray(values)
        if actual.shape != rank.shape or np.any(actual < 0):
            raise ValueError("Invalid score column")
        err = float(np.abs(actual - rank).sum())
        if not err <= 1e-5:
            raise ValueError(f"PageRank L1 error {err}")
        return err

    def check_import(value):
        if (
            value.num_nodes != N
            or value.num_edges != len(pairs)
            or not value.is_directed
        ):
            raise ValueError("IPC metadata changed")
        return check_distance(value.bfs(0, engine="cpu"))

    print("Timing IPC imports", flush=True)
    load = measure(
        {
            k: lambda mode=k: tg.import_ipc(prefix, mode=mode, chunk_nodes=4096)
            for k in ["full", "lazy"]
        },
        check_import,
    )
    print("Timing BFS", flush=True)
    hops = measure(bfs, check_distance)
    print("Timing PageRank", flush=True)
    pr = measure(pagerank, check_rank)
    return {
        "nodes": N,
        "edges": len(pairs),
        "seed": SEED,
        "warmups": WARMUP,
        "samples_per_case": REPS,
        "input_sha256": hashlib.sha256(
            np.array(pairs, dtype="<u4").tobytes()
        ).hexdigest(),
        "ipc": load,
        "bfs": hops,
        "pagerank": pr,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    if out.exists():
        raise FileExistsError(out)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("Use a clean source checkout for measurement")
    with tempfile.TemporaryDirectory(prefix="tg-preview-") as folder:
        data = run(Path(folder))
    data.update(
        revision=git("rev-parse", "HEAD"),
        python=sys.version.split()[0],
        native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        package_version=tg.__version__,
        igraph=ig.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        rayon_num_threads=os.environ["RAYON_NUM_THREADS"],
        date_utc=datetime.now(timezone.utc).isoformat(),
    )
    with out.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
