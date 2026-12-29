"""Measure GraphAr publication under degree skew and check every Parquet row."""

import hashlib
import os
import statistics
import struct
import tempfile
import time
from pathlib import Path

from arrow_import_memory import run_suite
from import_watermark import load_sdk, peak_rss_bytes

CASES = ("directed", "union", "mutual")
NODES, K, TILE = 1025, 4, 128


def reference(policy, u):
    # All vectors tie. A row takes the K smallest IDs other than itself.
    if policy == "directed":
        stop = K + (u < K)
    elif policy == "union":
        stop = NODES if u < K else K
    else:
        stop = K + 1 if u <= K else 0
    return [v for v in range(stop) if v != u]


def record(h, u, ids, weights):
    h.update(struct.pack("<II", u, len(ids)))
    for v, w in zip(ids, weights, strict=True):
        h.update(struct.pack("<If", v, w))


def check_files(root, policy):
    import pyarrow.parquet as pq

    if (root / "pairs").exists():
        raise ValueError("published private pair buckets")
    path = root / "edge" / "node_sim_node" / "ordered_by_source"
    digest = hashlib.sha256()
    for i, start in enumerate(range(0, NODES, TILE)):
        name = f"chunk{i}.parquet"
        ptr = pq.read_table(path / "offset" / name)["offset"].to_pylist()
        edges = pq.read_table(path / "adj_list" / name).to_pydict()
        ids, weights = edges["destination"], edges["weight"]
        if len(ptr) != min(TILE, NODES - start) + 1 or ptr[0] or ptr[-1] != len(ids):
            raise ValueError(f"invalid chunk {i}")
        for j, (a, b) in enumerate(zip(ptr, ptr[1:])):
            u = start + j
            if a > b or ids[a:b] != reference(policy, u) or weights[a:b] != [1.0] * (b - a):
                raise ValueError(f"unexpected row {u}")
            record(digest, u, ids[a:b], weights[a:b])
    return digest.hexdigest()


def run(case, native):
    os.environ["RAYON_NUM_THREADS"] = "2"
    tg = load_sdk(native)
    policy = CASES[case]
    vectors = tg.load_vectors([1.0] * NODES, dim=1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "graph"
        before = peak_rss_bytes()
        start = time.perf_counter_ns()
        graph = vectors.build_cosine_knn(
            top_k=K, threshold_tau=0.5, tile_nodes=TILE, out_dir=str(root),
            engine="cpu", return_disk_scanned=True, neighbors=policy,
        )
        elapsed = (time.perf_counter_ns() - start) // 1000
        after = peak_rss_bytes()
        return dict(
            policy=policy, nodes=graph.num_nodes, entries=graph.num_edges,
            logical=graph.logical_num_edges, loops=graph.num_self_loops,
            disk=graph.is_disk_scanned, directed=graph.is_directed,
            peak_before_bytes=before, peak_after_bytes=after, peak_increase_bytes=after-before,
            build_us=elapsed, rows_sha256=check_files(root, policy),
            output_bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        )


def verify(report):
    runs = report["runs"]
    if len(runs) != 3 * len(CASES) or (
        report["nodes"], report["top_k"], report["tile_nodes"], report["threads"]
    ) != (NODES, K, TILE, 2):
        raise ValueError("unexpected workload")
    summary = {}
    for i, policy in enumerate(CASES):
        h = hashlib.sha256()
        count = 0
        for u in range(NODES):
            ids = reference(policy, u)
            count += len(ids)
            record(h, u, ids, [1.0] * len(ids))
        group = runs[i::len(CASES)]
        directed = policy == "directed"
        for row in group:
            if not (
                row["policy"] == policy and row["directed"] is directed and row["disk"] is True
                and row["nodes"] == NODES and row["loops"] == 0 and row["entries"] == count
                and row["logical"] == (count if directed else count // 2)
                and row["rows_sha256"] == h.hexdigest() and row["build_us"] > 0
                and row["output_bytes"] > 0 and row["peak_before_bytes"] > 0
                and row["peak_increase_bytes"] == row["peak_after_bytes"] - row["peak_before_bytes"]
                and row["peak_increase_bytes"] >= 0
            ):
                raise ValueError(f"inconsistent paired build {row}")
        summary[policy] = {
            key: statistics.median(r[key] for r in group)
            for key in ("build_us", "peak_increase_bytes", "output_bytes", "logical")
        }
    return summary


if __name__ == "__main__":
    run_suite(
        __file__, __doc__, CASES, run, verify,
        nodes=NODES, top_k=K, tile_nodes=TILE, threads=2,
    )
