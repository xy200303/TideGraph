"""Offline CPU/WGPU crossover experiment for one resident PageRank call.

Use a fresh graph for every recorded call so no candidate has a cached device
copy. Construction and correctness checks are outside the timer. This tool
never installs a threshold or changes the runtime's Auto policy.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import struct
import time

from import_watermark import peak_rss_bytes

VERSION = 1
SAMPLES = 31
WARMUPS = 3
TRAIN = (2, 5, 7, 12)
HOLDOUT = (3, 6, 8, 11)


def edges_for(nodes, degree, seed):
    generator = random.Random(seed)
    # Each source has distinct destinations. Independent seeds and degrees
    # keep the validation graphs disjoint from the calibration examples.
    edges = []
    digest = hashlib.sha256()
    for src in range(nodes):
        for step in generator.sample(range(1, nodes), degree):
            dst = (src + step) % nodes
            weight = float(1 + generator.randrange(4))
            edges.append((src, dst, weight))
            digest.update(struct.pack("<IIf", src, dst, weight))
    return edges, digest.hexdigest()


def measure(tg, nodes, degree, seed):
    edges, fingerprint = edges_for(nodes, degree, seed)
    samples = {"cpu": [], "wgpu": []}
    max_error = 0.0
    for repeat in range(WARMUPS + SAMPLES):
        result = {}
        # Alternate candidate order to avoid attributing warmup to one engine.
        for engine in ("cpu", "wgpu") if repeat % 2 == 0 else ("wgpu", "cpu"):
            graph = tg.import_edges(edges, directed=True, num_nodes=nodes)
            start = time.perf_counter_ns()
            values = graph.pagerank(alpha=0.85, max_iters=8, tol_l1=0.0, engine=engine)
            elapsed = time.perf_counter_ns() - start
            if len(values) != nodes or not all(map(math.isfinite, values)):
                raise ValueError("invalid scores")
            result[engine] = values
            if repeat >= WARMUPS:
                samples[engine].append(elapsed)
            del graph
        error = math.fsum(
            abs(a - b) for a, b in zip(result["cpu"], result["wgpu"], strict=True)
        )
        max_error = max(error, max_error)
        if error > 1e-5:
            raise ValueError(f"CPU/WGPU L1 error {error}")
    row = {
        "edges": len(edges),
        "input_sha256": fingerprint,
        "seed": seed,
        "max_l1_error": max_error,
        "samples_ns": samples,
    }
    for rank in (50, 95):
        row[f"p{rank}_ns"] = {
            engine: sorted(times)[math.ceil(len(times) * rank / 100) - 1]
            for engine, times in samples.items()
        }
    return row


def cost(rows, threshold, metric):
    return sum(
        row[metric]["wgpu" if row["edges"] >= threshold else "cpu"] for row in rows
    )


def evaluate(train, holdout, baseline):
    if {r["input_sha256"] for r in train} & {r["input_sha256"] for r in holdout}:
        raise ValueError("calibration and validation overlap")
    # Prefer the existing threshold in a tie. A one-sided result gives no
    # evidence for extrapolating outside the observed domain.
    cuts = [baseline, *(r["edges"] for r in train), max(r["edges"] for r in train) + 1]
    candidate = min(cuts, key=lambda cut: cost(train, cut, "p50_ns"))
    result = {"baseline": baseline, "candidate": candidate}
    for metric in ("p50_ns", "p95_ns"):
        result[metric] = {
            "baseline": cost(holdout, baseline, metric),
            "candidate": cost(holdout, candidate, metric),
        }
    crosses = (
        min(r["edges"] for r in train) < candidate <= max(r["edges"] for r in train)
    )
    improved = all(
        result[k]["candidate"] < result[k]["baseline"] for k in ("p50_ns", "p95_ns")
    )
    result["review_candidate"] = crosses and improved
    return result


def main():
    import tidegraph as tg
    from tidegraph import _native

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=int)
    parser.add_argument("--device", required=True)
    parser.add_argument("--build", required=True, choices=("dev", "release"))
    args = parser.parse_args()
    if args.out.exists() or args.baseline < 1:
        parser.error("choose a new output path and positive baseline")
    if not any(b.name == "wgpu" and b.available for b in tg.list_backends()):
        parser.error("physical WGPU device required")
    with Path(_native.__file__).open("rb") as dll:
        binary = hashlib.file_digest(dll, "sha256").hexdigest()
    nodes = 8192
    train = [measure(tg, nodes, degree, 179) for degree in TRAIN]
    holdout = [measure(tg, nodes, degree, 983) for degree in HOLDOUT]
    evaluation = evaluate(train, holdout, args.baseline)
    report = {
        "version": VERSION,
        "operator": "pagerank",
        "build": args.build,
        "device": args.device,
        "os": platform.system(),
        "machine": platform.machine(),
        "nodes": nodes,
        "directed": True,
        "iters": 8,
        "alpha": 0.85,
        "tol_l1": 0.0,
        "rayon_num_threads": os.getenv("RAYON_NUM_THREADS"),
        "logical_cpus": os.cpu_count(),
        "samples": SAMPLES,
        "warmups": WARMUPS,
        "native_sha256": binary,
        "fresh_graph_per_call": True,
        "peak_rss_bytes": peak_rss_bytes(),
        "train": train,
        "holdout": holdout,
        "validation_sum": evaluation,
        "applied": False,
    }
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(evaluation))


if __name__ == "__main__":
    main()
