"""Measure optional per-batch reporting with one fresh process per arm.

Both arms retain TG's correctness and resource checks. The measured difference
is the call-site timer, extraction and JSON serialization of one event per
batch, excluding sink I/O. This is not the cost of all internal counters.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from import_watermark import load_sdk, peak_rss_bytes


def render_event(batch, i, phase):
    return json.dumps(
        {
            "batch": i,
            "elapsed_ns": time.perf_counter_ns() - phase,
            "payload_bytes": batch.payload_bytes,
            "peak_bytes": batch.peak_bytes,
            "chunk_reads": batch.chunk_reads,
        },
        separators=(",", ":"),
    )


def event_cost(args):
    """Isolate the report path on a precomputed batch, without another traversal."""
    tg = load_sdk(args.native)
    graph = tg.import_edges(
        [(u, 0, 1.0) for u in range(1, args.nodes)], num_nodes=args.nodes, directed=True
    )
    batch = graph.neighbor_sampler([None], random_seed=31).sample([0])
    values = []
    for i in range(1001):
        # Model a 3 ms sampling interval to keep the timer field representative.
        start = time.perf_counter_ns()
        phase = time.perf_counter_ns() - 3_000_000
        event = render_event(batch, i, phase)
        elapsed = time.perf_counter_ns() - start
        if (
            json.loads(event)["payload_bytes"]
            != args.nodes * 8 + 3 * 8 + (args.nodes - 1) * 20
        ):
            raise ValueError("unexpected payload size")
        if i:
            values.append(elapsed)
    return dict(
        samples=len(values),
        p50_ns=statistics.median(values),
        p95_ns=sorted(values)[949],
        first_excluded=True,
        elapsed_ns=values,
    )


def sample_run(args):
    import numpy as np

    tg = load_sdk(args.native)
    n = args.nodes
    graph = tg.import_edges(
        [(u, 0, 1.0) for u in range(1, n)], num_nodes=n, directed=True
    )
    ids = np.arange(n, dtype=np.int64)
    sources = ids[1:]
    edges = np.stack([sources, np.zeros_like(sources)])
    weights = np.ones(n - 1, dtype=np.float32)
    expected_bytes = ids.nbytes + edges.nbytes + weights.nbytes + 3 * 8
    observed = args.arm == "report"
    samples_ns = []
    reported = 0
    for i in range(args.warm + 1):
        started = time.perf_counter_ns()
        if observed:
            phase = time.perf_counter_ns()
        # Binding reuses the graph. Incoming visits scan CSR without a warm CSC.
        # Later requests use the same sampler and immutable graph.
        if i == 0:
            sampler = graph.neighbor_sampler([None], random_seed=31)
        batch = sampler.sample([0])
        if observed:
            event = render_event(batch, i, phase)
        samples_ns.append(time.perf_counter_ns() - started)
        if observed:
            metrics = json.loads(event)
            if metrics["payload_bytes"] != expected_bytes or metrics["batch"] != i:
                raise ValueError("invalid observation")
            reported += 1
        if not (
            np.array_equal(batch.node_ids, ids)
            and np.array_equal(batch.edge_index, edges)
            and np.array_equal(batch.weights, weights)
            and np.array_equal(batch.seed_positions, [0])
            and np.array_equal(batch.hop_indptr, [0, n - 1])
            and batch.payload_bytes == expected_bytes
        ):
            raise ValueError("sample differs from the independent star reference")
        del batch
    return dict(
        arm=args.arm,
        cold_ns=samples_ns[0],
        warm_ns=samples_ns[1:],
        peak_rss_bytes=peak_rss_bytes(),
        payload_bytes=expected_bytes,
        events=reported,
    )


def summarize(runs, edges):
    def latency(times):
        ordered = sorted(times)
        return {
            "samples": len(times),
            "p50_ns": statistics.median(ordered),
            "p95_ns": ordered[math.ceil(len(times) * 0.95) - 1],
            "edges_per_sec": round(len(times) * edges * 1e9 / sum(times)),
        }

    return dict(
        cold=latency([r["cold_ns"] for r in runs]),
        warm=latency([t for r in runs for t in r["warm_ns"]]),
        peak_rss_bytes=max(r["peak_rss_bytes"] for r in runs),
    )


def compare(args):
    env = dict(
        os.environ, RAYON_NUM_THREADS="2", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    runs = []
    for i in range(args.pairs):
        order = ("off", "report") if i % 2 == 0 else ("report", "off")
        for arm in order:
            cmd = [
                sys.executable,
                __file__,
                "--arm",
                arm,
                "--nodes",
                str(args.nodes),
                "--warm",
                str(args.warm),
                "--native",
                str(args.native),
            ]
            raw = subprocess.check_output(cmd, env=env, timeout=180)
            run = json.loads(raw)
            expected = args.warm + 1 if arm == "report" else 0
            if (
                run["arm"] != arm
                or run["events"] != expected
                or len(run["warm_ns"]) != args.warm
            ):
                raise ValueError("incomplete observation arm")
            runs.append(run)
    summary = {
        arm: summarize([r for r in runs if r["arm"] == arm], args.nodes - 1)
        for arm in ("off", "report")
    }
    delta = {
        phase: round(
            100
            * (
                summary["report"][phase]["p50_ns"] / summary["off"][phase]["p50_ns"] - 1
            ),
            2,
        )
        for phase in ("cold", "warm")
    }
    with args.native.open("rb") as native:
        digest = hashlib.file_digest(native, "sha256").hexdigest()
    return {
        "scope": "Python sample call and optional one JSON event, no sink I/O",
        "cpu": args.cpu or platform.processor() or platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "rayon_threads": 2,
        "native_sha256": digest,
        "profile": args.profile,
        "nodes": args.nodes,
        "edges": args.nodes - 1,
        "pairs": args.pairs,
        "warm_per_process": args.warm,
        "summary": summary,
        "p50_delta_pct": delta,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu", help="hardware model for systems without a processor string"
    )
    parser.add_argument(
        "--events-only", action="store_true", help="time reporting on a fixed sample"
    )
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument(
        "--profile", choices=("debug", "release", "unknown"), default="unknown"
    )
    parser.add_argument("--nodes", type=int, default=4096)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--warm", type=int, default=50)
    parser.add_argument("--arm", choices=("off", "report"), help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.nodes < 2 or args.pairs < 1 or args.warm < 1:
        parser.error("need two nodes and at least one pair and warm sample")
    if args.arm:
        print(json.dumps(sample_run(args)))
        return
    if args.events_only:
        with args.native.open("rb") as native:
            digest = hashlib.file_digest(native, "sha256").hexdigest()
        report = dict(
            cpu=args.cpu or platform.processor() or platform.machine(),
            nodes=args.nodes,
            profile=args.profile,
            native_sha256=digest,
            python=platform.python_version(),
            timer="perf_counter_ns",
            events=event_cost(args),
        )
    else:
        report = compare(args)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    if args.events_only:
        print({k: v for k, v in report["events"].items() if k != "elapsed_ns"})
        return
    print(
        json.dumps(
            {"summary": report["summary"], "p50_delta_pct": report["p50_delta_pct"]}
        )
    )


if __name__ == "__main__":
    main()
