"""Compare two input placements without changing Flight's range protocol.

The permutation is part of the synthetic fixture. Restore original IDs before
comparing PageRank. The harness never probes or launches an external cluster.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import platform
import time

NODES = 257
WORKERS = 4
WIDTH = math.ceil(NODES / WORKERS)


def placement(striped):
    if not striped:
        return list(range(NODES))
    return [
        rank * WIDTH + i
        for i in range(WIDTH)
        for rank in range(WORKERS)
        if rank * WIDTH + i < NODES
    ]


def run(tg, edges, reference, striped, devices):
    mapping = placement(striped)
    if sorted(mapping) != list(range(NODES)):
        raise ValueError("not a complete permutation")
    loads = [0] * WORKERS
    data = [(mapping[u], mapping[v], w) for u, v, w in edges]
    for _, dst, _ in data:
        loads[dst // WIDTH] += 1
    graph = tg.import_edges(data, directed=True, num_nodes=NODES)
    with ExitStack() as stack:
        workers = [stack.enter_context(tg.start_worker(engine=d)) for d in devices]
        cluster = tg.connect_cluster([w.addr for w in workers], name="skew_fixture")
        stack.callback(tg.unregister_backend, cluster.registration)
        cluster.ping_all()
        start = [worker.stats() for worker in workers]
        ticks = time.perf_counter_ns()
        actual = graph.pagerank(
            alpha=0.85, max_iters=7, tol_l1=0.0, engine=cluster.name
        )
        elapsed = time.perf_counter_ns() - ticks
        if len(actual) != NODES:
            raise ValueError("partial PageRank output")
        errors = [
            abs(actual[mapping[u]] - expected) for u, expected in enumerate(reference)
        ]
        if not all(error <= 1e-5 for error in errors):
            raise ValueError(f"non-equivalent placement {max(errors)}")
        observations = []
        for i, worker in enumerate(workers):
            end = worker.stats()
            if end["installed_partitions"]:
                raise ValueError("leaked job")
            observations.append(
                {
                    "requested": devices[i],
                    "input_in_edges": loads[i],
                    **{
                        key: end[key] - start[i][key]
                        for key in ("tx_bytes", "rx_bytes", "messages_handled")
                    },
                }
            )
        return {
            "placement": "striped" if striped else "original",
            "workers": observations,
            "elapsed_ns": elapsed,
            "max_abs_error": max(errors),
        }


def verify(report):
    seen = set()
    for item in report["runs"]:
        workers = item["workers"]
        devices = tuple(w["requested"] for w in workers)
        if devices not in {("cpu",) * WORKERS, ("gpu", "cpu", "gpu", "cpu")}:
            raise ValueError("invalid worker requests")
        key = (devices, item["placement"])
        if key in seen:
            raise ValueError("duplicate experiment")
        seen.add(key)
        expected = {"original": [8192, 0, 0, 0], "striped": [2048] * WORKERS}
        if [w["input_in_edges"] for w in workers] != expected[item["placement"]]:
            raise ValueError("unexpected partition load")
        if not 0 <= item["max_abs_error"] <= 1e-5 or item["elapsed_ns"] <= 0:
            raise ValueError("incorrect output or timing")
        if any(
            w[k] <= 0
            for w in workers
            for k in ("rx_bytes", "tx_bytes", "messages_handled")
        ):
            raise ValueError("missing worker measurements")
    if not seen or not any(d == ("cpu",) * WORKERS for d, _ in seen):
        raise ValueError("missing CPU reference")
    if any(
        (d, label) not in seen for d, _ in seen for label in ("original", "striped")
    ):
        raise ValueError("missing placement control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--mixed", action="store_true", help="require two explicit GPU workers"
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.report.read_text(encoding="utf8")))
        return
    import tidegraph as tg

    edges = [(u, v, float(1 + u % 3)) for u in range(256) for v in range(32)]
    graph = tg.import_edges(edges, directed=True, num_nodes=NODES)
    reference = graph.pagerank(alpha=0.85, max_iters=7, tol_l1=0.0, engine="cpu")
    groups = [["cpu"] * WORKERS]
    if args.mixed:
        groups.append(["gpu", "cpu", "gpu", "cpu"])
    report = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "input_sha256": hashlib.sha256(json.dumps(edges).encode()).hexdigest(),
        "runs": [
            run(tg, edges, reference, striped, devices)
            for devices in groups
            for striped in (False, True)
        ],
    }
    verify(report)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
