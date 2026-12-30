"""Measure first and repeated CPU BFS calls on one immutable IPC snapshot.

Run with the wheel under test on PYTHONPATH. Cold means a new TG process,
not a flushed OS page cache. Each process has an independent TG budget.
"""

import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from statistics import median


def _peak_rss_bytes():
    if os.name == "nt":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def _digest(distances):
    return hashlib.sha256(
        json.dumps(distances, separators=(",", ":")).encode()
    ).hexdigest()


def _run(prefix, mode, barrier, sender, repeats):
    try:
        import tidegraph as tg

        barrier.wait(timeout=120)
        start = time.perf_counter_ns()
        graph = tg.import_ipc(prefix, chunk_nodes=1024, mode=mode)
        opened = time.perf_counter_ns() - start
        if graph.is_disk_scanned != (mode == "lazy"):
            raise ValueError("requested layout was not honored")
        samples = []
        identity = None
        for _ in range(repeats + 1):
            barrier.wait(timeout=120)
            start = time.perf_counter_ns()
            result = graph.bfs(0, engine="cpu")
            samples.append(time.perf_counter_ns() - start)
            current = _digest(result)
            if identity is not None and current != identity:
                raise ValueError("BFS result changed across calls")
            identity = current
            del result
        sender.send(
            {
                "load_ns": opened,
                "first_ns": samples[0],
                "warm_ns": samples[1:],
                "tg_bytes": graph.host_memory_usage(),
                "process_peak_rss_bytes": _peak_rss_bytes(),
                "distances": identity,
            }
        )
    except BaseException:
        barrier.abort()
        raise
    finally:
        sender.close()


def _group(prefix, mode, workers, repeats):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(workers)
    jobs = []
    try:
        for _ in range(workers):
            receiver, sender = ctx.Pipe(duplex=False)
            process = ctx.Process(
                target=_run, args=(prefix, mode, barrier, sender, repeats)
            )
            process.start()
            sender.close()
            jobs.append((process, receiver))
        results = []
        for process, receiver in jobs:
            if not receiver.poll(180):
                raise TimeoutError("BFS worker exceeded time limit")
            results.append(receiver.recv())
            process.join(timeout=30)
            if process.exitcode != 0:
                raise RuntimeError("BFS worker failed")
        return results
    finally:
        for process, receiver in jobs:
            receiver.close()
            if process.is_alive():
                process.terminate()
                process.join()


def verify(report):
    if report.get("repeats") != 31 or report.get("rayon_threads") != 2:
        raise ValueError("unexpected measurement settings")
    for field in ("input_sha256", "reference"):
        if len(report[field]) != 64 or len(bytes.fromhex(report[field])) != 32:
            raise ValueError("invalid digest")
    expected = {(mode, count) for mode in ("full", "lazy") for count in (1, 2)}
    for group in report["groups"]:
        key = group["mode"], len(group["workers"])
        if key not in expected:
            raise ValueError("unexpected or repeated concurrency group")
        expected.remove(key)
        for worker in group["workers"]:
            tg = worker["tg_bytes"]
            if (
                not 0
                <= tg["resident_bytes"]
                <= tg["reserved_bytes"]
                <= tg["peak_bytes"]
            ):
                raise ValueError("inconsistent TG budget")
            if worker["distances"] != report["reference"]:
                raise ValueError("layout or concurrency changed BFS")
            readings = [
                worker["load_ns"],
                worker["first_ns"],
                worker["process_peak_rss_bytes"],
                *worker["warm_ns"],
            ]
            if len(worker["warm_ns"]) != report["repeats"] or not all(
                type(x) is int and x > 0 for x in readings
            ):
                raise ValueError("missing samples")
    if expected:
        raise ValueError("missing concurrency groups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.report.read_text(encoding="utf8")))
        return
    os.environ["RAYON_NUM_THREADS"] = "2"
    import tidegraph as tg

    n = 8192
    edges = [(u, (u + jump) % n, 1.0) for u in range(n) for jump in (1, 7, 31, 253)]
    graph = tg.import_edges(edges, directed=True, num_nodes=n)
    report = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "wheel": importlib.metadata.version("tidegraph"),
        "rayon_threads": 2,
        "nodes": n,
        "edges": len(edges),
        "repeats": 31,
        "input_sha256": _digest(edges),
        "reference": _digest(graph.bfs(0, engine="cpu")),
        "groups": [],
    }
    with tempfile.TemporaryDirectory(prefix="tg-bfs-") as tmp:
        prefix = str(Path(tmp) / "graph")
        graph.export_ipc(prefix)
        for mode in ("full", "lazy"):
            for count in (1, 2):
                workers = _group(prefix, mode, count, report["repeats"])
                report["groups"].append({"mode": mode, "workers": workers})
                samples = sorted(x for w in workers for x in w["warm_ns"])
                print(
                    mode,
                    count,
                    "warm p50/p95 ns",
                    median(samples),
                    samples[(95 * len(samples) - 1) // 100],
                    flush=True,
                )
    verify(report)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
