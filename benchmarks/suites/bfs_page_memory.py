"""Measure a split CSR row in a fresh process. No profiling in the traversal."""
import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from import_watermark import load_sdk, peak_rss_bytes

NODES = 262_147
EDGES = NODES - 1
LIMITS = {"chunk": None, "split": 4 * NODES + 65_536, "spill": 56_000}
CASES = [(fmt, strategy) for fmt in ("ipc", "graphar") for strategy in LIMITS]


def prepare(tg, root):
    dst = array("I", range(1, NODES))
    if sys.byteorder != "little":
        dst.byteswap()
    graph = tg.import_edges_bytes(bytes(4 * EDGES), dst.tobytes(), directed=True, num_nodes=NODES)
    graph.export_ipc(str(root / "ipc"))
    graph.export_graphar(str(root / "graphar"), chunk_nodes=NODES)


def measure(tg, root, fmt, strategy):
    path = str(root / fmt)
    graph = (tg.import_ipc(path, mode="lazy", chunk_nodes=NODES) if fmt == "ipc"
             else tg.import_graphar(path, mode="lazy"))
    cursor = 0

    def check(first, values):
        nonlocal cursor
        if first != cursor or not values or any(v != int(i != 0) for i, v in enumerate(values, first)):
            raise ValueError(f"wrong BFS distance or order at {first}")
        cursor += len(values)

    usable = LIMITS[strategy]
    cap = None if usable is None else (5 * usable + 3) // 4
    with tempfile.TemporaryDirectory(prefix="tg-bfs-state-") as scratch:
        before = peak_rss_bytes()
        start = perf_counter_ns()
        execution = graph.bfs_batches(
            0, check, engine="cpu", host_limit_bytes=cap, scratch_dir=scratch,
        )
        elapsed = perf_counter_ns() - start
        after = peak_rss_bytes()
        if any(Path(scratch).iterdir()):
            raise ValueError("scratch outlived BFS")
    return dict(format=fmt, strategy=strategy, checked=cursor, elapsed_ns=elapsed,
                peak_before_bytes=before, peak_after_bytes=after, peak_increase_bytes=after - before,
                execution=execution)


def verify(report):
    runs = report["runs"]
    if (report["nodes"], report["edges"]) != (NODES, EDGES) or [
        (r["format"], r["strategy"]) for r in runs
    ] != CASES + CASES[::-1]:
        raise ValueError("missing BFS measurements")
    contracts = {row["execution"]["plan"].get("contract_version") for row in runs}
    if contracts not in ({3}, {4}):
        raise ValueError("unknown or mixed BFS execution contracts")
    for row in runs:
        strategy = row["strategy"]
        result = row["execution"]
        plan, work, io = result["plan"], result["work"], result["io"]
        limit = LIMITS[strategy]
        size = plan["edge_page_entries"]
        if size is not None and (type(size) is not int or not 1 <= size <= 32768):
            raise ValueError("invalid BFS page size")
        pages = 1 if size is None else (EDGES + size - 1) // size
        spill = strategy == "spill"
        if (row["checked"] != NODES or row["elapsed_ns"] <= 0
                or row["peak_increase_bytes"] < 0
                or row["peak_increase_bytes"] != row["peak_after_bytes"] - row["peak_before_bytes"]
                or plan["backend"] != "cpu"
                or plan["kernel"] != "bfs_ordered_ooc_on_demand"
                or plan["source"] != 0 or plan["nodes"] != NODES or plan["distance_bytes"] != 4 * NODES
                or plan["memory_watermark_pct"] != 80 or plan["chunk_cache_limit_bytes"] != 0
                or (size is None) != (strategy == "chunk")
                or not 0 < plan["window_bytes"] < plan["minimum_host_bytes"] <= plan["peak_host_bytes"]
                or (limit is not None and (pages < 2 or plan["peak_host_bytes"] > limit))
                or plan["storage"] != ("paged" if spill else "resident")
                or (plan["scratch_bytes"] > 0) != spill or (plan["max_frames"] > 0) != spill
                or (io["writes"] > 0) != spill or (io["reads"] > 0) != spill
                or work["chunk_cache_hits"] != 0 or work["chunk_cache_peak_bytes"] != 0
                or work["levels"] != 2 or work["visited_nodes"] != NODES
                or work["chunks_read"] != 1 or work["pages_read"] != pages
                or work["edges_scanned"] != EDGES or result["output_batches"] != (NODES + 1023) // 1024):
            raise ValueError(f"inconsistent BFS measurement for {row['format']} {strategy}")
    return len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify:
        print("verified", verify(json.loads(args.verify.read_text(encoding="utf-8"))), "BFS measurements")
        return
    if not args.native:
        parser.error("--native must point to a locally built extension")
    os.environ["TIDEGRAPH_MAX_MATERIALIZE_BYTES"] = "0"
    tg = load_sdk(args.native)
    if args.child:
        folder, fmt, strategy = args.child
        print(json.dumps(measure(tg, Path(folder), fmt, strategy)))
        return
    with tempfile.TemporaryDirectory(prefix="tg-bfs-hub-") as folder:
        prepare(tg, Path(folder))
        runs = []
        for fmt, strategy in CASES + CASES[::-1]:
            cmd = [sys.executable, __file__, "--native", str(args.native.resolve()),
                   "--child", folder, fmt, strategy]
            runs.append(json.loads(subprocess.check_output(cmd)))
    report = dict(version=tg.__version__, system=platform.platform(), python=platform.python_version(),
                  rayon_threads=os.getenv("RAYON_NUM_THREADS"), nodes=NODES, edges=EDGES, runs=runs,
                  native_sha256=hashlib.sha256(args.native.read_bytes()).hexdigest())
    verify(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
