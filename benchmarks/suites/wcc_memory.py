"""Measure ordered CPU WCC in separate processes, including output consumption."""

import argparse
from array import array
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from import_watermark import load_sdk, peak_rss_bytes

NODES = (1 << 20) + 3
ROWS = 4096
EDGES = len(range(1, NODES, 8))
CHUNKS = (NODES + ROWS - 1) // ROWS
WINDOW = 8 * (ROWS + 1 + ROWS // 8)
# Usable limits at the 80% watermark. The last case must fit exactly one frame.
LIMITS = {
    "wcc_ooc_prefetch": 4 * NODES + 2 * WINDOW,
    "wcc_ooc_stream": 4 * NODES + WINDOW,
    "wcc_ooc_paged": 21_000 + WINDOW,
}


def prepare(tg, prefix):
    src = array("I", range(1, NODES, 8))
    if sys.byteorder != "little":
        src.byteswap()
    graph = tg.import_edges_bytes(src.tobytes(), bytes(EDGES * 4), directed=True, num_nodes=NODES)
    graph.export_ipc(str(prefix))


def one(tg, prefix, kernel):
    graph = tg.import_ipc(str(prefix), mode="lazy", chunk_nodes=ROWS)
    cursor = 0

    def verify_labels(first, labels):
        nonlocal cursor
        if first != cursor:
            raise ValueError("nonconsecutive labels")
        for u, label in enumerate(labels, first):
            # Nodes 1, 9, 17, ... all point into 0. Every other node is isolated.
            if label != (0 if u % 8 == 1 else u - (u + 7) // 8):
                raise ValueError(f"invalid label at {u}: {label}")
        cursor += len(labels)

    with tempfile.TemporaryDirectory(prefix="tg-wcc-state-") as scratch:
        before = peak_rss_bytes()
        start = perf_counter_ns()
        execution = graph.wcc_batches(
            verify_labels,
            engine="cpu",
            host_limit_bytes=(5 * LIMITS[kernel] + 3) // 4,
            scratch_dir=scratch,
        )
        elapsed = perf_counter_ns() - start
        after = peak_rss_bytes()
        if any(Path(scratch).iterdir()):
            raise ValueError("WCC scratch file outlived the cursor")
    return {
        "kernel": kernel, "elapsed_ns": elapsed, "labels_checked": cursor,
        "peak_before_bytes": before, "peak_after_bytes": after,
        "peak_increase_bytes": after - before, "execution": execution,
    }


def verify(report, *, archived=False):
    runs = report["runs"]
    if (report["nodes"], report["edges"], report["chunk_nodes"]) != (NODES, EDGES, ROWS):
        raise ValueError("unexpected WCC graph")
    if [row['kernel'] for row in runs] != [*LIMITS, *reversed(LIMITS)]:
        raise ValueError('expected a forward and reverse pass over the WCC kernels')
    # Older reports predate split rows. Never mix observations with different counters.
    page_counts = not archived or any(
        "pages_read" in r["execution"]["work"] or "edge_page_entries" in r["execution"]["plan"]
        for r in runs
    )
    for row in runs:
        kernel, result = row["kernel"], row["execution"]
        plan, work, io = result["plan"], result["work"], result["io"]
        paged = kernel == "wcc_ooc_paged"
        prefetch = kernel == "wcc_ooc_prefetch"
        if (
            plan["kernel"] != kernel or plan["backend"] != "cpu"
            or plan["engine"] != "cpu"
            or (page_counts and (plan.get("edge_page_entries", 0) is not None or work.get("pages_read") != CHUNKS))
            or plan["batch_nodes"] != 1024 or plan["available_host_bytes"] != LIMITS[kernel]
            or plan["minimum_host_bytes"] != plan["peak_host_bytes"]
            or plan["peak_host_bytes"] < plan["window_bytes"] + (8192 if paged else 4 * NODES)
            or plan["storage"] != ("paged" if paged else "resident")
            or plan["read_ahead"] != prefetch or plan["memory_watermark_pct"] != 80
            or plan["label_bytes"] != 4 * NODES or plan["peak_host_bytes"] > LIMITS[kernel]
            or plan["window_bytes"] != (2 if prefetch else 1) * WINDOW
            or plan["nodes"] != NODES or plan["entries"] != EDGES
            or work["chunks_read"] != CHUNKS or work["entries"] != EDGES
            or work["components"] != NODES - EDGES or row["labels_checked"] != NODES
            or result["output_batches"] != (NODES + 1023) // 1024
            or (io["peak_frames"], plan["max_frames"]) != (int(paged), int(paged))
            or io["writes"] != (2 * result["output_batches"] if paged else 0)
            or (io["reads"] < 2 * result["output_batches"] if paged else io["reads"] != 0)
            or io["written_bytes"] != io["writes"] * 4096
            or io["read_bytes"] != io["reads"] * 4096
            or plan["scratch_bytes"] != ((NODES + 1023) // 1024 * 4096 if paged else 0)
            or row["elapsed_ns"] <= 0 or row["peak_increase_bytes"] < 0
            or row["peak_after_bytes"] - row["peak_before_bytes"] != row["peak_increase_bytes"]
        ):
            raise ValueError(f"invalid WCC measurement: {row}")
    return len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--child", choices=LIMITS, help=argparse.SUPPRESS)
    parser.add_argument("--prefix", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify:
        count = verify(json.loads(args.verify.read_text(encoding="utf-8")), archived=True)
        print(f"verified {count} WCC measurements")
        return
    os.environ["TIDEGRAPH_MAX_MATERIALIZE_BYTES"] = "0"
    tg = load_sdk(args.native)
    if args.child:
        print(json.dumps(one(tg, args.prefix, args.child)))
        return
    runs = []
    with tempfile.TemporaryDirectory(prefix="tg-wcc-") as root:
        prefix = Path(root) / "graph"
        prepare(tg, prefix)
        for kernel in [*LIMITS, *reversed(LIMITS)]:
            cmd = [sys.executable, __file__, "--child", kernel, "--prefix", str(prefix)]
            if args.native:
                cmd.extend(["--native", str(args.native.resolve())])
            runs.append(json.loads(subprocess.check_output(cmd)))
    report = {
        "version": tg.__version__, "system": platform.platform(),
        "python": platform.python_version(), "rayon_threads": os.getenv("RAYON_NUM_THREADS"),
        "nodes": NODES, "edges": EDGES, "chunk_nodes": ROWS, "runs": runs,
    }
    verify(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
