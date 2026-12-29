"""Compare the same immutable IPC changes submitted in two or 64 batches."""

import hashlib
import os
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

from arrow_import_memory import run_suite
from export_stream import CHUNK, DEGREE, ENTRIES, NODES, check, prepare
from import_watermark import load_sdk, peak_rss_bytes

ROWS = range(0, CHUNK * 32, CHUNK)
CASES = (2, 2 * len(ROWS))
LAYOUT = dict(nodes=NODES, degree=DEGREE, chunk_nodes=CHUNK, threads=2,
              materialize_bytes=0, changed_rows=len(ROWS), host_limit_bytes=8 << 20)


def expected():
    # Reconstruct the visible rows without sharing the NumPy producer or
    # reading the original IPC. Verification needs only the standard library.
    h = hashlib.sha256()
    for node in range(NODES + 1):
        h.update(struct.pack("<q", node * DEGREE))
    for node in range(NODES):
        ids = [(node + step) % NODES for step in range(1, DEGREE + 1)]
        if node in ROWS:
            ids[-1] = node + DEGREE + 1
        h.update(struct.pack(f"<{DEGREE}I", *ids))
    weights = struct.pack(f"<{DEGREE}f", *range(DEGREE))
    edited = weights[:-4] + struct.pack("<f", -1.0)
    for node in range(NODES):
        h.update(edited if node in ROWS else weights)
    return h.hexdigest()


def run(case, native):
    os.environ["TIDEGRAPH_MAX_MATERIALIZE_BYTES"] = "0"
    os.environ["RAYON_NUM_THREADS"] = "2"
    tg = load_sdk(native)
    graph = tg.import_ipc(os.environ["TG_DELTA_INPUT"], mode="lazy", chunk_nodes=CHUNK,
                          host_limit_bytes=LAYOUT["host_limit_bytes"])
    pairs = [(u, u + DEGREE) for u in ROWS]
    edges = [(u, v + 1, -1.0) for u, v in pairs]
    width = 2 * len(ROWS) // CASES[case]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "output"
        before = peak_rss_bytes()
        start = time.perf_counter_ns()
        for i in range(0, len(ROWS), width):
            graph.remove_edges(pairs[i:i + width])
            graph.add_edges(edges[i:i + width])
        edit_us = (time.perf_counter_ns() - start) // 1000
        pending = graph.pending_delta_edges
        start = time.perf_counter_ns()
        graph.compact_disk(str(path))
        compact_us = (time.perf_counter_ns() - start) // 1000
        after = peak_rss_bytes()
        if not graph.is_disk_scanned or graph.num_edges != ENTRIES or graph.pending_delta_edges:
            raise ValueError("generation was not installed")
        del graph
        return dict(
            batches=CASES[case], pending=pending, edit_us=edit_us, compact_us=compact_us,
            peak_before_bytes=before, peak_after_bytes=after, peak_increase_bytes=after-before,
            sha256=check(path, "ipc"),
        )


def verify(report):
    runs = report["runs"]
    if len(runs) != 3 * len(CASES) or any(report[k] != v for k, v in LAYOUT.items()):
        raise ValueError("unexpected delta configuration")
    reference = expected()
    summary = {}
    for count in CASES:
        group = [row for row in runs if row["batches"] == count]
        if len(group) != 3:
            raise ValueError("missing repetitions")
        for row in group:
            if not (
                row["sha256"] == reference and row["pending"] == 2 * len(ROWS)
                and row["edit_us"] > 0 and row["compact_us"] > 0
                and 0 < row["peak_before_bytes"] <= row["peak_after_bytes"]
                and row["peak_increase_bytes"] == row["peak_after_bytes"] - row["peak_before_bytes"]
            ):
                raise ValueError(f"invalid delta run {row}")
        summary[count] = {
            k: statistics.median(r[k] for r in group)
            for k in ("edit_us", "compact_us", "peak_increase_bytes")
        }
    return summary


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        if "--case" not in sys.argv and "--verify" not in sys.argv:
            prefix = Path(folder) / "source"
            prepare(prefix)
            os.environ["TG_DELTA_INPUT"] = str(prefix)
        run_suite(__file__, __doc__, CASES, run, verify, **LAYOUT)
