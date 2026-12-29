"""Measure process high water separately from decoded CSR payload. One run per child."""

import argparse
from array import array
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from import_watermark import load_sdk, peak_rss_bytes

ROWS = 4096
BLOCKS = 128
NODES = ROWS * BLOCKS
DEPTH = BLOCKS * 4
CAPS = (0, 1 << 20, 16 << 20, -1)


def vertex(i: int) -> int:
    return (i % BLOCKS) * ROWS + i // BLOCKS


def prepare(tg, path):
    # One loop per row fills each block. A single directed path visits all
    # blocks four times, with known distances and unreachable nodes.
    src = array("I", range(NODES))
    dst = src[:]
    src.extend(vertex(i) for i in range(DEPTH - 1))
    dst.extend(vertex(i) for i in range(1, DEPTH))
    if sys.byteorder != "little":
        src.byteswap()
        dst.byteswap()
    graph = tg.import_edges_bytes(src.tobytes(), dst.tobytes(), directed=True, num_nodes=NODES)
    graph.export_ipc(str(path))


def one(tg, path, cap):
    disk = tg.import_ipc(str(path), mode="lazy", chunk_nodes=ROWS)
    cursor = 0

    def accept(first, batch):
        nonlocal cursor
        if first != cursor:
            raise ValueError("out of order batch")
        for u, value in enumerate(batch, first):
            depth = (u % ROWS) * BLOCKS + u // ROWS
            if value != (depth if depth < DEPTH else 2**32 - 1):
                raise ValueError(f"wrong distance at {u}")
        cursor += len(batch)

    before = peak_rss_bytes()
    limit = None if cap == -1 else cap
    result = disk.bfs_batches(0, accept, engine="cpu", chunk_cache_limit_bytes=limit)
    after = peak_rss_bytes()
    work = result["work"]
    expected_reads = {-1: 2 * BLOCKS, 16 << 20: BLOCKS}.get(cap, DEPTH)
    if (cursor != NODES or work["chunks_read"] != expected_reads
            or work["chunk_cache_hits"] != DEPTH - expected_reads
            or work["chunk_cache_peak_bytes"] > result["plan"]["chunk_cache_limit_bytes"]
            or result["plan"]["chunk_cache_on_backtrack"] != (cap == -1) or result["io"]["writes"] != 0):
        raise ValueError(result)
    return {"cap_bytes": limit, "reads": work["chunks_read"], "hits": work["chunk_cache_hits"],
            "decoded_peak_bytes": work["chunk_cache_peak_bytes"], "peak_before_bytes": before,
            "peak_after_bytes": after, "peak_increase_bytes": after - before}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--child", type=int, choices=CAPS, help=argparse.SUPPRESS)
    parser.add_argument("--prefix", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    tg = load_sdk(args.native)
    if args.child is not None:
        print(json.dumps(one(tg, args.prefix, args.child)))
        return
    runs = []
    with tempfile.TemporaryDirectory(prefix="tg-bfs-cache-") as root:
        path = Path(root) / "graph"
        prepare(tg, path)
        for _ in range(3):
            for cap in CAPS:
                cmd = [sys.executable, __file__, "--child", str(cap), "--prefix", str(path)]
                if args.native:
                    cmd += ["--native", str(args.native.resolve())]
                runs.append(json.loads(subprocess.check_output(cmd)))
    print(json.dumps({"system": platform.platform(), "python": platform.python_version(),
                      "version": tg.__version__, "chunk_nodes": ROWS, "nodes": NODES,
                      "edges": NODES + DEPTH - 1, "shape": "self_loops_and_path", "runs": runs},
                     indent=2))


if __name__ == "__main__":
    main()
