"""Compare PageRank state, decoded blocks and process high water in separate children."""

import argparse
from array import array
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from import_watermark import load_sdk, peak_rss_bytes

ROWS, BLOCKS, ROUNDS = 4096, 128, 4
NODES = ROWS * BLOCKS
# (state layout, quota after watermark excluding one window, explicit chunk cache cap)
CASES = {
    "single_window": ("resident", NODES * 12 + (16 << 20), 0),
    "reuse": ("resident", NODES * 12 + (16 << 20), None),
    "limited": ("resident", NODES * 12 + (1 << 20), None),
    "scores": ("paged_scores", NODES * 8 + 16000, None),
    "both": ("paged", 43000, None),
}


def prepare(tg, path):
    src = array("I", range(NODES))
    dst = array("I", (u // 2 for u in range(NODES)))
    if sys.byteorder != "little":
        src.byteswap()
        dst.byteswap()
    graph = tg.import_edges_bytes(src.tobytes(), dst.tobytes(), directed=True, num_nodes=NODES)
    graph.export_ipc(str(path))


def reference():
    # Each destination in the first half has two equal predecessors. Pulling
    # from them doubles the index each round. All terms here are exact binary fractions.
    restart = 0.125 / NODES
    score = [1.0 / NODES]
    for _ in range(ROUNDS):
        score = [restart] + [restart + 1.75 * v for v in score]
    return score


def one(tg, path, case):
    layout, state_bytes, cache_bytes = CASES[case]
    graph = tg.import_ipc(str(path), mode="lazy", chunk_nodes=ROWS)
    window = graph.explain_pagerank_batches(engine="cpu")["window_bytes"]
    limit = window + state_bytes
    expected = reference()
    cursor = 0

    def visit(first, scores):
        nonlocal cursor
        if first != cursor:
            raise ValueError("nonconsecutive batch")
        for u, value in enumerate(scores, first):
            band = min(ROUNDS, NODES.bit_length() - 1 - u.bit_length())
            if value != expected[band]:
                raise ValueError(f"wrong score at {u}: {value} vs {expected[band]}")
        cursor += len(scores)

    with tempfile.TemporaryDirectory(prefix="tg-rank-state-") as root:
        before = peak_rss_bytes()
        result = graph.pagerank_batches(
            visit, engine="cpu", alpha=0.875, max_iters=ROUNDS, tol_l1=0.0,
            host_limit_bytes=(5 * limit + 3) // 4, chunk_cache_limit_bytes=cache_bytes,
            scratch_dir=root,
        )
        after = peak_rss_bytes()
        if any(Path(root).iterdir()):
            raise ValueError("leaked scratch file")

    plan, work = result["plan"], result["work"]
    reads = BLOCKS if case == "reuse" else ROUNDS * BLOCKS
    if (cursor != NODES or plan["storage"] != layout or plan["peak_host_bytes"] > limit
            or plan["memory_watermark_pct"] != 80 or work["iterations"] != ROUNDS
            or work["converged"] or work["score_sum"] != 1.0
            or work["chunks_read"] != reads or work["chunk_cache_hits"] != ROUNDS * BLOCKS - reads
            or work["chunk_cache_peak_bytes"] > plan["chunk_cache_limit_bytes"]
            or bool(plan["chunk_cache_limit_bytes"]) != (case == "reuse")
            or bool(result["io"]["writes"]) != (layout != "resident")
            or bool(work["accumulator_io"]["writes"]) != (layout == "paged")):
        raise ValueError(result)
    return {"case": case, "peak_before_bytes": before, "peak_after_bytes": after,
            "peak_increase_bytes": after - before, "execution": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--child", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--prefix", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    tg = load_sdk(args.native)
    if args.child:
        print(json.dumps(one(tg, args.prefix, args.child)))
        return
    runs = []
    with tempfile.TemporaryDirectory(prefix="tg-rank-rss-") as root:
        path = Path(root) / "graph"
        prepare(tg, path)
        for i in range(3):
            for case in list(CASES)[i:] + list(CASES)[:i]:
                cmd = [sys.executable, __file__, "--child", case, "--prefix", str(path)]
                if args.native:
                    cmd += ["--native", str(args.native.resolve())]
                runs.append(json.loads(subprocess.check_output(cmd)))
    print(json.dumps({"system": platform.platform(), "python": platform.python_version(),
                      "version": tg.__version__, "chunk_nodes": ROWS, "nodes": NODES,
                      "edges": NODES, "shape": "u_to_floor_half", "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
