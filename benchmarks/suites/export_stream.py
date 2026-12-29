"""Check disk exports against an independently generated directed graph."""

import hashlib
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from arrow_import_memory import run_suite
from import_watermark import load_sdk, peak_rss_bytes

NODES, DEGREE = 8192, 256
CHUNK, OUTPUT, TOP = 128, 512, 7
ENTRIES = NODES * DEGREE
CASES = ("ipc", "graphar", "csv")
META = {
    b"directed": b"true", b"tg_layout": b"expanded-csr-v1",
    b"edge_num": str(ENTRIES).encode(), b"logical_edges": str(ENTRIES).encode(),
    b"self_loops": b"0",
}


def columns():
    import numpy as np

    ptr = np.arange(NODES + 1, dtype="<i8") * DEGREE
    rows = np.arange(NODES, dtype="<u4")[:, None]
    rank = np.arange(DEGREE, dtype="<u4")
    ids = ((rows + rank + 1) % NODES).ravel()
    return ptr, ids, np.tile(rank.astype("<f4"), NODES)


def prepare(prefix):
    import pyarrow as pa

    ptr, ids, weights = columns()
    for suffix, fields, meta in [
        ("indptr", {"indptr": ptr}, META),
        ("edges", {"indices": ids, "weights": weights}, None),
    ]:
        batch = pa.record_batch(fields, metadata=meta)
        with pa.ipc.new_file(f"{prefix}.{suffix}.arrow", batch.schema) as writer:
            writer.write_batch(batch)


def digest(ptr, ids, weights):
    import numpy as np

    h = hashlib.sha256()
    for data, dtype in [(ptr, "<i8"), (ids, "<u4"), (weights, "<f4")]:
        h.update(np.asarray(data, dtype=dtype).tobytes())
    return h.hexdigest()


def check(path, kind):
    if kind == "csv":
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if kind == "ipc":
        import pyarrow as pa

        index = pa.ipc.open_file(f"{path}.indptr.arrow")
        edges = pa.ipc.open_file(f"{path}.edges.arrow")
        if index.schema.metadata != META or index.num_record_batches != NODES // CHUNK:
            raise ValueError("wrong IPC structure or counts")
        table = edges.read_all()
        return digest(index.read_all()["indptr"], table["indices"], table["weights"])

    import numpy as np
    import pyarrow.parquet as pq

    root = path / "edge/node_sim_node/ordered_by_source"
    ptr, ids, weights = [], [], []
    for chunk in range(NODES // OUTPUT):
        name = f"chunk{chunk}.parquet"
        local = pq.read_table(root / "offset" / name)["offset"].to_numpy()
        data = pq.read_table(root / "adj_list" / name)
        if len(local) != OUTPUT + 1 or local[0] or local[-1] != len(data):
            raise ValueError("bad chunk boundaries")
        ptr.append(local[1:] + chunk * OUTPUT * DEGREE)
        ids.append(data["destination"].to_numpy())
        weights.append(data["weight"].to_numpy())
    return digest(np.concatenate([[0], *ptr]), np.concatenate(ids), np.concatenate(weights))


def run(case, native):
    os.environ["TIDEGRAPH_MAX_MATERIALIZE_BYTES"] = "0"
    os.environ["RAYON_NUM_THREADS"] = "2"
    tg = load_sdk(native)
    kind = CASES[case]
    graph = tg.import_ipc(os.environ["TG_BENCH_INPUT"], mode="lazy", chunk_nodes=CHUNK)
    if not graph.is_disk_scanned or graph.num_edges != ENTRIES or not graph.is_directed:
        raise ValueError("wrong input")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out"
        before = peak_rss_bytes()
        start = time.perf_counter_ns()
        if kind == "graphar":
            graph.export_graphar(str(path), chunk_nodes=OUTPUT)
        elif kind == "ipc":
            graph.export_ipc(str(path))
        else:
            graph.export_csv(str(path), max_edges=TOP)
        elapsed = (time.perf_counter_ns() - start) // 1000
        after = peak_rss_bytes()
        return dict(
            format=kind, export_us=elapsed, sha256=check(path, kind),
            peak_before_bytes=before, peak_after_bytes=after, peak_increase_bytes=after-before,
            output_bytes=sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file()),
        )


LAYOUT = dict(nodes=NODES, degree=DEGREE, chunk_nodes=CHUNK, output_nodes=OUTPUT,
              top=TOP, threads=2, materialize_bytes=0)


def verify(report):
    runs = report["runs"]
    if len(runs) != 3 * len(CASES) or any(report[k] != v for k, v in LAYOUT.items()):
        raise ValueError("unexpected test configuration")
    topology = digest(*columns())
    csv = "source,destination,weight\n" + "".join(
        f"{i},{i + DEGREE},{DEGREE - 1}\n" for i in range(TOP)
    )
    summary = {}
    for i, kind in enumerate(CASES):
        group = runs[i::len(CASES)]
        expected = hashlib.sha256(csv.encode()).hexdigest() if kind == "csv" else topology
        for row in group:
            if not (
                row["format"] == kind and row["sha256"] == expected
                and row["export_us"] > 0 and row["output_bytes"] > 0
                and (kind != "csv" or row["output_bytes"] == len(csv))
                and 0 < row["peak_before_bytes"] <= row["peak_after_bytes"]
                and row["peak_increase_bytes"] == row["peak_after_bytes"] - row["peak_before_bytes"]
            ):
                raise ValueError(f"invalid disk export {row}")
        summary[kind] = {
            k: statistics.median(r[k] for r in group)
            for k in ("export_us", "peak_increase_bytes", "output_bytes")
        }
    return summary


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        if "--case" not in sys.argv and "--verify" not in sys.argv:
            source = Path(folder) / "input"
            prepare(source)
            os.environ["TG_BENCH_INPUT"] = str(source)
        run_suite(__file__, __doc__, CASES, run, verify, **LAYOUT)
