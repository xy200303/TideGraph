"""Measure a forward-only producer. Only the two endpoint columns enter the graph."""

import statistics
import tempfile
import time
from pathlib import Path

from arrow_import_memory import run_suite
from import_watermark import MIB, load_sdk, peak_rss_bytes

LIMIT = 16 * MIB
# Mode, pages, rows per page, nodes per bucket. Padding is freshly allocated
# on each pull. The two lazy groups have the same page size and vertex domain.
CASES = (("lazy", 8, 256, 32), ("lazy", 257, 256, 32), ("auto", 32, 8192, 128))


def run(case, native):
    import pyarrow as pa

    tg = load_sdk(native)
    mode, count, size, chunk = CASES[case]
    src = pa.array(range(size), pa.uint32())
    dst = pa.array(range(1, size + 1), pa.uint32())
    width = 2 * MIB // size
    payload = b"x" * width

    def make_page():
        return pa.record_batch(
            {"src": src, "dst": dst, "unused": pa.array([payload] * size, pa.binary(width))}
        )

    schema = make_page().schema
    consumed = 0
    first_disk = None
    with tempfile.TemporaryDirectory(prefix="tg-reader-") as tmp:
        cache = Path(tmp) / "cache"

        def pages():
            nonlocal consumed, first_disk
            for i in range(count):
                if first_disk is None and cache.exists() and any(cache.rglob("_tmp_buckets")):
                    first_disk = i
                page = make_page()
                consumed += page.nbytes
                yield page
                del page

        reader = pa.RecordBatchReader.from_batches(schema, pages())
        before = peak_rss_bytes()
        start = time.perf_counter_ns()
        graph = tg.import_arrow(
            reader,
            mode=mode,
            directed=False,
            retain_extra_properties=False,
            chunk_nodes=chunk,
            cache_dir=str(cache),
            host_limit_bytes=LIMIT,
        )
        elapsed = (time.perf_counter_ns() - start) // 1000
        after = peak_rss_bytes()
        row = dict(
            mode=mode, pages=count, batch_rows=size, chunk_nodes=chunk,
            input_bytes=consumed, host_limit_bytes=LIMIT, first_disk_after_pages=first_disk,
            nodes=graph.num_nodes, logical_edges=graph.logical_num_edges, entries=graph.num_edges,
            disk=graph.is_disk_scanned, peak_before_bytes=before, peak_after_bytes=after,
            peak_increase_bytes=after - before, import_us=elapsed,
        )
        del graph
        return row


def verify(report):
    runs = report["runs"]
    if len(runs) < 3 * len(CASES) or len(runs) % len(CASES):
        raise ValueError("incomplete reader runs")
    summary = {}
    for i, (mode, count, size, chunk) in enumerate(CASES):
        group = runs[i::len(CASES)]
        for row in group:
            spill = row["first_disk_after_pages"]
            if not (
                (row["mode"], row["pages"], row["batch_rows"], row["chunk_nodes"])
                == (mode, count, size, chunk)
                and row["input_bytes"] == count * (2 * MIB + 8 * size)
                and row["host_limit_bytes"] == LIMIT
                and row["disk"] is True
                and isinstance(spill, int)
                and (spill == 1 if mode == "lazy" else 1 < spill < count)
                and (row["nodes"], row["logical_edges"], row["entries"])
                == (size + 1, count * size, 2 * count * size)
                and row["peak_before_bytes"] > 0
                and row["peak_increase_bytes"] == row["peak_after_bytes"] - row["peak_before_bytes"]
                and row["peak_increase_bytes"] >= 0
                and (count != 257 or row["peak_increase_bytes"] < row["input_bytes"] // 4)
                and row["import_us"] > 0
            ):
                raise ValueError(f"inconsistent reader measurement {row}")
        summary[f"{mode}-{count}"] = {
            key: statistics.median(row[key] for row in group)
            for key in ("first_disk_after_pages", "peak_increase_bytes", "import_us")
        }
    return summary


if __name__ == "__main__":
    run_suite(__file__, __doc__, CASES, run, verify)
