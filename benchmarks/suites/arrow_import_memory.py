"""Compare Arrow import decisions and OS high-water marks in isolated processes."""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from import_watermark import MIB, load_sdk, peak_rss_bytes

ROWS = 524_288
BATCH_ROWS = 32_768
CHUNK_NODES = 8_192
CASES = (("auto", 20, "lazy"), ("full", 20, "rejected"), ("auto", 48, "full"))


def run(case, native):
    import pyarrow as pa

    tg = load_sdk(native)
    mode, limit, expected = CASES[case]
    data = pa.Table.from_batches(
        [
            pa.record_batch(
                [
                    pa.array(range(i, i + BATCH_ROWS), pa.uint32()),
                    pa.array(range(i + 1, i + 1 + BATCH_ROWS), pa.uint32()),
                ],
                names=["src", "dst"],
            )
            for i in range(0, ROWS, BATCH_ROWS)
        ]
    )
    with tempfile.TemporaryDirectory(prefix="tg-arrow-bench-") as tmp:
        cache = Path(tmp) / "cache"
        opts = dict(
            directed=False,
            host_limit_bytes=limit * MIB,
            chunk_nodes=CHUNK_NODES,
            cache_dir=str(cache),
        )
        before = peak_rss_bytes()
        start = time.perf_counter_ns()
        report = tg.preflight_arrow(data, **opts)
        probe_us = (time.perf_counter_ns() - start) // 1000
        if cache.exists() or report["source_stats"]["entries"] != 2 * ROWS:
            raise RuntimeError("preflight mutated the cache or miscounted edges")
        after_probe = peak_rss_bytes()
        start = time.perf_counter_ns()
        try:
            graph = tg.import_arrow(data, mode=mode, **opts)
        except tg.BudgetExceededError as err:
            if expected != "rejected" or err.resource != "host":
                raise
            actual = "rejected"
        else:
            actual = "lazy" if graph.is_disk_scanned else "full"
            if (graph.num_nodes, graph.logical_num_edges, graph.num_edges) != (
                ROWS + 1,
                ROWS,
                2 * ROWS,
            ):
                raise RuntimeError("wrong graph counts")
        import_us = (time.perf_counter_ns() - start) // 1000
        after = peak_rss_bytes()
        if actual != expected or (actual == "lazy") != cache.exists():
            raise RuntimeError(f"unexpected store {actual} for {mode} at {limit} MiB")
        result = dict(
            mode=mode,
            host_limit_bytes=limit * MIB,
            available_bytes=report["budget"]["available_host_bytes"],
            full_upper_bytes=report["peak_host_bytes"]["upper_bytes"],
            lazy_upper_bytes=report["lazy_host_bytes"]["upper_bytes"],
            recommendation=report["recommendation"],
            actual=actual,
            peak_before_bytes=before,
            peak_after_probe_bytes=after_probe,
            peak_after_import_bytes=after,
            peak_increase_bytes=after - before,
            probe_us=probe_us,
            import_us=import_us,
            cache_bytes=sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()),
        )
        if actual != "rejected":
            del graph
        return result


def verify(report):
    runs = report["runs"]
    if (report["rows"], report["batch_rows"], report["chunk_nodes"]) != (
        ROWS,
        BATCH_ROWS,
        CHUNK_NODES,
    ):
        raise ValueError("unexpected input layout")
    if len(runs) < 3 * len(CASES) or len(runs) % len(CASES):
        raise ValueError("incomplete repetitions")
    summary = {}
    for i, (mode, limit, expected) in enumerate(CASES):
        group = runs[i :: len(CASES)]
        for row in group:
            available = limit * MIB * 4 // 5
            if not (
                (row["mode"], row["host_limit_bytes"], row["actual"])
                == (mode, limit * MIB, expected)
                and row["available_bytes"] == available
                and 0 < row["lazy_upper_bytes"] <= available
                and (0 < row["full_upper_bytes"] <= available) == (limit == 48)
                and row["full_upper_bytes"] > row["lazy_upper_bytes"]
                and row["recommendation"] == ("full" if limit == 48 else "lazy")
                and 0
                < row["peak_before_bytes"]
                <= row["peak_after_probe_bytes"]
                <= row["peak_after_import_bytes"]
                and row["peak_increase_bytes"]
                == row["peak_after_import_bytes"] - row["peak_before_bytes"]
                and row["probe_us"] > 0
                and row["import_us"] > 0
                and (
                    row["cache_bytes"] > 0
                    if expected == "lazy"
                    else row["cache_bytes"] == 0
                )
            ):
                raise ValueError(f"inconsistent import measurement {row}")
        summary[expected] = {
            k: statistics.median(row[k] for row in group)
            for k in ("peak_increase_bytes", "import_us", "probe_us", "cache_bytes")
        }
    return summary


def run_suite(script, description, cases, measure, validate, **layout):
    """Run each Arrow import in a fresh process, sharing the same result envelope."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--case", type=int, choices=range(len(cases)))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(validate(json.loads(args.verify.read_text(encoding="utf8")))))
        return
    if not args.native:
        parser.error("--native is required for measurements")
    if args.case is not None:
        print(json.dumps(measure(args.case, args.native)))
        return
    import pyarrow

    runs = []
    for _ in range(3):
        for case in range(len(cases)):
            output = subprocess.check_output(
                [
                    sys.executable,
                    script,
                    "--native",
                    str(args.native),
                    "--case",
                    str(case),
                ]
            )
            runs.append(json.loads(output))
    report = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        pyarrow=pyarrow.__version__,
        native_profile=args.native.parent.name,
        runs=runs,
        **layout,
    )
    print(json.dumps(validate(report)))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    run_suite(
        __file__, __doc__, CASES, run, verify,
        rows=ROWS, batch_rows=BATCH_ROWS, chunk_nodes=CHUNK_NODES,
    )
