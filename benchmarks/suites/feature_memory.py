"""Measure feature placement in isolated processes. PyArrow only writes the fixtures."""

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from import_watermark import MIB, load_sdk, peak_rss_bytes

# auto sees a table larger than its load quota. Lazy reuses the same index.
SCENARIOS = (
    ("resident", "full", 64, "full"),
    ("cold", "auto", 4, "lazy"),
    ("warm", "lazy", 4, "lazy"),
    ("strict", "full", 4, "rejected"),
)


def prepare(root, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    names = [f"n{i}" for i in range(rows)]
    tags = [["shared", f"t{i % 256}", "shared"] for i in range(rows)]
    with (root / "items.csv").open("w", encoding="utf-8") as output:
        output.write("id,tags\n")
        for name, values in zip(names, tags, strict=True):
            output.write(f"{name},{'|'.join(values)}\n")
    pq.write_table(pa.table({"id": names, "tags": tags}), root / "items.parquet",
                   row_group_size=4096, compression="snappy")


def generation(cache):
    return {str(p.relative_to(cache)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in cache.rglob("*") if p.is_file() and "data" in p.relative_to(cache).parts}


def measure(native, path, case, rows):
    tg = load_sdk(native)
    phase, mode, limit_mib, expected = SCENARIOS[case]
    cache = path.with_suffix(path.suffix + ".cache")
    load = tg.load_features_csv if path.suffix == ".csv" else tg.load_features_parquet
    previous = generation(cache)
    before = peak_rss_bytes()
    try:
        table = load(str(path), mode=mode, tile_nodes=4096, cache_dir=str(cache),
                     host_limit_bytes=limit_mib * MIB)
    except tg.BudgetExceededError as exc:
        if exc.resource != "host":
            raise
        placement = "rejected"
    else:
        placement = "lazy" if table.is_disk_scanned else "full"
        if (table.num_nodes, table.num_features) != (rows, 257):
            raise ValueError("incorrect feature dimensions")
    after = peak_rss_bytes()
    current = generation(cache)
    if placement != expected:
        raise ValueError((phase, placement, expected))
    if phase == "cold":
        if previous or not current:
            raise ValueError("expected a newly published cache")
    elif current != previous or (phase == "warm" and not previous):
        raise ValueError("unexpected cache change")
    return dict(format=path.suffix[1:], phase=phase, mode=mode, limit_bytes=limit_mib * MIB,
                placement=placement, peak_before_bytes=before, peak_after_bytes=after,
                peak_increase_bytes=after - before, source_bytes=path.stat().st_size,
                cache_bytes=sum(size for size, _ in current.values()))


def verify(report):
    """Recompute working-set changes and check every format's cache lifecycle."""
    if (report["rows"], report["distinct_symbols"], report["tile_nodes"]) != (100_000, 257, 4096):
        raise ValueError("unexpected fixture dimensions")
    samples = report["runs"]
    group_size = len(SCENARIOS) * 2
    if not samples or len(samples) % group_size:
        raise ValueError("incomplete sample set")
    results = iter(samples)
    for run in range(len(samples) // group_size):
        for kind in ("csv", "parquet"):
            source_bytes = cache_bytes = None
            for phase, mode, limit_mib, placement in SCENARIOS:
                result = next(results)
                expected = (run, kind, phase, mode, limit_mib * MIB, placement)
                fields = ("run", "format", "phase", "mode", "limit_bytes", "placement")
                if tuple(result[key] for key in fields) != expected:
                    raise ValueError(f"unexpected scenario, expected {expected}")
                for key in ("peak_before_bytes", "peak_after_bytes", "peak_increase_bytes",
                            "cache_bytes", "source_bytes"):
                    if type(result[key]) is not int or result[key] < 0:
                        raise ValueError(f"invalid {key}")
                delta = result["peak_after_bytes"] - result["peak_before_bytes"]
                if result["peak_before_bytes"] == 0 or result["peak_increase_bytes"] != delta:
                    raise ValueError("peak difference does not match the raw readings")
                if phase == "resident":
                    source_bytes = result["source_bytes"]
                    if not source_bytes or result["cache_bytes"]:
                        raise ValueError("invalid resident source or cache")
                if source_bytes != result["source_bytes"]:
                    raise ValueError("source size changed")
                if phase == "cold":
                    cache_bytes = result["cache_bytes"]
                if phase != "resident" and (not cache_bytes or result["cache_bytes"] != cache_bytes):
                    raise ValueError("cache size changed")
    return len(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--verify", type=Path, help="validate a stored JSON report without the SDK")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--child", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--path", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify:
        count = verify(json.loads(args.verify.read_text(encoding="utf-8")))
        print(f"verified {count} feature memory samples")
        return
    rows = 100_000
    if args.child is not None:
        print(json.dumps(measure(args.native, args.path, args.child, rows)))
        return
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    runs = []
    for run in range(args.repeat):
        with tempfile.TemporaryDirectory(prefix="tg-features-") as work:
            root = Path(work)
            prepare(root, rows)
            for kind in ("csv", "parquet"):
                for i in range(len(SCENARIOS)):
                    cmd = [sys.executable, __file__, "--child", str(i),
                           "--path", str(root / f"items.{kind}")]
                    if args.native:
                        cmd.extend(["--native", str(args.native.resolve())])
                    runs.append(dict(run=run, **json.loads(subprocess.check_output(cmd))))
    report = dict(system=platform.platform(), python=platform.python_version(),
                  version=load_sdk(args.native).__version__, rows=rows,
                  distinct_symbols=257, tile_nodes=4096, runs=runs)
    verify(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
