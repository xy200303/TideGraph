"""Measure one PostgreSQL snapshot per fresh client process, with an isolated local server."""

import argparse
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile

from import_watermark import CASES, MIB, ROOT, load_sdk, peak_rss_bytes


def measure(native, case, cache):
    tg = load_sdk(native)
    dsn = os.environ.pop("TG_EPHEMERAL_PG_DSN")
    mode, cap_mib, expected = CASES[case]
    query = ("SELECT (i%256)::int, ((i+1)%256)::int, 1::real, i::bigint "
             "FROM generate_series(0,199999) i")
    cap = cap_mib * MIB
    opts = dict(directed=False, direct_node_ids=True, nodes_query="SELECT 400::int",
                host_limit_bytes=cap, chunk_nodes=8, cache_dir=str(cache))
    before = peak_rss_bytes()
    report = tg.preflight_pg(dsn, query, **opts)
    after_probe = peak_rss_bytes()
    budget = report["budget"]
    available = budget["available_host_bytes"]
    if budget["memory_watermark_pct"] != 80 or available != cap * 4 // 5:
        raise RuntimeError("expected an 80% watermark and sufficient free memory")
    if cache.exists() or report["recommendation"] is not None:
        raise RuntimeError("offline probe cannot publish or assume a row count")
    try:
        graph = tg.import_pg(dsn, query, mode=mode, **opts)
    except tg.BudgetExceededError as exc:
        if expected != "rejected" or cache.exists() or exc.resource != "host":
            raise
        actual = "rejected"
    else:
        actual = "lazy" if graph.is_disk_scanned else "full"
        if (graph.num_nodes, graph.logical_num_edges, graph.num_edges) != (401, 200_000, 400_000):
            raise RuntimeError("unexpected counts")
    peak = peak_rss_bytes()
    if actual != expected:
        raise RuntimeError(f"expected {expected}, got {actual}")
    return {
        "mode": mode, "host_limit_bytes": cap, "available_bytes": available, "actual": actual,
        "peak_before_bytes": before, "peak_after_probe_bytes": after_probe,
        "peak_after_import_bytes": peak, "peak_increase_bytes": peak - before,
        "cache_bytes": sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--child", type=int, choices=range(len(CASES)), help=argparse.SUPPRESS)
    parser.add_argument("--cache", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child is not None:
        print(json.dumps(measure(args.native, args.child, args.cache)))
        return
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    sys.path.insert(0, str(ROOT / "scripts"))
    from ephemeral_pg import postgres

    output = {
        "platform": platform.platform(), "python": platform.python_version(),
        "server": subprocess.check_output(["postgres", "--version"], text=True).strip(),
        "memory_watermark_pct": 80, "rows": 200_000, "chunk_nodes": 8, "runs": [],
    }
    with tempfile.TemporaryDirectory(prefix="tg-measure-") as work:
        with postgres(Path(work)) as (dsn, _):
            for run in range(args.repeat):
                for case in range(len(CASES)):
                    cache = Path(work) / f"cache-{run}-{case}"
                    cmd = [sys.executable, __file__, "--child", str(case), "--cache", str(cache)]
                    if args.native:
                        cmd.extend(["--native", str(args.native)])
                    data = subprocess.check_output(cmd, env=dict(os.environ, TG_EPHEMERAL_PG_DSN=dsn))
                    output["runs"].append({"run": run + 1, **json.loads(data)})
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
