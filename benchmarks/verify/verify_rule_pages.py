"""Collect isolated rule-page measurements or verify saved evidence with Python alone."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess

ROWS = 1 << 22
BLOCK = 8192
MIB = 1 << 20
CASES = ("bucket", "window")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(result):
    case, plan, observed = result["case"], result["plan"], result["observed"]
    tiles = ROWS // BLOCK
    require(case in CASES and result["debug_assertions"] is False, "unknown or debug case")
    require(plan["kernel"] in ("cpu_simd:rule_blocks_cpu_rayon", "cpu_simd:rule_blocks_cpu_rayon/v1")
            and plan["cluster"] is None and plan["partition_workers"] == 1,
            "unexpected execution path")
    require(plan["num_nodes"] == ROWS and plan["tile_nodes"] == BLOCK
            and plan["top_k"] == 1 and plan["tiles"] == tiles, "wrong graph or tile")
    require(result["verified_rows"] == ROWS and result["verified_edges"] == ROWS - 1,
            "missing reference rows")
    host, scratch = result["host_limit_bytes"], result["scratch_limit_bytes"]
    require(host == 15 * MIB and scratch == 512 * MIB, "unexpected budget")
    require(result["input_file_bytes"] == 8 * ROWS > host
            and result["full_index_bytes"] == 4 * ROWS > host, "fixture fits in memory")
    require(plan["input_slots"] == 2 and
            plan["input_bytes"] == observed["input_peak_bytes"] == 16 * BLOCK and
            plan["index_bytes"] == observed["index_peak_bytes"] == 4 * BLOCK,
            "not using bounded page buffers")
    require(observed["staged_bytes"] == plan["staged_input_bytes"] == 12 * ROWS,
            "wrong indexed file size")
    require(observed["heap_peak_bytes"] == plan["heap_bytes"] == 12 * BLOCK and
            result["output_tile_peak_bytes"] == 16 * BLOCK + 8 <= plan["tile_bytes"],
            "unexpected result buffer size")
    # Consecutive blocks share a bucket at their seam. In the forward window
    # case, key ranges touch within one tick in either direction. Both read
    # the diagonal and its two neighbors before checking individual IDs.
    reads = tiles + 2 * (tiles - 1)
    require(result["compiled"] == 1 and observed["source_reads"] == tiles
            and observed["target_reads"] == result["tile_pairs"] == reads
            and observed["skipped_pairs"] == tiles * tiles - reads, "bad page pruning or replay")
    require(plan["checkpoint_bytes"] == plan["checkpoint_estimate_bytes"] == 0,
            "unexpected checkpoint")
    expected = sum(plan[k] for k in ("heap_bytes", "tile_bytes", "metadata_bytes",
                                    "input_bytes", "index_bytes", "kernel_bytes", "writer_bytes"))
    require(result["peak_host_reserved_bytes"] == plan["peak_host_bytes"] == expected
            <= host * 4 // 5, "wrong host charge")
    require(result["peak_scratch_reserved_bytes"] == plan["output_estimate_bytes"] + 12 * ROWS
            <= scratch, "wrong disk charge")
    require(result["elapsed_ms"] > 0 and (result["peak_working_set_bytes"] or 0) > 0,
            "missing elapsed time or process peak")


def validate(report):
    require(report["rayon_threads"] == 4 and report["implicit_materialization_bytes"] == 0,
            "wrong experiment settings")
    require([r["case"] for r in report["runs"]] == ["bucket", "window", "window", "bucket"],
            "expected two counterbalanced rounds")
    for run in report["runs"]:
        verify(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--binary", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        validate(json.loads(args.verify.read_text(encoding="utf-8-sig")))
        print("Verified two rounds of file-backed buckets and windows")
        return
    runs = []
    for case in (*CASES, *reversed(CASES)):
        command = [str(args.binary.resolve(strict=True)), case]
        env = dict(os.environ, RAYON_NUM_THREADS="4", TIDEGRAPH_MAX_MATERIALIZE_BYTES="0")
        sample = json.loads(subprocess.check_output(command, env=env))
        verify(sample)
        runs.append(sample)
    report = {"system": platform.platform(), "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
              "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
              "rayon_threads": 4, "implicit_materialization_bytes": 0, "runs": runs}
    validate(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
