"""Validate the Top-K pipeline with UCI Covertype. See docs/benchmarks/算子开发者评测指南.md.

Jock Blackard (1998), https://doi.org/10.24432/C50K5N, CC BY 4.0.
No data is distributed. The prefix is scaled for cosine and binned for Jaccard.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROWS = 131_089
K = 32
TILE = 2048
THREADS = 4
DOI = "10.24432/C50K5N"
PREFIX_SHA256 = "6fc80a20222c5623693176a857dd72e4253082b58ed0f1836ae9783c09ec042a"
ARCHIVE_SHA256 = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"
INPUT = {
    "vector_sha256": "0e7a3d5ba52c9b6daa6a1a6fc03dfabf5c3959a7bdd105df20a2d8421e15dcc7",
    "feature_sha256": "62258a239a18dbf59e6a39719e0486f4c3059c5b8d37407d49561c35384fbf8d",
    "vector_bytes": 5243560, "feature_bytes": 9379622,
}
CASES = ("cosine", "jaccard", "jaccard", "cosine")
VECTOR = struct.Struct("<10f")
CENTERS = (2750, 180, 15, 250, 40, 2200, 200, 220, 140, 2000)
SCALES = (512, 128, 16, 256, 64, 2048, 64, 64, 64, 2048)
BINS = (128, 45, 8, 128, 32, 512, 32, 32, 32, 512)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_source(path):
    # The plain file must contain exactly the benchmark rows. A partial gzip
    # file or a different subset cannot be used as a validated input.
    sha = digest(path)
    require(sha in (ARCHIVE_SHA256, PREFIX_SHA256), "unexpected Covertype source")
    return sha


def prepare(archive, folder):
    """Consume records in published order. Exclude the last (label) column."""
    opener = gzip.open if checked_source(archive) == ARCHIVE_SHA256 else open
    prefix = hashlib.sha256()
    vectors = folder / "terrain.f32"
    features = folder / "terrain.csv"
    with (opener(archive, "rb") as stream, vectors.open("xb") as binary,
          features.open("x", encoding="ascii", newline="") as table):
        table.write("id,features\n")
        for i in range(ROWS):
            raw = stream.readline()
            prefix.update(raw)
            row = list(map(int, raw.split(b",")))
            require(len(row) == 55 and sum(row[10:14]) == sum(row[14:54]) == 1,
                    f"bad terrain row {i}")
            binary.write(VECTOR.pack(*[(v - c) / s for v, c, s in
                                       zip(row[:10], CENTERS, SCALES, strict=True)]))
            values = [v // b for v, b in zip(row[:10], BINS, strict=True)]
            values += [row[10:14].index(1), row[14:54].index(1)]
            code = "|".join(f"f{j}_{v}" for j, v in enumerate(values))
            table.write(f"v{i},{code}\n")
    require(prefix.hexdigest() == PREFIX_SHA256, "unexpected source rows or order")
    return {"vector_sha256": digest(vectors), "feature_sha256": digest(features),
            "vector_bytes": vectors.stat().st_size, "feature_bytes": features.stat().st_size}


def anchors():
    return sorted({0, 1, TILE - 1, TILE, ROWS - 1, *range(0, ROWS, ROWS // 12)})


def references(folder, case):
    # Build the oracle after all child measurements. No reference matrix.
    if case == "cosine":
        rows = []
        with (folder / "terrain.f32").open("rb") as vectors:
            for _ in range(ROWS):
                row = VECTOR.unpack(vectors.read(VECTOR.size))
                norm = math.hypot(*row)
                rows.append(tuple(x / norm for x in row) if norm else (0.,) * 10)
        for u in anchors():
            a = rows[u]
            yield u, [sum(x*y for x, y in zip(a, b, strict=True)) for b in rows]
    else:
        with (folder / "terrain.csv").open(encoding="ascii") as stream:
            next(stream)
            rows = [frozenset(line.rstrip().split(",")[1].split("|")) for line in stream]
        require(all(len(row) == 12 for row in rows), "lost or repeated feature")
        for u in anchors():
            overlaps = (len(rows[u] & b) for b in rows)
            yield u, [shared / (24 - shared) for shared in overlaps]


def check_shape(sample, nodes, minimum, k):
    targets, weights = sample["targets"], sample["scores"]
    require(len(weights) == len(targets) <= k and sorted(set(targets)) == targets
            and all(type(t) is int and 0 <= t < nodes and t != sample["source"] for t in targets),
            "invalid sample targets")
    require(all(math.isfinite(w) and minimum <= w <= 1 for w in weights), "invalid score")


def check_row(case, sample, scores, minimum, k=K):
    check_shape(sample, len(scores), minimum, k)
    u = sample["source"]
    targets, weights = sample["targets"], sample["scores"]
    tol = 2e-6 if case == "cosine" else 1e-7
    error = max((abs(scores[t] - w) for t, w in zip(targets, weights, strict=True)), default=0.)
    require(error <= tol, f"bad {case} weight on row {u}")
    selected = set(targets)
    outside = max((v for j, v in enumerate(scores) if j != u and j not in selected), default=-1.)
    if len(targets) == k:
        require(min(scores[t] for t in targets) + 2 * tol >= outside, "omitted better neighbor")
    else:
        require(outside < minimum + tol, "incomplete row")
    if case == "jaccard":
        order = sorted((j for j, w in enumerate(scores) if j != u and w >= minimum),
                       key=lambda j: (-scores[j], j))
        require(sorted(order[:k]) == targets, "wrong Jaccard tie breaking")
    return error


def check_samples(folder, runs):
    for case in ("cosine", "jaccard"):
        measured = [r for r in runs if r["case"] == case]
        largest = [0.] * len(measured)
        for run in measured:
            require([s["source"] for s in run["samples"]] == anchors(), "missing sample")
        for i, (u, scores) in enumerate(references(folder, case)):
            require(len(scores) == ROWS, "missing reference targets")
            for j, run in enumerate(measured):
                sample = run["samples"][i]
                require(sample["source"] == u, "wrong sample source")
                error = check_row(case, sample, scores, run["threshold"])
                largest[j] = max(largest[j], error)
        for run, peak in zip(measured, largest, strict=True):
            # A fresh measurement records the error. Replays verify the stored
            # value, allowing for rounding in the local f64 reference reduction.
            recorded = run.setdefault("max_abs_error", peak)
            require(math.isclose(recorded, peak, abs_tol=1e-14), "incorrect recorded error")
            run["oracle_rows"] = len(run["samples"])


def validate(report):
    require(report["source"] == DOI and report["rows_sha256"] == PREFIX_SHA256
            and report["source_sha256"] in (ARCHIVE_SHA256, PREFIX_SHA256)
            and report["inputs"] == INPUT, "different data or transformation")
    require(report["threads"] == THREADS and report["implicit_limit_bytes"] == 0,
            "uncontrolled parallelism or materialization")
    require(report["cpu"] and report["platform"], "missing machine details")
    runs = report["runs"]
    require(tuple(r["case"] for r in runs) == CASES, "expected two counterbalanced rounds")
    seen = {}
    for r in runs:
        case = r["case"]
        plan = r["plan"]
        ntiles = (ROWS + TILE - 1) // TILE
        require(plan["kernel"] == "cpu_simd" and plan["cluster"] is None
                and plan["partition_workers"] == 1 and r["debug_assertions"] is False, "wrong kernel or profile")
        require(plan["num_nodes"] == r["verified_rows"] == ROWS and plan["tile_nodes"] == TILE
                and plan["top_k"] == K and plan["input_slots"] == 3, "incorrect build shape")
        require(plan["tiles"] == r["written_tiles"] == ntiles and r["checkpoint_hits"] == 0
                and r["full_materializations"] == 0, "unexpected materialization or reuse")
        require(0 < r["verified_edges"] <= ROWS*K, "impossible edge count")
        require(12 * ROWS + 8 + 8 * r["verified_edges"] > r["host_limit_bytes"],
                "full CSR fits within benchmark quota")
        require(0 < r["build_ms"] < math.inf and 0 <= r["preprocess_ms"] < math.inf
                and (r["peak_working_set_bytes"] or 0) > 0, "missing timing or working set")
        require(r["oracle_rows"] == len(anchors()) and 0 <= r["max_abs_error"]
                <= (2e-6 if case == "cosine" else 1e-7), "missing or invalid independent check")
        require(len(r["result_sha256"]) == 64 and len(bytes.fromhex(r["result_sha256"])) == 32,
                "invalid edge digest")
        require([s["source"] for s in r["samples"]] == anchors(), "missing sample")
        for sample in r["samples"]:
            check_shape(sample, ROWS, r["threshold"], K)
        signature = (r["result_sha256"], r["verified_edges"], r["samples"], plan, r["os"], r["arch"])
        require(seen.setdefault(case, signature) == signature, "nondeterministic result or plan")
        require(plan["index_bytes"] == plan["staged_input_bytes"] == plan["checkpoint_bytes"]
                == plan["checkpoint_estimate_bytes"] == 0, "unexpected staging or checkpoints")
        # Label buffers augment the host reservation after the writer/input maximum.
        labels = TILE * len("v100000\n") * 8 if case == "jaccard" else 0
        expected_metadata = (1 << 20) + (ntiles * 128 if case == "cosine" else 0)
        require(plan["writer_bytes"] == (8 << 20) + TILE * (48 * K + 32) + labels
                and plan["metadata_bytes"] == expected_metadata, "wrong writer or digest capacity")
        expected_host = (plan["heap_bytes"] + plan["tile_bytes"] + plan["metadata_bytes"]
                         + max(plan["input_bytes"] + labels, plan["writer_bytes"]) + plan["kernel_bytes"])
        require(r["host_limit_bytes"] == 32 << 20 and expected_host ==
                r["host_reserved_peak_bytes"] == plan["peak_host_bytes"]
                <= r["usable_host_bytes"] == (32 << 20) * 4 // 5, "invalid host peak")
        name_bytes = sum(len(f"v{i}\n") for i in range(ROWS)) if labels else 0
        disk = 16 * ROWS * K + 24 * ROWS + (64 << 10) + ntiles * (32 << 10) + 3 * name_bytes
        require(disk == r["scratch_reserved_peak_bytes"] == plan["output_estimate_bytes"]
                <= r["scratch_limit_bytes"] == 256 << 20, "invalid disk admission")
        require(plan["heap_bytes"] == r["heap_peak_bytes"] == TILE * (K * 8 + 4),
                "invalid Top-K capacity")
        require(plan["tile_bytes"] == TILE * (8*K + 12) + 8
                and TILE * 8 + 8 < r["output_peak_bytes"] <= TILE * (8*K + 8) + 8, "invalid CSR capacity")
        require(0 < r["input_peak_bytes"] <= plan["input_bytes"], "input capacity exceeds plan")
        require(r["output_peak_bytes"] >= (TILE + 1) * 8 + 8 * math.ceil(r["verified_edges"] / ntiles),
                "underreported CSR capacity")
        if case == "cosine":
            require(r["replayed_bytes"] == (ntiles + 1) * INPUT["vector_bytes"]
                    and r["vocabulary"] == 0
                    and struct.pack("<f", r["threshold"]) == struct.pack("<f", 0.8), "wrong vector replay")
            require(TILE * 41 * 2 <= r["input_peak_bytes"] <= TILE * 41 * 3
                    and r["kernel_peak_bytes"] == plan["kernel_bytes"] == 0, "bad cosine capacity")
        else:
            require(r["vocabulary"] == 157 and r["threshold"] == 0.5
                    and r["replayed_bytes"] == 0, "wrong exact Jaccard source")
            # At threshold 0.5 each unweighted 12-token row indexes exactly 7 tokens.
            block = TILE * (16 + 12 * 4) + 8
            index = (r["vocabulary"] + 1) * 8 + TILE * 7 * 4
            require(2 * block <= r["input_peak_bytes"] <= 3 * block
                    and index + TILE * 8 <= r["kernel_peak_bytes"] <= index + THREADS * TILE * 8
                    and r["kernel_peak_bytes"] <= plan["kernel_bytes"], "bad Jaccard capacity")


def summarize(folder, inputs, source_hash, cpu, runs):
    check_samples(folder, runs)
    report = {
        "source": DOI, "rows_sha256": PREFIX_SHA256, "inputs": inputs,
        "source_sha256": source_hash,
        "cpu": cpu, "platform": platform.platform(), "threads": THREADS,
        "implicit_limit_bytes": 0, "runs": runs,
    }
    validate(report)
    return report


def measure(binary, source, work, cpu):
    source_hash = checked_source(source)
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix="terrain-") as td:
        root = Path(td)
        inputs = prepare(source, root)
        require(inputs == INPUT, "unexpected vector or sparse encoding")
        env = dict(os.environ, RAYON_NUM_THREADS=str(THREADS),
                   TIDEGRAPH_ENGINE="cpu", TIDEGRAPH_MAX_MATERIALIZE_BYTES="0")
        runs = []
        for i, case in enumerate(CASES):
            with tempfile.TemporaryDirectory(dir=root) as job:
                proc = subprocess.run([str(binary.resolve()), case, str(root),
                                       str(Path(job) / "out"), str(ROWS)],
                                      stdout=subprocess.PIPE, check=True, env=env)
                run = json.loads(proc.stdout)
                require(run["case"] == case, "wrong case")
                print(f'Run {i+1}: {case}, {run["verified_edges"]} edges, '
                      f'{run["build_ms"]:.0f} ms', file=sys.stderr, flush=True)
                runs.append(run)
        return summarize(root, inputs, source_hash, cpu, runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--binary", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--source", type=Path, help="UCI covtype.data.gz or the exact 131089 uncompressed rows")
    parser.add_argument("--work", type=Path, default=Path("target"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu", default=platform.processor() or os.getenv("PROCESSOR_IDENTIFIER"))
    args = parser.parse_args()
    if args.verify:
        report = json.loads(args.verify.read_text(encoding="utf-8-sig"))
        validate(report)
        if args.source:
            with tempfile.TemporaryDirectory() as folder:
                require(prepare(args.source, Path(folder)) == INPUT, "unexpected transformation")
                check_samples(Path(folder), report["runs"])
                validate(report)
            print("Recomputed independent references from the verified Covertype rows")
        print("Verified two rounds of terrain KNN and exact Jaccard")
        return
    if not args.source or not args.cpu:
        parser.error("--binary requires --source and a CPU model")
    if args.output and args.output.exists():
        parser.error("refusing to overwrite an existing report")
    result = measure(args.binary, args.source, args.work.resolve(), args.cpu)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
