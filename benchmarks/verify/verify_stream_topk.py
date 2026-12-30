"""Collect or independently check the local streaming Top-K cases."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import subprocess

ARCHIVE_CASES = ("scores", "cosine", "jaccard")
CASES = (*ARCHIVE_CASES, "rule_bucket")
MIB = 1 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_sample(record):
    name = record["case"]
    require(name in CASES and record["debug_assertions"] is False, "unknown or debug build")
    scored = name == "scores"
    rule = name == "rule_bucket"
    large = scored or rule
    nodes, block = (1_000_000, 8192) if large else (8193, 512)
    k = 32
    edges = nodes * k
    count = (nodes + block - 1) // block
    plan = record["plan"]
    require((plan["num_nodes"], plan["tile_nodes"], plan["top_k"]) == (nodes, block, k),
            "wrong input dimensions")
    require(plan["tiles"] == record["tiles"] == count, "wrong partition count")
    require(record["verified_edges"] == edges and record["largest_tile_edges"] == k * block,
            "wrong output size")
    require(record["full_csr_bytes"] == nodes * 12 + 8 + edges * 8, "incorrect CSR size")
    require(plan["heap_bytes"] == block * (8 * k + 4), "incorrect heap capacity")
    require(plan["tile_bytes"] == block * (8 * k + 12) + 8, "incorrect tile capacity")
    require(plan["input_slots"] == (0 if large else 3), "in-flight capacity differs")
    require(plan["checkpoint_bytes"] == plan["checkpoint_estimate_bytes"] == 0,
            "checkpoints were not requested")
    label_bytes = 0
    label_block = 0
    if name == "jaccard":
        lengths = [len(f"v{i}\n") for i in range(nodes)]
        label_bytes = sum(lengths)
        label_block = max(sum(lengths[i:i+block]) for i in range(0, nodes, block))
    output = 16 * edges + 24 * nodes + 65536 + 32768 * count + 3 * label_bytes
    require(record["scratch_limit_bytes"] == 600 * MIB
            and output == plan["output_estimate_bytes"] == record["peak_scratch_reserved_bytes"]
            and output <= record["scratch_limit_bytes"], "wrong scratch quota")
    writer = 8 * MIB + block * (48 * k + 32) + 8 * label_block
    require(plan["writer_bytes"] == writer, "wrong writer capacity")
    metadata = MIB + (count * 128 if name == "cosine" else 0)
    require(plan["metadata_bytes"] == metadata, "wrong digest capacity")
    if large:
        require(plan["input_bytes"] == 0, "borrowed inputs need no input tile")
        if rule:
            require(plan["kernel"] in ("cpu_simd:rule_rows_cpu_rayon", "cpu_simd:rule_rows_cpu_rayon/v1"), "unexpected rule kernel")
            require(record["compiled_expressions"] == 1, "rule recompiled inside a tile loop")
            require(4 * nodes < plan["kernel_bytes"] < 4 * nodes + MIB, "unexpected rule index")
            require(record["input_candidates"] is None, "rule cannot use pre-scored input")
        else:
            require(plan["kernel"] == "scored_top_k_cpu", "unexpected candidate reducer")
            require(record["input_candidates"] == nodes * (k + 4), "wrong candidate count")
        require(record["full_size_array_allocations"] == 0, "full array allocation")
        require(record["largest_allocation_bytes"] < edges * 4, "unbounded allocation")
    else:
        require(plan["kernel"] == "cpu_simd", "unexpected comparison kernel")
        if name == "cosine":
            require(plan["input_bytes"] == 3 * block * (128 * 4 + 1), "wrong vector capacity")
        else:
            require(plan["kernel_bytes"] > 0 and plan["input_bytes"] > 0, "missing index or input")
    if name not in {"jaccard", "rule_bucket"}:
        require(plan["kernel_bytes"] == 0, "unexpected index")
    peak = (plan["heap_bytes"] + plan["tile_bytes"] + metadata + plan["kernel_bytes"]
            + max(plan["input_bytes"], writer))
    require(plan["peak_host_bytes"] == peak, "wrong planned host memory")
    require((record["limit_bytes"], record["watermark_pct"]) == (128 * MIB, 80),
            "test budget changed")
    usable = 128 * MIB * 80 // 100
    require(record["usable_bytes"] == usable, "watermark mismatch")
    require(0 < record["peak_reserved_bytes"] == plan["peak_host_bytes"] <= usable,
            "reservation exceeded the watermark")
    require(0 < record["largest_allocation_bytes"] <= record["peak_live_heap_bytes"] <= usable,
            "heap limit exceeded")
    rss = record["peak_rss_bytes"]
    if record["os"] in {"windows", "linux"}:
        require(isinstance(rss, int) and 0 < rss <= record["limit_bytes"], "RSS missing or too high")
    require(math.isfinite(record["build_ms"]) and record["build_ms"] > 0, "missing runtime")


def verify(report):
    require(report["format"] in (1, 2) and report["rayon_threads"] == 4, "unsupported sample format")
    cases = ARCHIVE_CASES if report["format"] == 1 else CASES
    require(len(bytes.fromhex(report["executable_sha256"])) == 32, "missing executable digest")
    require(len(report["runs"]) == 2, "two runs required")
    reference = {}
    for run, order in zip(report["runs"], (cases, cases[::-1]), strict=True):
        require(tuple(item["case"] for item in run) == order, "incomplete or reordered cases")
        for sample in run:
            verify_sample(sample)
            identity = (sample["os"], sample["arch"], sample["plan"])
            require(reference.setdefault(sample["case"], identity) == identity,
                    "environment or plan changed between runs")


def collect(binary):
    digest = sha256(binary.read_bytes()).hexdigest()
    env = dict(os.environ, RAYON_NUM_THREADS="4", TIDEGRAPH_MAX_MATERIALIZE_BYTES="0")
    report = {
        "format": 2, "executable_sha256": digest, "rayon_threads": 4,
        "system": platform.platform(), "cpu": platform.processor(),
        "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(), "runs": [],
    }
    for order in (CASES, CASES[::-1]):
        run = []
        for case in order:
            raw = subprocess.check_output([str(binary.resolve()), case], env=env, timeout=600)
            sample = json.loads(raw)
            verify_sample(sample)
            run.append(sample)
        report["runs"].append(run)
    require(digest == sha256(binary.read_bytes()).hexdigest(), "binary changed during collection")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--binary", type=Path, help="collect into a new file")
    args = parser.parse_args()
    if args.binary:
        if args.sample.exists():
            parser.error("choose a new sample path")
        payload = collect(args.binary)
        verify(payload)
        with args.sample.open("x", encoding="utf-8") as dest:
            json.dump(payload, dest, indent=2)
            dest.write("\n")
    else:
        payload = json.loads(args.sample.read_text(encoding="utf-8"))
        verify(payload)
    print("Verified 2 runs of " + ", ".join(item["case"] for item in payload["runs"][0]))
