"""Rebuild identical CPU probes and compare rotated, isolated Windows processes."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess as sp
import tempfile
import zipfile

import psutil

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "benchmarks/examples/workspace_compare.rs"
VERSIONS = ("v0.5.7", "e5a37ab", "candidate")
CASES = ("bfs", "sparse", "sssp", "scc")


def build(folder: Path, version: str) -> None:
    """The driver is outside the historical source snapshots."""
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        src = ROOT
        if version != "candidate":
            src = Path(temp)
            archive = src / "src.zip"
            sp.run(
                ["git", "archive", "--format=zip", "-o", archive, version],
                cwd=ROOT,
                check=True,
            )
            with zipfile.ZipFile(archive) as z:
                z.extractall(src)
        target = folder / "build"
        sp.run(
            [
                "cargo",
                "build",
                "--manifest-path",
                src / "Cargo.toml",
                "-p",
                "tidegraph",
                "--release",
                "--locked",
                "-j",
                "5",
                "--target-dir",
                target,
            ],
            cwd=src,
            check=True,
        )
        release = target / "release"
        sp.run(
            [
                "rustc",
                "--edition",
                "2024",
                "-C",
                "opt-level=3",
                "-C",
                "codegen-units=1",
                "-C",
                "lto=thin",
                "-C",
                "strip=symbols",
                *([] if version == "v0.5.7" else ["--cfg", "tg_usage"]),
                "--extern",
                f"tidegraph={release / 'libtidegraph.rlib'}",
                "-L",
                f"dependency={release / 'deps'}",
                DRIVER,
                "-o",
                folder / f"{version}-probe.exe",
            ],
            cwd=ROOT,
            check=True,
        )


def reference(sparse: bool) -> int:
    # BFS is also an independent reference for unit-weight SSSP.
    n = 65536
    distances = [2**32 - 1] * n
    distances[0] = 0
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for step in [1, 23, 1031, 8191]:
            v = (u + step) % (64 if sparse else n)
            if distances[v] == 2**32 - 1:
                distances[v] = distances[u] + 1
                queue.append(v)
    value = 0
    for d in distances:
        value = (31 * value + d) % 2**64
    return value


def measure(exe: Path, case: str, expected: int) -> dict:
    env = dict(os.environ, RAYON_NUM_THREADS="2", TIDEGRAPH_ENGINE="cpu")
    with sp.Popen([exe, case], env=env, text=True, stdin=sp.PIPE, stdout=sp.PIPE) as p:
        try:
            rows = [list(map(int, p.stdout.readline().split())) for _ in range(34)]
            if not all(len(r) == 3 and r[1] == expected and r[0] > 0 for r in rows):
                raise ValueError(f"{exe.name} {case} failed reference validation")
            peak = psutil.Process(p.pid).memory_info().peak_wset
            p.communicate("\n", timeout=10)
            if p.returncode:
                raise RuntimeError(f"{exe.name} failed with {p.returncode}")
        finally:
            if p.poll() is None:
                p.kill()
    return {
        "ns": [r[0] for r in rows[3:]],
        "peak_wset_bytes": peak,
        "tg_host_peak_bytes": max(r[2] for r in rows) or None,
    }


def summarize(runs: list[dict]) -> dict:
    times = sorted(t for run in runs for t in run["ns"])
    return {
        "p50_ns": statistics.median(times),
        "p95_ns": times[math.ceil(len(times) * 0.95) - 1],
        "peak_wset_bytes": max(r["peak_wset_bytes"] for r in runs),
        "tg_host_peak_bytes": max((r["tg_host_peak_bytes"] or 0) for r in runs) or None,
        "runs": runs,
    }


def paired(runs: list[dict], baseline: list[dict]) -> dict:
    """Each process contributes one median, paired within its round."""
    changes = sorted(
        100 * (statistics.median(r["ns"]) / statistics.median(b["ns"]) - 1)
        for r, b in zip(runs, baseline, strict=True)
    )
    # Two-sided, distribution-free interval for independent round medians.
    n = len(changes)
    trim = 0
    tail = 0
    # Each tail must have probability <= 0.025 (1/40).
    while 40 * (tail + math.comb(n, trim)) <= 2**n:
        tail += math.comb(n, trim)
        trim += 1
    return {
        "median_pct": statistics.median(changes),
        "interval_95_pct": [changes[trim - 1], changes[-trim]] if trim else None,
        "faster_rounds": sum(x < 0 for x in changes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--reuse", type=Path, help="directory of three previously built probes"
    )
    parser.add_argument(
        "--before",
        type=Path,
        help="extra probe saved immediately before kernel changes",
    )
    parser.add_argument(
        "--runs", type=int, default=9, help="processes per version and case"
    )
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument(
        "--affinity", nargs="+", type=int, help="logical CPUs inherited by each probe"
    )
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("duplicate case")
    if args.runs < 1:
        parser.error("--runs must be positive")
    if os.name != "nt":
        parser.error("peak working set measurement requires Windows")
    with tempfile.TemporaryDirectory() as temp:
        folder = args.reuse.resolve() if args.reuse else Path(temp)
        if not args.reuse:
            for version in VERSIONS:
                build(folder, version)
        if args.affinity:
            psutil.Process().cpu_affinity(args.affinity)
        probes = {v: folder / f"{v}-probe.exe" for v in VERSIONS}
        if args.before:
            probes["before"] = args.before.resolve()
        versions = tuple(probes)
        expected = {"bfs": reference(False), "sparse": reference(True), "scc": 1}
        expected["sssp"] = expected["bfs"]
        results = {case: {v: [] for v in versions} for case in args.cases}
        for run in range(args.runs):
            block, i = divmod(run, len(versions))
            order = versions[i:] + versions[:i]
            if block % 2:
                order = order[::-1]
            for case in args.cases:
                for v in order:
                    results[case][v].append(measure(probes[v], case, expected[case]))
        comparisons = {}
        for case, runs in results.items():
            comparisons[case] = {
                f"{v}_vs_{base}": paired(runs[v], runs[base])
                for v in ("candidate", "before")
                if v in runs
                for base in versions
                if base != v and base != "candidate"
            }
            for v in versions:
                data = summarize(results[case][v])
                results[case][v] = data
                print(
                    case,
                    v,
                    data["p50_ns"],
                    data["p95_ns"],
                    data["peak_wset_bytes"],
                    data["tg_host_peak_bytes"],
                )
        report = {
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "threads": 2,
            "affinity": args.affinity,
            "rustc": sp.check_output(["rustc", "-V"], text=True).strip(),
            "versions": {
                v: sp.check_output(
                    ["git", "rev-parse", v + "^{commit}"], cwd=ROOT, text=True
                ).strip()
                for v in VERSIONS[:-1]
            },
            "executable_sha256": {
                v: hashlib.sha256(path.read_bytes()).hexdigest()
                for v, path in probes.items()
            },
            "runs_per_case": args.runs,
            "paired": comparisons,
            "warmup": 3,
            "samples_per_run": 31,
            "expected": expected,
            "results": results,
        }
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
