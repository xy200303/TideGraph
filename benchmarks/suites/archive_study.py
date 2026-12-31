"""Freeze one complete set of fresh benchmark results. No fallback to earlier runs."""

import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "performance": "latest_benchmark_results",
    "accuracy": "latest_accuracy_results",
    "robustness": "latest_robustness_results",
    "ergm": "latest_ergm_results",
    "native": "native",
    "mount": "mount",
}
STEPS = {
    "competitor_bench",
    "accuracy_eval",
    "robustness_eval",
    "rustworkx_head_to_head",
    "ergm_eval",
    "mount_transfer",
    "accuracy_eval.py",
    "competitor_bench.py",
}


def encoded(value):
    return (
        json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    ).encode()


def archive(run, parity, dest):
    def read(file):
        return json.loads(file.read_text(encoding="utf8"))

    manifest = read(run / "manifest.json")
    if set(manifest["runs"]) != STEPS or any(
        r["exit"] for r in manifest["runs"].values()
    ):
        raise ValueError("Incomplete suites")
    results = run / "benchmarks/results"
    reports = {key: read(results / (name + ".json")) for key, name in FILES.items()}
    if (
        reports["performance"]["environment"]["native_sha256"]
        != manifest["native_sha256"]
    ):
        raise ValueError("Unexpected Python extension")
    if read(run / "fixtures/rust_results.json") != reports["performance"]["rust"]:
        raise ValueError("Mismatched native results")
    if len(reports["mount"]) != 30:
        raise ValueError("Missing paired measurements")
    evidence = parity.read_bytes()
    log = evidence.decode("utf-16" if evidence.startswith(b"\xff\xfe") else "utf-8")
    names = re.findall(r"^test (\S+) \.\.\. ok\s*$", log, re.M)
    if (
        log.count("test result: ok.") != 2
        or len(set(names)) != 28
        or sum(name.startswith("ergm") for name in names) != 17
        or sum(name.startswith("rustworkx::") for name in names) != 11
    ):
        raise ValueError("Expected all ERGM and rustworkx parity cases")
    reports["parity"] = {"tests_passed": names}
    payloads = {key + ".json": encoded(value) for key, value in reports.items()}
    manifest["digests"] = {
        k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()
    }
    with (results / "_acc_workspace/rust_accuracy_outputs.json").open("rb") as f:
        manifest["accuracy_input_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    payloads["manifest.json"] = encoded(manifest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        (dest / name).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--parity", required=True, type=Path)
    parser.add_argument(
        "--dest", type=Path, default=ROOT / "docs/benchmarks/0.6.0/study"
    )
    args = parser.parse_args()
    archive(args.run, args.parity, args.dest)
