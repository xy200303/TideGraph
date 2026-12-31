"""Collect the long-form benchmark suites in a new, isolated directory.

Only the requested release binaries and their newly generated fixtures
are used. No paths under benchmarks/results are read from the checkout.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import tidegraph._native as native

ROOT = Path(__file__).resolve().parents[2]
STEPS = (
    "competitor_bench",
    "accuracy_eval",
    "robustness_eval",
    "rustworkx_head_to_head",
    "ergm_eval",
    "mount_transfer",
    "accuracy_eval.py",
    "competitor_bench.py",
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=STEPS, nargs="+")
    args = ap.parse_args()
    out = args.out.resolve()
    if not args.only:
        out.mkdir(parents=True, exist_ok=False)
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "crates",
            "Cargo.lock",
            "Cargo.toml",
            "sdks/python",
        ],
        cwd=ROOT,
        check=True,
    )
    result = out / "benchmarks/results"
    result.mkdir(parents=True, exist_ok=True)
    ledger = out / "manifest.json"
    env = dict(
        os.environ,
        TG_BENCH_WORKDIR=str(out),
        TG_BENCH_RESULTS=str(result),
        PYTHONUTF8="1",
        RAYON_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="8",
        OMP_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
    )
    env.pop("TIDEGRAPH_ENGINE", None)
    meta = {
        "revision": rev,
        "platform": platform.platform(),
        "native_sha256": sha(Path(native.__file__)),
        "threads": 8,
        "lock_sha256": sha(ROOT / "benchmarks/Cargo.lock"),
        "runs": {},
    }
    if ledger.exists():
        existing = json.loads(ledger.read_text(encoding="utf8"))
        for k in ("revision", "native_sha256", "lock_sha256"):
            if existing[k] != meta[k]:
                raise ValueError(f"Changed {k}. Use a new directory.")
        meta = existing
    failed = []
    for step in args.only or STEPS:
        script = step.endswith(".py")
        if script:
            source = ROOT / "benchmarks/suites" / step
            cmd = [sys.executable, "-u", str(source)]
        else:
            source = args.bin.resolve() / (step + (".exe" if os.name == "nt" else ""))
            cmd = [str(source)]
        if step.startswith("competitor_bench"):
            cmd.append("fixtures")
        if step in {"mount_transfer", "competitor_bench.py", "accuracy_eval.py"}:
            dependency = (
                "accuracy_eval" if step == "accuracy_eval.py" else "competitor_bench"
            )
            if meta["runs"].get(dependency, {}).get("exit") != 0:
                failed.append(step)
                continue
        if step in {"mount_transfer", "competitor_bench.py"}:
            for filename, expected in meta["inputs"].items():
                if sha(out / "fixtures" / filename) != expected:
                    raise ValueError(f"Changed fixture: {filename}")
        log = out / (step + ".log")
        if step in meta["runs"] and meta["runs"][step]["exit"] == 0:
            raise FileExistsError(step)
        print("Starting", step, flush=True)
        record = {
            "sha256": sha(source),
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        with log.open("wb") as f:
            process = subprocess.run(
                cmd, cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT
            )
        record["exit"] = process.returncode
        record["ended_utc"] = datetime.now(timezone.utc).isoformat()
        if step == "competitor_bench":
            meta["inputs"] = {
                p.name: sha(p)
                for p in sorted((out / "fixtures").iterdir())
                if p.suffix in {".csv", ".bin"}
            }
        if step == "rustworkx_head_to_head" and process.returncode == 0:
            rows = [
                json.loads(s)
                for s in log.read_text(encoding="utf8").splitlines()
                if s.startswith("{")
            ]
            (result / "native.json").write_text(
                json.dumps(rows, indent=2) + "\n", encoding="utf8"
            )
        meta["runs"][step] = record
        ledger.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
        if process.returncode:
            print("Failed", step, process.returncode, flush=True)
            failed.append(step)
        else:
            print("Completed", step, flush=True)
    if failed:
        raise SystemExit("Failed suites: " + ", ".join(failed))


if __name__ == "__main__":
    main()
