"""Check the archived Rust component samples, or collect a new isolated run."""
import argparse
import csv
import io
import math
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parents[1] / "docs" / "benchmarks" / "samples" / "rust_components"
METHODS = ("dist", "bool_new", "bool_reuse", "u64_reuse", "fixed", "roaring")
CASES = [(n, n // d) for n in (262_144, 8_388_608) for d in (1024, 8, 2)]


def collect(dest):
    # A new directory keeps reruns from changing the archived observations.
    dest.mkdir(parents=True, exist_ok=False)
    for name, count in (("frontier", 3), ("rayon_jobs", 1)):
        for i in range(1, count + 1):
            env = os.environ.copy()
            filename = f"samples-{i}.csv"
            if name == "rayon_jobs":
                env["RAYON_NUM_THREADS"] = "8"
                filename = "jobs.csv"
            with (dest / filename).open("xb") as output:
                subprocess.run(
                    ["cargo", "run", "--quiet", "--locked", "--release"],
                    cwd=ROOT / name, env=env, stdout=output, check=True,
                )


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def summarize(path):
    cases = defaultdict(dict)
    hits = {}
    for run in range(1, 4):
        for row in records(path / f"samples-{run}.csv"):
            method = row.pop("method")
            v = {key: int(value) for key, value in row.items()}
            case = v["nodes"], v["active"]
            sample = run, v["sample"]
            group = cases[case, method]
            if not (
                case in CASES and method in METHODS and 1 <= v["sample"] <= 15
                and sample not in group and v["rows"] == 131_072 and v["degree"] == 8
                and 0 <= v["hits"] <= v["rows"]
                and hits.setdefault(case, v["hits"]) == v["hits"]
                and min(v["prep_ns"], v["scan_ns"]) >= 0
                and v["total_ns"] == v["prep_ns"] + v["scan_ns"]
            ):
                raise ValueError(f"Invalid measurement {case}, {method}, {sample}")
            group[sample] = v
    result = io.StringIO()
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow([
        "nodes", "active", "method", "samples", "hits", "p50_ms", "p95_ms",
        "prep_p50_ms", "scan_p50_ms", "run1_p50_ms", "run2_p50_ms", "run3_p50_ms",
    ])
    for case in CASES:
        for method in METHODS:
            group = cases[case, method]
            if len(group) != 45:
                raise ValueError(f"Missing measurements for {case}, {method}")
            times = sorted(v["total_ns"] for v in group.values())
            metrics = [
                median(times), times[math.ceil(len(times) * .95) - 1],
                median(v["prep_ns"] for v in group.values()),
                median(v["scan_ns"] for v in group.values()),
                *(median(v["total_ns"] for (r, _), v in group.items() if r == run)
                  for run in (1, 2, 3)),
            ]
            writer.writerow([*case, method, len(times), hits[case],
                             *[f"{x / 1e6:.6f}" for x in metrics]])
    jobs = []
    for i, row in enumerate(records(path / "jobs.csv"), start=1):
        if int(row["sample"]) != i or int(row["items"]) != 262_144 or int(row["init_calls"]) < 1:
            raise ValueError(f"Invalid Rayon measurement {i}")
        jobs.append(int(row["init_calls"]))
    if len(jobs) != 20:
        raise ValueError("Expected 20 Rayon measurements")
    return result.getvalue(), (min(jobs), median(jobs), max(jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, metavar="NEW_DIRECTORY",
                        help="Compile and measure in a fresh output directory")
    args = parser.parse_args()
    archives = {ARCHIVE: (64, 473.5, 1355), ARCHIVE / "repeat": (419, 1208.5, 1860)}
    if args.run:
        collect(args.run)
    for path in [args.run] if args.run else archives:
        summary, jobs = summarize(path)
        dest = path / "summary.csv"
        if args.run:
            dest.write_text(summary, encoding="utf-8")
        elif dest.read_text(encoding="utf-8-sig") != summary or jobs != archives[path]:
            raise ValueError(f"Measurements disagree with the archived summary in {path}")
        print(f"1,620 membership samples, 36 cases. Summary: {dest}")
        print("20 Rayon runs. Initializations (min, median, max):", *jobs)


if __name__ == "__main__":
    main()
