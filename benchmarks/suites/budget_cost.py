"""Run or verify the admission benchmark without importing a TG binding."""

import argparse
import json
import math
import platform
import subprocess
from pathlib import Path

ITERATIONS = dict(
    Control=20_000,
    Probe=1000,
    Reserve=20_000,
    Measured=1000,
    Separate=2048,
    Grouped=2048,
)


def verify(report: dict) -> None:
    if not all(
        isinstance(report.get(k), str) and report[k].strip()
        for k in ("platform", "cpu", "rustc")
    ):
        raise ValueError("missing measurement environment")
    rounds = report["rounds"]
    if len(rounds) != 2:
        raise ValueError("expected two independent runs")
    expected = {(op, 1, True) for op in ITERATIONS}
    expected.update(
        (op, 4, shared)
        for op in ("Reserve", "Measured", "Separate", "Grouped")
        for shared in (True, False)
    )
    for run in rounds:
        if (
            run["debug_assertions"] is not False
            or run["samples"] != 31
            or run["warmup"] != 3
            or run["request_bytes"] != 4096
            or run["group_slots"] != 16
            or type(run["logical_cpus"]) is not int
            or run["logical_cpus"] < 1
            or not run["arch"]
            or not run["os"]
            or any(run[k] != rounds[0][k] for k in ("os", "arch", "logical_cpus"))
        ):
            raise ValueError("incompatible run settings")
        missing = expected.copy()
        for result in run["results"]:
            op = result["operation"]
            key = op, result["threads"], result["shared"]
            if (
                type(key[1]) is not int
                or type(key[2]) is not bool
                or key not in missing
                or result["ops_per_thread"] != ITERATIONS[op]
            ):
                raise ValueError(f"invalid comparison {key}")
            missing.remove(key)
            values = result["samples_ns_per_op"]
            if len(values) != 31 or any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                for v in values
            ):
                raise ValueError(f"invalid timing samples {key}")
            ordered = sorted(values)
            for field, rank in (("median_ns_per_op", 16), ("p95_ns_per_op", 30)):
                if result[field] != ordered[rank - 1]:
                    raise ValueError(f"incorrect {field} for {key}")
        if missing:
            raise ValueError(f"missing comparisons {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--run", type=Path, help="run the compiled release example twice"
    )
    parser.add_argument("--cpu", default=platform.processor())
    args = parser.parse_args()
    if args.run:
        if args.path.exists():
            parser.error("refusing to overwrite an existing report")
        report = {
            "platform": platform.platform(),
            "cpu": args.cpu,
            "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
            "rounds": [
                json.loads(subprocess.check_output([str(args.run.resolve())]))
                for _ in range(2)
            ],
        }
        verify(report)
        with args.path.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    else:
        report = json.loads(args.path.read_text(encoding="utf-8"))
        verify(report)
    for run in report["rounds"]:
        print(
            {
                r["operation"]: round(r["median_ns_per_op"], 2)
                for r in run["results"]
                if r["shared"] and r["threads"] == 4
            }
        )


if __name__ == "__main__":
    main()
