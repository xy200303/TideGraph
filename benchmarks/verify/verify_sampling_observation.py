"""Recompute the two sampling reports and validate the isolated allocation run."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stats(values):
    times = sorted(values)
    require(times and all(type(t) is int and t > 0 for t in times), "invalid duration")
    return {
        "samples": len(times),
        "p50_ns": median(times),
        "p95_ns": times[math.ceil(0.95 * len(times)) - 1],
    }


def verify(report, fixed):
    for field in ["nodes", "profile", "python", "native_sha256", "cpu"]:
        require(report[field] and report[field] == fixed[field], f"mismatched {field}")
    require(len(bytes.fromhex(report["native_sha256"])) == 32, "missing library digest")
    event = fixed["events"]
    require(event["first_excluded"] is True, "cold event included")
    for key, value in stats(event["elapsed_ns"]).items():
        require(event[key] == value, f"event {key}")

    pairs = report["pairs"]
    runs = report["runs"]
    warm = report["warm_per_process"]
    edges = report["nodes"] - 1
    require(edges > 0 and edges == report["edges"], "invalid star")
    require(pairs > 0 and warm > 0 and len(runs) == 2 * pairs, "incomplete runs")
    arms = ["off", "report"]
    diffs = []
    for i in range(pairs):
        pair = runs[i * 2 : i * 2 + 2]
        require(
            [r["arm"] for r in pair] == (arms[::-1] if i % 2 else arms), "arm order"
        )
        by_arm = {r["arm"]: median(r["warm_ns"]) for r in pair}
        diffs.append(100 * (by_arm["report"] / by_arm["off"] - 1))
    for arm in arms:
        group = [r for r in runs if r["arm"] == arm]
        for row in group:
            require(len(row["warm_ns"]) == warm, "incomplete warm sample")
            require(
                row["events"] == (1 + warm if arm == "report" else 0), "event count"
            )
            require(row["payload_bytes"] == edges * 28 + 32, "batch shape")
            require(row["peak_rss_bytes"] > row["payload_bytes"], "process peak")
        result = {"peak_rss_bytes": max(r["peak_rss_bytes"] for r in group)}
        for phase, values in [
            ("cold", [r["cold_ns"] for r in group]),
            ("warm", [v for r in group for v in r["warm_ns"]]),
        ]:
            result[phase] = stats(values)
            result[phase]["edges_per_sec"] = round(
                len(values) * edges * 1e9 / sum(values)
            )
        require(result == report["summary"][arm], f"{arm} summary")
    for phase in ["cold", "warm"]:
        off, on = (report["summary"][a][phase]["p50_ns"] for a in arms)
        require(report["p50_delta_pct"][phase] == round(100 * (on / off - 1), 2), phase)
    return {
        "profile": report["profile"],
        "paired_warm_pct": [
            round(v, 2) for v in [min(diffs), median(diffs), max(diffs)]
        ],
        "slower_pairs": sum(v > 0 for v in diffs),
    }


def verify_allocations(record):
    runs = record["runs"]
    degrees = [r["incoming_edges"] for r in runs]
    require(degrees == [64, 1024, 4095, 16384, 65536], "incomplete degree sweep")
    require(record["nodes"] == max(degrees) + 1, "vertex count")
    for row in runs:
        require(row["payload_bytes"] == row["incoming_edges"] * 28 + 32, "output size")
        # Binding an in-memory graph can borrow all arrays without allocating.
        require(row["bind_calls"] >= 0 and row["first_sample_calls"] > 0, "bad counter")
        require(len(row["warm_sample_calls"]) == 10, "repeat count")
    calls = [count for row in runs for count in row["warm_sample_calls"]]
    require(
        min(calls) > 0 and max(calls) - min(calls) < min(degrees), "allocation growth"
    )
    return {"min_calls": min(calls), "max_calls": max(calls)}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("--allocations", type=Path)
    args = parser.parse_args()
    print(verify(read(args.report), read(args.fixed)))
    if args.allocations:
        print(verify_allocations(read(args.allocations)))
