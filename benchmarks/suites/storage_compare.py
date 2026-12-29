"""Compare two storage_probe binaries on identical files, or verify a saved run."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

CASES = (
    ("plain", "causal"),
    ("ar", "causal"),
    ("plain", "forward"),
    ("ar", "forward"),
    ("plain", "reverse"),
    ("timed", "causal"),
)


def expected(source, case):
    # Independent three-hop reference on the cycle u -> (u + 4099) % 262144.
    if case == "reverse":
        return [[0, 4099, 258045], [[0, 4099, 1, None], [258045, 0, 1, None]]]
    edges = [
        [u, u + 4099, 1, u + 1 if source == "timed" else None] for u in (0, 4099, 8198)
    ]
    return [[0, 4099, 8198, 12297], edges]


def measure(exe, root, env, source, case):
    import psutil

    with subprocess.Popen(
        [exe, root, source, case],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        if proc.stdout.readline().strip() != "ready":
            raise RuntimeError(proc.stderr.read())
        handle = psutil.Process(proc.pid)
        before = handle.memory_info()
        proc.stdin.write("go\n")
        proc.stdin.flush()
        rows = []
        for _ in range(34):
            line = proc.stdout.readline()
            if not line:
                return {"ok": False, "error": proc.stderr.read().strip()}
            rows.append(json.loads(line))
        after = handle.memory_info()
        _, stderr = proc.communicate("done\n", timeout=10)
        if proc.returncode:
            raise RuntimeError(stderr)
    output = rows[0][1:]
    if any(r[1:] != output for r in rows):
        raise RuntimeError("non-deterministic nodes or edges")
    ok = output == expected(source, case)
    return dict(
        ok=ok,
        output=output,
        mount_rss_bytes=before.rss,
        mount_peak_bytes=before.peak_wset,
        peak_bytes=after.peak_wset,
        samples_ns=[r[0] for r in rows[3:]] if ok else [],
    )


def collect(baseline, candidate):
    if os.name != "nt":
        raise SystemExit("Live capture requires the Windows peak working set counter.")
    env = {**os.environ, "TIDEGRAPH_ENGINE": "cpu", "RAYON_NUM_THREADS": "2"}
    env.pop("TIDEGRAPH_MAX_MATERIALIZE_BYTES", None)
    versions = [("baseline", baseline), ("candidate", candidate)]
    runs = []
    with tempfile.TemporaryDirectory(prefix="tg-storage-") as root:
        # Both readers accept the new layout. The new reader rejects unmarked 0.5.7 files.
        subprocess.run([candidate, root, ".", "write"], env=env, check=True)
        for repeat in (1, 2):
            for source, case in CASES:
                for version, exe in versions:
                    row = measure(exe, root, env, source, case)
                    runs.append(
                        dict(
                            repeat=repeat,
                            source=source,
                            case=case,
                            version=version,
                            **row,
                        )
                    )
            versions.reverse()
    return runs


def summarize(runs):
    pending = {
        (repeat, source, case, version)
        for repeat in (1, 2)
        for source, case in CASES
        for version in ("baseline", "candidate")
    }
    for row in runs:
        key = tuple(row[k] for k in ("repeat", "source", "case", "version"))
        if key not in pending:
            raise ValueError(f"unknown or duplicate case {key}")
        pending.remove(key)
        _, source, case, version = key
        # Only the two demonstrated v0.5.7 failures are valid negative controls.
        if version == "baseline" and (case == "reverse" or source == "timed"):
            if row["ok"] or row.get("samples_ns"):
                raise ValueError(f"unexpected baseline success or timing {key}")
            if case == "reverse" and row.get("output") != [
                [0, 4099],
                [[0, 4099, 1, None]],
            ]:
                raise ValueError(f"unexpected reverse result {key}")
            if source == "timed" and "requires edge timestamps" not in row.get(
                "error", ""
            ):
                raise ValueError(f"unexpected timestamp error {key}")
            print(*key, "known incorrect result, excluded")
            continue
        if not row["ok"] or row.get("output") != expected(source, case):
            raise ValueError(f"wrong output {key}: {row}")
        ns = sorted(row["samples_ns"])
        if len(ns) != 31 or any(type(v) is not int or v <= 0 for v in ns):
            raise ValueError(f"invalid samples {key}")
        if (
            not 0
            < row["mount_rss_bytes"]
            <= row["mount_peak_bytes"]
            <= row["peak_bytes"]
        ):
            raise ValueError(f"invalid working set {key}")
        print(
            *key,
            f"p50 {ns[15] / 1e6:.4f} ms, p95 {ns[29] / 1e6:.4f} ms, "
            f"peak {row['peak_bytes'] / 2**20:.2f} MiB",
        )
    if pending:
        raise ValueError(f"missing cases {pending}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument(
        "--capture", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE")
    )
    args = parser.parse_args()
    if args.capture:
        if args.samples.exists():
            parser.error("choose a new output file")
        runs = collect(*(p.resolve(strict=True) for p in args.capture))
        with args.samples.open("x", encoding="utf8") as dest:
            json.dump(runs, dest, indent=2)
            dest.write("\n")
    else:
        runs = json.loads(args.samples.read_text(encoding="utf8"))
    summarize(runs)
