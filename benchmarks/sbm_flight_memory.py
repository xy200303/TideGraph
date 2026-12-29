"""Measure both processes for a fixed Flight SBM workload, including SDK output."""

import argparse
from array import array
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time

from import_watermark import ROOT

NODES = (1 << 18) + 1
ODD_NEIGHBORS = len(range(1, NODES, 8))
EDGES = ODD_NEIGHBORS + 1
GROUPS = (2, 183, 512)
CASES = [(groups, mode) for groups in GROUPS for mode in ("collect", "batches")]
TOKEN = "local-benchmark-only"


def usage(pid):
    import psutil

    info = psutil.Process(pid).memory_info()
    if sys.platform == "win32":
        peak = info.peak_wset
    elif sys.platform == "linux":
        status = Path(f"/proc/{pid}/status").read_text()
        peak = (
            int(
                next(x for x in status.splitlines() if x.startswith("VmHWM:")).split()[
                    1
                ]
            )
            * 1024
        )
    else:
        raise RuntimeError("requires Windows or Linux high-water counters")
    return {"rss_bytes": info.rss, "peak_bytes": peak}


def traffic(endpoint):
    # A new server runs one snapshot + fit only. Exclude the graph upload,
    # HTTP metrics reads and worker traffic from the SBM counters.
    conn = http.client.HTTPConnection(endpoint.removeprefix("grpc://"), timeout=5)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("metrics endpoint unavailable")
        values = {}
        for line in response.read().decode().splitlines():
            if line.startswith("tidegraph_sbm_"):
                key, value = line.split()
                values[key.removeprefix("tidegraph_sbm_").removesuffix("_total")] = int(
                    value
                )
        return values
    finally:
        conn.close()


def put_graph(endpoint):
    import pyarrow as pa
    import pyarrow.flight as flight

    # 0 connects to 1, 9, ... and to the final even ID. Intermediate IDs
    # with no incident edges must still be represented by the service.
    dst = [*range(1, NODES, 8), NODES - 1]
    batch = pa.record_batch(
        [pa.array([0] * EDGES, pa.uint32()), pa.array(dst, pa.uint32())],
        names=["src", "dst"],
    )
    desc = flight.FlightDescriptor.for_command(b'{"name":"hub","directed":false}')
    opts = flight.FlightCallOptions(
        timeout=30, headers=[(b"authorization", b"Bearer " + TOKEN.encode())]
    )
    with flight.connect(endpoint) as client:
        writer, reader = client.do_put(desc, batch.schema, opts)
        writer.write_batch(batch)
        writer.done_writing()
        if reader.read() is None:
            raise ValueError("missing mount receipt")
        writer.close()


def expected_pairs(sizes):
    for right, size in enumerate(sizes):
        for left in range(right + 1):
            dyads = size * (size - 1) // 2 if left == right else size * sizes[left]
            observed = (
                (1 if right == 0 else ODD_NEIGHBORS) if left == 0 and right <= 1 else 0
            )
            yield (left, right, dyads, observed, observed / dyads if dyads else None)


def measure(endpoint, server_pid, groups, mode):
    sys.path.insert(0, str(ROOT / "sdks/python/src"))
    import pyarrow
    import tidegraph as tg

    put_graph(endpoint)
    labels = array("I", (i % 2 for i in range(NODES)))
    with tg.RemoteClient(endpoint, token=TOKEN) as client:

        def counters():
            return {"client": usage(os.getpid()), "server": usage(server_pid)}

        before = counters()
        start = time.perf_counter_ns()
        snapshot = client.sbm_snapshot("hub")
        snapshot_ns = time.perf_counter_ns() - start
        bound = counters()
        start = time.perf_counter_ns()
        sizes = [NODES // 2 + 1, NODES // 2] + [0] * (groups - 2)
        reference = expected_pairs(sizes)
        checked = pages = 0

        def check(row):
            nonlocal checked
            if row != next(reference, None):
                raise ValueError(f"incorrect group pair {checked}")
            checked += 1

        def consume(batch):
            nonlocal pages
            pages += 1
            if not 0 < batch.num_rows <= 16_384:
                raise ValueError("invalid page size")
            for row in zip(
                *(col.to_pylist() for col in batch.columns[:5]), strict=True
            ):
                check(row)

        if mode == "collect":
            result = client.sbm_fit(snapshot, labels, groups, engine="cpu")
            for pair in result.pairs:
                check(
                    (
                        pair.left,
                        pair.right,
                        pair.possible_dyads,
                        pair.observed_edges,
                        pair.probability,
                    )
                )
                if pair.reason != (None if pair.possible_dyads else "no_dyads"):
                    raise ValueError("wrong null reason")
        else:
            result = client.sbm_fit_batches(
                snapshot, labels, groups, consume, engine="cpu"
            )
        fit_ns = time.perf_counter_ns() - start
        after = counters()
        if (
            result.group_sizes != sizes
            or result.observed_edges != EDGES
            or result.possible_dyads != NODES * (NODES - 1) // 2
            or next(reference, None) is not None
        ):
            raise ValueError("incomplete fit")
        return {
            "groups": groups,
            "mode": mode,
            "pages": pages,
            "snapshot_id": snapshot.snapshot_id,
            "pyarrow": pyarrow.__version__,
            "checked_pairs": checked,
            "snapshot_ns": snapshot_ns,
            "fit_ns": fit_ns,
            "execution": result.execution,
            "traffic": traffic(endpoint),
            "before": before,
            "bound": bound,
            "after": after,
        }


def one(daemon, groups, mode):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = sock.getsockname()
    target = f"127.0.0.1:{addr[1]}"
    with tempfile.TemporaryDirectory(prefix="tg-sbm-rss-") as tmp:
        cmd = [
            daemon,
            "--listen",
            target,
            "--token",
            TOKEN,
            "--engine",
            "cpu",
            "--cache-dir",
            str(Path(tmp) / "spaces"),
            "--meta-db",
            str(Path(tmp) / "meta.redb"),
        ]
        with subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc:
            try:
                deadline = time.monotonic() + 10
                while True:
                    try:
                        with socket.create_connection(addr, timeout=0.25):
                            break
                    except OSError:
                        if proc.poll() is not None or time.monotonic() >= deadline:
                            raise
                        time.sleep(0.05)
                return measure("grpc://" + target, proc.pid, groups, mode)
            finally:
                proc.terminate()


def verify(report):
    runs = report["runs"]
    if (report["nodes"], report["logical_edges"], report["rayon_threads"]) != (
        NODES,
        EDGES,
        2,
    ):
        raise ValueError("invalid workload")
    if [(row["groups"], row["mode"]) for row in runs] != [*CASES, *reversed(CASES)]:
        raise ValueError("missing forward/reverse cases")
    for row in runs:
        groups = row["groups"]
        if row["mode"] == "collect" and row["pages"] != 0:
            raise ValueError("unexpected callback")
        if (
            row["mode"] == "batches"
            and not 0 < row["pages"] <= row["checked_pairs"] <= row["pages"] * 16_384
        ):
            raise ValueError("invalid page count")
        counters = row["traffic"]
        # At least one ticket, one schema and ceil(N/65536) label messages.
        # Responses include the snapshot schema and row, plus schema and pair pages.
        if (
            counters["rx_bytes"] <= 8 * NODES
            or counters["tx_bytes"] <= 40 * row["checked_pairs"]
            or counters["messages_received"] < 2 + (NODES + 65535) // 65536
            or counters["messages_sent"] < 3 + (row["checked_pairs"] + 16383) // 16384
        ):
            raise ValueError("incomplete Flight counters")
        execution = row["execution"]
        plan = execution["plan"]
        if (
            len(bytes.fromhex(row["snapshot_id"])) != 32
            or row["snapshot_id"] != runs[0]["snapshot_id"]
            or row["pyarrow"] != runs[0]["pyarrow"]
            or row["checked_pairs"] != groups * (groups + 1) // 2
            or plan["nodes"] != NODES
            or plan["groups"] != groups
            or plan["logical_edges"] != EDGES
            or plan["kernel"] != "sbm_analytic_cpu"
            or plan["method"] != "analytic_mle"
            or plan["memory_watermark_pct"] != 80
            or execution["chunks_read"] != 0
            or plan["peak_bytes"] != plan["workspace_bytes"] + plan["output_bytes"]
            or plan["window_bytes"] != 0
            or row["snapshot_ns"] <= 0
            or not 0 < execution["solve_us"] * 1000 <= row["fit_ns"]
        ):
            raise ValueError("inconsistent graph, result or plan")
        for process in ("server", "client"):
            previous = 0
            for phase in ("before", "bound", "after"):
                info = row[phase][process]
                peak = info["peak_bytes"]
                if not 0 < info["rss_bytes"] <= peak or peak < previous:
                    raise ValueError(f"incorrect {process} peak")
                previous = peak
    return len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument(
        "--child", type=int, choices=range(len(CASES)), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.verify:
        count = verify(json.loads(args.verify.read_text(encoding="utf-8")))
        print(f"verified {count} independent client/server runs")
        return
    if not args.daemon:
        parser.error("--daemon is required for measurements")
    if args.child is not None:
        print(
            json.dumps(one(args.daemon.resolve(), *CASES[args.child]), allow_nan=False)
        )
        return
    with args.daemon.open("rb") as f:
        fingerprint = hashlib.sha256()
        for page in iter(lambda: f.read(1024 * 1024), b""):
            fingerprint.update(page)
    runs = []
    indexes = range(len(CASES))
    for case in (*indexes, *reversed(indexes)):
        cmd = [
            sys.executable,
            __file__,
            "--daemon",
            str(args.daemon),
            "--child",
            str(case),
        ]
        runs.append(
            json.loads(
                subprocess.check_output(
                    cmd, env=dict(os.environ, RAYON_NUM_THREADS="2")
                )
            )
        )
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "daemon_sha256": fingerprint.hexdigest(),
        "nodes": NODES,
        "logical_edges": EDGES,
        "rayon_threads": 2,
        "runs": runs,
    }
    verify(report)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
