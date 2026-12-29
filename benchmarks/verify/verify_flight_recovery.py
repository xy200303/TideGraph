"""Verify the isolated two-worker recovery fixture without importing TideGraph."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

NODES, TILE, K = 129, 16, 4
TILES = (NODES + TILE - 1) // TILE
EDGES = (NODES - 1) * K


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_counters(counters):
    require(all(type(val) is int and val >= 0 for val in counters.values()), "invalid counter")


def verify_report(report):
    """A saved report by itself cannot verify the files or physical hosts."""
    require(report["transport"] in {"external", "loopback"}, "unknown transport")
    for key, expected in {"nodes": NODES, "tile_nodes": TILE, "tiles": TILES,
                          "top_k": K, "edges": EDGES, "last_worker_exit": 41,
                          "pre_publish_controller_exit": 42}.items():
        require(report[key] == expected, f"unexpected {key}")
    require(len(report["phases"]) == 3, "expected three runs")
    # Task counters only include acknowledged partitions. One rank dies
    # before reporting any work in phase one.
    for entry, (name, committed, hits, tasks) in zip(
        report["phases"],
        [("tile", 8, 0, 5), ("manifest", 9, 8, 1), ("finish", 9, 9, 0)],
        strict=True,
    ):
        controller = entry["controller"]
        payload = controller["payload"]
        check_counters(payload)
        check_counters(controller["transport"])
        require(payload["task_bytes"] > 0, "missing task bytes")
        require(controller["phase"] == name, "wrong recovery order")
        require(entry["committed"] == committed, "wrong commit count")
        require(entry["published"] is (name == "finish"), "incorrect publication boundary")
        require(payload["anchor_tasks"] == tasks and payload["checkpoint_hits"] == hits,
                "unexpected work after restart")
        require(payload["result_bytes"] == payload["result_pages"] == 0, "edge payload returned")
        require(payload["partition_receipts"] == (1 if name == "tile" else 2),
                "unaccounted partition")
        require(payload["candidate_pages"] == 2 and payload["dictionary_pages"] == 0,
                "unexpected vector installation")
        require(controller["cleanup_failures"] == int(name == "tile"), "cleanup mismatch")
        wire = controller["transport"]
        require(wire["messages_sent"] > 0 and wire["tx_bytes"] > payload["installed_bytes"] > 0
                and wire["rx_bytes"] > payload["receipt_bytes"] > 0, "invalid byte counters")


def framed(data):
    return len(data).to_bytes(8, "little") + data


def verify_commits(root):
    """Recompute the generation checksum using the two committed Arrow files."""
    seen = set()
    owners = []
    for lock in root.glob("*/writer.lock"):
        partition = lock.parent
        own = set()
        for file in partition.glob("tile-*.json"):
            record = load(file)
            i = record["index"]
            require(type(i) is int and 0 <= i < TILES and i not in seen, "duplicate or unknown tile")
            rows = min(TILE, NODES - i * TILE)
            require(file.name == f"tile-{i}.json" and record["format"] == 1, "wrong commit file")
            require(record["generation"] == 0 and record["start_node"] == i * TILE
                    and record["rows"] == rows and record["edges"] == K * (rows - int(i == 0)),
                    "wrong source range")
            require(partition.name == "tg-" + record["job"], "wrong checkpoint owner")
            digest = sha256(framed(b"tg/row-tile/v1") + framed(record["job"].encode()))
            for field in ["generation", "index", "start_node", "rows", "edges"]:
                digest.update(record[field].to_bytes(8, "little"))
            for name, size in zip(["tile.indptr.arrow", "tile.edges.arrow"],
                                  record["lengths_bytes"], strict=True):
                blob = (partition / f"tile-{i}-0" / name).read_bytes()
                require(len(blob) == size, "wrong Arrow length")
                digest.update(framed(blob))
            require(digest.hexdigest() == record["digest"], "wrong Arrow generation checksum")
            seen.add(i)
            own.add(i)
        generations = {entry.name for entry in partition.glob("tile-*") if entry.is_dir()}
        require(generations == {f"tile-{i}-0" for i in own}, "unexpected extra generation")
        owners.append(sorted(own))
    require(sorted(owners) == [list(range(5)), list(range(5, TILES))], "partition ownership")


def verify_graph(root):
    import pyarrow.parquet as pq

    manifest = (root / "tidegraph.graph.yml").read_text(encoding="utf8").splitlines()
    for key, value in {"vertex_num": NODES, "edge_num": EDGES, "chunk_nodes": TILE,
                       "num_chunks": TILES, "directed": "true", "self_loops": 0,
                       "logical_edges": EDGES, "max_degree": K}.items():
        require([s for s in manifest if s.startswith(key + ":")] == [f"{key}: {value}"],
                f"wrong manifest field {key}")
    csr = root / "edge" / "node_sim_node" / "ordered_by_source"
    for subdir in ["offset", "adj_list"]:
        files = {p.name for p in (csr / subdir).glob("*.parquet")}
        require(files == {f"chunk{i}.parquet" for i in range(TILES)}, "wrong chunk set")
    for i in range(TILES):
        chunk = f"chunk{i}.parquet"
        ptr = pq.read_table(str(csr / "offset" / chunk), columns=["offset"])
        adj = pq.read_table(str(csr / "adj_list" / chunk),
                            columns=["destination", "weight", "weight_q8"])
        expected = []
        indptr = [0]
        for u in range(i * TILE, min(NODES, (i + 1) * TILE)):
            if u:
                expected.extend([v for v in range(1, NODES) if v != u][:K])
            indptr.append(len(expected))
        require(ptr.column("offset").to_pylist() == indptr, f"wrong row lengths in {chunk}")
        for key, values in {"destination": expected, "weight": [1.] * len(expected),
                            "weight_q8": [255] * len(expected)}.items():
            require(adj.column(key).to_pylist() == values, f"wrong {key} in {chunk}")


def verify_directory(root, require_external=False):
    report = load(root / "evidence.json")
    verify_report(report)
    if require_external:
        require(report["transport"] == "external", "loopback is insufficient")
    require(not (root / "failed").exists(), "failed supervisor")
    for entry in report["phases"]:
        control = entry["controller"]
        phase = root / control["phase"]
        require(load(phase / "controller.json") == control, "changed controller record")
        require((phase / "stop").is_dir(), "missing stop marker")
        for rank in range(2):
            require((phase / f"ready-{rank}").is_dir(), "missing startup marker")
            require((phase / f"bind-{rank}").read_text(encoding="utf8") == report["transport"],
                    "worker address class differs from report")
            require((phase / f"worker-{rank}-exited").is_dir(), "missing terminal status")
        crashed = control["phase"] == "tile"
        if crashed:
            require(not (phase / "worker-1.json").exists(), "last worker did not crash")
        workers = [load(phase / f"worker-{rank}.json") for rank in range(1 if crashed else 2)]
        for worker in workers:
            check_counters(worker)
            require(min(worker["rx_bytes"], worker["tx_bytes"], worker["messages_sent"]) > 0,
                    "missing worker traffic")
        for tx, rx in [("tx_bytes", "rx_bytes"), ("rx_bytes", "tx_bytes"),
                       ("messages_sent", "messages_sent")]:
            observed = sum(w[rx] for w in workers)
            total = control["transport"][tx]
            # Before the crash only the surviving worker can report counters.
            require(observed < total if crashed else observed == total, f"wrong {tx}")
    verify_commits(root / "output")
    verify_graph(root / "output" / "graph")
    return report["transport"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="test directory or archived JSON counters")
    parser.add_argument("--require-external", action="store_true",
                        help="reject local runs and summaries, verify host placement separately")
    args = parser.parse_args()
    if args.path.is_dir():
        mode = verify_directory(args.path, args.require_external)
        print(f"{mode}: verified three runs, nine Arrow commits and 512 GraphAr edges")
    else:
        require(not args.require_external, "external checks require the complete test directory")
        verify_report(load(args.path))
        print("Verified counters only. Files and host placement were not checked.")


if __name__ == "__main__":
    main()
