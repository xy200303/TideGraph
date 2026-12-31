"""One Windows process per (input, implementation), with OS high-water marks."""

import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import numpy as np
import psutil

PROC = psutil.Process()


def io():
    p = PROC.io_counters()
    h = psutil.disk_io_counters()
    return np.array(
        [p.read_bytes, p.write_bytes, h.read_bytes, h.write_bytes], dtype=np.int64
    )


def memory():
    m = PROC.memory_info()
    return dict(
        rss=m.rss, peak_rss=m.peak_wset, private=m.private, peak_commit=m.peak_pagefile
    )


def read_input(path):
    ptr = np.fromfile(path / "indptr", dtype="<i4")
    idx = np.fromfile(path / "indices", dtype="<i4")
    w = np.empty(idx.size, np.float32)
    for i in range(0, len(ptr) - 1, 50000):
        sub = ptr[i : i + 50001]
        src = np.repeat(np.arange(i, i + len(sub) - 1, dtype=np.int32), np.diff(sub))
        sl = slice(sub[0], sub[-1])
        w[sl] = 1 + ((idx[sl] ^ src) & 7)
    return ptr, idx, w


def ops(lib, path, src, n, m):
    if lib.startswith("TG"):
        import tidegraph as tg

        if lib == "TG-lazy":
            g = tg.import_ipc(str(path / "topology"), mode="lazy", chunk_nodes=16384)
        else:
            p, x, w = read_input(path)
            g = tg.import_csr(n, memoryview(p), memoryview(x), memoryview(w))
        if g.num_edges != m or g.num_nodes != n:
            raise ValueError("TG shape")
        engine = "wgpu" if lib == "TG-GPU" else "cpu"
        return {
            "BFS": lambda: g.bfs(src, engine=engine),
            "SSSP": lambda: g.sssp(src, delta=2.0, engine=engine),
            "WCC": lambda: g.wcc(engine=engine),
            "SCC": lambda: g.scc(engine=engine),
        }
    if lib == "SciPy-map":
        p = np.memmap(path / "indptr", dtype="<i4", mode="r")
        x = np.memmap(path / "indices", dtype="<i4", mode="r")
        w = np.memmap(path / "weights", dtype="<f4", mode="r")
    else:
        p, x, w = read_input(path)
    if lib in ("SciPy", "SciPy-map"):
        from scipy.sparse import csr_matrix, csgraph

        g = csr_matrix((w, x, p), shape=(n, n))
        if g.nnz != m:
            raise ValueError("CSR shape")
        return {
            "BFS": lambda: csgraph.dijkstra(g, indices=src, unweighted=True),
            "SSSP": lambda: csgraph.dijkstra(g, indices=src),
            "WCC": lambda: csgraph.connected_components(g, connection="weak")[1],
            "SCC": lambda: csgraph.connected_components(g, connection="strong")[1],
        }
    row = np.repeat(np.arange(n, dtype=np.int32), np.diff(p))
    if lib == "rustworkx":
        import rustworkx as rx

        # The canonical CSR is already simple. Avoid an extra edge lookup on every insert.
        g = rx.PyDiGraph(node_count_hint=n, edge_count_hint=m, multigraph=True)
        g.add_nodes_from([None] * n)
        for start in range(0, m, 250000):
            part = slice(start, start + 250000)
            g.add_edges_from(
                zip(
                    row[part].tolist(),
                    x[part].tolist(),
                    w[part].astype(np.int8).tolist(),
                )
            )
        if g.num_nodes() != n or g.num_edges() != m:
            raise ValueError("rustworkx shape")

        def hops():
            distances = np.full(n, 2**32 - 1, np.uint32)
            for depth, layer in enumerate(rx.digraph_bfs_layers(g, [src])):
                distances[layer] = depth
            return distances

        return {
            "BFS": hops,
            "SSSP": lambda: rx.digraph_dijkstra_shortest_path_lengths(g, src, float),
            "WCC": lambda: rx.weakly_connected_components(g),
            "SCC": lambda: rx.strongly_connected_components(g),
        }
    if lib == "NetworKit":
        import networkit as nk

        if nk.getMaxNumberOfThreads() != 1:
            raise ValueError("OpenMP threads")
        g = nk.graph.GraphFromCoo((w, (row, x)), n=n, weighted=True, directed=True)
        if g.numberOfEdges() != m:
            raise ValueError("NetworKit shape")
        return {
            "BFS": lambda: (
                nk.distance.BFS(g, src, storePaths=False).run().getDistances()
            ),
            "SSSP": lambda: (
                nk.distance.Dijkstra(g, src, storePaths=False).run().getDistances()
            ),
            "WCC": lambda: (
                nk.components.WeaklyConnectedComponents(g)
                .run()
                .getPartition()
                .getVector()
            ),
            "SCC": lambda: (
                nk.components.StronglyConnectedComponents(g)
                .run()
                .getPartition()
                .getVector()
            ),
        }
    if lib != "igraph":
        raise ValueError(lib)
    import igraph as ig

    # Bound imports on the 100M case. No graph mutation during timed queries.
    if m > 10_000_000:
        g = ig.Graph(n=n, directed=True)
        for start in range(0, m, 10_000_000):
            part = slice(start, start + 10_000_000)
            edges = np.empty((len(x[part]), 2), dtype=np.int64)
            edges[:, 0] = row[part]
            edges[:, 1] = x[part]
            g.add_edges(memoryview(edges))
        del row, p, x
    else:
        edges = np.empty((m, 2), dtype=np.int64)
        edges[:, 0] = row
        edges[:, 1] = x
        del row, p, x
        g = ig.Graph(n=n, edges=edges, directed=True)
    if g.ecount() != m:
        raise ValueError("igraph shape")
    del edges
    g.es["weight"] = w.astype(np.int8).tolist()
    return {
        "BFS": lambda: g.distances(source=src, mode="out")[0],
        "SSSP": lambda: g.distances(source=src, weights="weight", mode="out")[0],
        "WCC": lambda: g.connected_components(mode="weak").membership,
        "SCC": lambda: g.connected_components(mode="strong").membership,
    }


def normalize(name, result, n):
    if len(result) != n:
        raise ValueError("Incomplete vector")
    if name in ("WCC", "SCC"):
        labels = np.asarray(result, dtype="<i4")
        if labels.min() < 0 or labels.max() >= n:
            raise ValueError("label")
        mins = np.full(n, n, np.int32)
        np.minimum.at(mins, labels, np.arange(n, dtype=np.int32))
        v = mins[labels]
        summary = int((mins < n).sum())
    else:
        a = np.array(result, dtype=np.float64)
        if np.isnan(a).any() or (a < 0).any():
            raise ValueError("invalid distance")
        a[a >= 4294967295] = -1
        v = a.astype("<i4")
        if not np.array_equal(v, a):
            raise ValueError("expected integral path cost")
        summary = int((v != -1).sum())
    return {"sha256": sha256(v).hexdigest(), "count": summary, "max": int(v.max())}


def main():
    path = Path(sys.argv[1])
    lib = sys.argv[2]
    meta = json.loads((path / "input.json").read_text())
    n, m = meta["nodes"], meta["arcs"]
    module = __import__(
        {
            "SciPy-map": "scipy",
            "SciPy": "scipy",
            "igraph": "igraph",
            "rustworkx": "rustworkx",
            "NetworKit": "networkit",
        }.get(lib, "tidegraph")
    )
    if lib in ("SciPy", "SciPy-map"):
        from scipy.sparse import csgraph

        _ = csgraph.dijkstra
    info = {"lib": lib, "input": meta, "version": module.__version__, "tasks": {}}
    if lib.startswith("TG"):
        info["native_sha256"] = sha256(
            Path(module._native.__file__).read_bytes()
        ).hexdigest()
    if "weights" in sys.argv:
        _, _, w = read_input(path)
        w.tofile(path / "weights")
        return
    if "export" in sys.argv:
        p, x, w = read_input(path)
        g = module.import_csr(n, memoryview(p), memoryview(x), memoryview(w))
        module.export_ipc(g, str(path / "topology"))
        return
    gc.collect()
    info["base"] = memory()
    startio = io()
    start = perf_counter_ns()
    calls = ops(lib, path, meta["source"], n, m)
    info["load_ms"] = (perf_counter_ns() - start) / 1e6
    info["load_io"] = (io() - startio).tolist()
    gc.collect()
    info["ready"] = memory()
    if lib == "TG-lazy":
        info["ipc_bytes"] = sum(
            f.stat().st_size for f in path.glob("topology*") if f.is_file()
        )
    print(
        lib,
        meta["name"],
        "ready",
        round(info["load_ms"]),
        info["ready"]["peak_rss"] // 1048576,
        flush=True,
    )
    for name, fn in calls.items():
        if lib in ("TG-lazy", "SciPy-map") and name in ("SSSP", "SCC"):
            continue
        if lib == "TG-GPU" and name == "SCC":
            continue
        measures = []
        first = None
        for i in range(4):
            before = io()
            t = perf_counter_ns()
            answer = fn()
            elapsed = (perf_counter_ns() - t) / 1e6
            snap = memory()
            delta = (io() - before).tolist()
            # Native distance maps omit the source and unreachable vertices.
            if lib == "rustworkx" and name == "SSSP":
                dense = np.full(n, np.inf)
                dense[meta["source"]] = 0
                for node, cost in answer.items():
                    dense[node] = cost
                answer = dense
                del dense
            if lib == "rustworkx" and name in ("WCC", "SCC"):
                dense = np.full(n, -1, np.int32)
                for label, part in enumerate(answer):
                    dense[list(part)] = label
                answer = dense
                del dense
            check = normalize(name, answer, n)
            del answer
            if i and check != first:
                raise ValueError("nonrepeatable answer")
            first = check
            measures.append({"ms": elapsed, "io": delta, **snap})
        info["tasks"][name] = {
            "check": first,
            "warmup": measures[0],
            "samples": measures[1:],
        }
        print(name, [round(v["ms"], 2) for v in measures], first["count"], flush=True)
    info["end"] = memory()
    Path(sys.argv[3]).write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
