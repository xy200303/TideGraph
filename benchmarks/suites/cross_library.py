"""Cross-library CPU calls on identical simple graphs. Check every materialized answer."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import json
import os
import platform
import random
import statistics
import subprocess

import igraph as ig
import networkit as nk
import networkx as nx
import numpy as np
import rustworkx as rx
import scipy
from scipy.sparse import csgraph, csr_matrix
import tidegraph as tg

N = 10_000
SEED = 643
WARMUPS = 2
ROUNDS = 11
LIBS = ("TG", "NetworKit", "igraph", "rustworkx", "SciPy", "NetworkX")


def inputs(kind):
    """Same order and size, with a disconnected cycle and 500 pendant vertices."""
    rng = random.Random(SEED)
    if kind == "hubs":
        base = nx.barabasi_albert_graph(9400, 4, seed=SEED)
        while base.number_of_edges() < 37600:
            base.add_edge(*rng.sample(range(9400), 2))
    else:
        base = nx.watts_strogatz_graph(9400, 8, 0.08, seed=SEED)
    assert nx.is_connected(base)
    base.add_edges_from((v, rng.randrange(9400)) for v in range(9400, 9900))
    nx.add_cycle(base, range(9900, N))
    edges = []
    for u, v in base.edges():
        if rng.randrange(2):
            u, v = v, u
        edges.append((u, v, rng.randint(1, 20)))
    return edges


def prepare(edges, directed):
    graph = tg.import_edges(edges, directed=directed, num_nodes=N)
    net = nk.Graph(N, weighted=True, directed=directed)
    for u, v, w in edges:
        net.addEdge(u, v, w)
    igraph = ig.Graph(n=N, edges=[(u, v) for u, v, _ in edges], directed=directed)
    igraph.es["weight"] = [w for _, _, w in edges]
    rust = (rx.PyDiGraph if directed else rx.PyGraph)(multigraph=False)
    rust.add_nodes_from(range(N))
    rust.add_edges_from(edges)
    u, v, w = np.asarray(edges).T
    csr = csr_matrix((w.astype(float), (u, v)), shape=(N, N))
    if not directed:
        csr = csr + csr.T
    ref = nx.DiGraph() if directed else nx.Graph()
    ref.add_nodes_from(range(N))
    ref.add_weighted_edges_from(edges)
    assert (
        net.numberOfEdges()
        == igraph.ecount()
        == rust.num_edges()
        == ref.number_of_edges()
        == len(edges)
    )
    assert graph.num_edges == csr.nnz == len(edges) * (1 if directed else 2)
    return graph, net, igraph, rust, csr, ref


def tasks(edges):
    d, nd, idg, rd, ad, xd = prepare(edges, True)
    u, nu, iu, ru, au, xu = prepare(edges, False)
    src = 17
    return xu, {
        "BFS": (
            lambda: d.bfs(src, engine="cpu"),
            lambda: nk.distance.BFS(nd, src, storePaths=False).run().getDistances(),
            lambda: idg.distances(source=src, mode="out")[0],
            None,
            None,
            lambda: dict(nx.single_source_shortest_path_length(xd, src)),
        ),
        "SSSP": (
            lambda: d.sssp(src, engine="cpu"),
            lambda: (
                nk.distance.Dijkstra(nd, src, storePaths=False).run().getDistances()
            ),
            lambda: idg.distances(source=src, mode="out", weights="weight")[0],
            lambda: rx.digraph_dijkstra_shortest_path_lengths(rd, src, float),
            lambda: csgraph.dijkstra(ad, indices=src, directed=True),
            lambda: nx.single_source_dijkstra_path_length(xd, src),
        ),
        "WCC": (
            lambda: d.wcc(engine="cpu"),
            lambda: (
                nk.components.WeaklyConnectedComponents(nd)
                .run()
                .getPartition()
                .getVector()
            ),
            lambda: idg.connected_components(mode="weak").membership,
            lambda: rx.weakly_connected_components(rd),
            lambda: csgraph.connected_components(ad, directed=True, connection="weak")[
                1
            ],
            lambda: list(nx.weakly_connected_components(xd)),
        ),
        "SCC": (
            lambda: d.scc(engine="cpu"),
            lambda: (
                nk.components.StronglyConnectedComponents(nd)
                .run()
                .getPartition()
                .getVector()
            ),
            lambda: idg.connected_components(mode="strong").membership,
            lambda: rx.strongly_connected_components(rd),
            lambda: csgraph.connected_components(
                ad, directed=True, connection="strong"
            )[1],
            lambda: list(nx.strongly_connected_components(xd)),
        ),
        "K-core": (
            lambda: u.k_core(engine="cpu"),
            lambda: nk.centrality.CoreDecomposition(nu).run().scores(),
            lambda: iu.coreness(),
            lambda: rx.graph_core_number(ru),
            None,
            lambda: nx.core_number(xu),
        ),
        "Triangles": (
            lambda: u.triangles(engine="cpu").per_node_triangles,
            None,
            lambda: np.bincount(
                np.asarray(iu.list_triangles(), dtype=int).ravel(), minlength=N
            ),
            None,
            None,
            lambda: nx.triangles(xu),
        ),
        "Cuts": (
            lambda: u.articulation_points(engine="cpu"),
            None,
            lambda: iu.articulation_points(),
            lambda: rx.articulation_points(ru),
            None,
            lambda: list(nx.articulation_points(xu)),
        ),
        "Bridges": (
            lambda: u.bridges(engine="cpu"),
            None,
            lambda: [iu.es[i].tuple for i in iu.bridges()],
            lambda: rx.bridges(ru),
            None,
            lambda: list(nx.bridges(xu)),
        ),
        "MSF": (
            lambda: u.mst(algorithm="kruskal", engine="cpu"),
            None,
            lambda: iu.spanning_tree(weights="weight", return_tree=False),
            lambda: list(rx.minimum_spanning_edges(ru, weight_fn=float)),
            lambda: csgraph.minimum_spanning_tree(au),
            lambda: list(
                nx.minimum_spanning_edges(xu, algorithm="kruskal", data=False)
            ),
        ),
    }


def checkable(name, lib, result, graph, edges):
    if name in {"BFS", "SSSP"}:
        if lib in {"rustworkx", "NetworkX"}:
            arr = np.full(N, np.inf)
            arr[17] = 0
            for k, v in result.items():
                arr[k] = v
        else:
            arr = np.array(result, dtype=float)
            arr[arr >= 2**32 - 1] = np.inf
        assert len(arr) == N
        return arr.tolist()
    if name in {"WCC", "SCC"}:
        if lib in {"rustworkx", "NetworkX"}:
            return sorted(sorted(c) for c in result)
        groups = {}
        for i, v in enumerate(result):
            groups.setdefault(int(v), []).append(i)
        return sorted(groups.values())
    if name == "K-core":
        return [result[i] for i in range(N)]
    if name == "Triangles":
        return [result[i] for i in range(N)]
    if name == "Cuts":
        return sorted(result)
    if name == "Bridges":
        return sorted(tuple(sorted(pair)) for pair in result)
    if lib == "igraph":
        result = [edges[i] for i in result]
    if lib == "SciPy":
        mat = result.tocoo()
        result = zip(mat.row, mat.col, mat.data)
    forest = nx.utils.UnionFind(range(N))
    count = cost = 0
    for u, v, *weight in result:
        assert forest[u] != forest[v]
        forest.union(u, v)
        original = graph[u][v]["weight"]
        assert not weight or weight[0] == original
        count += 1
        cost += original
    assert count == N - 2
    return [count, cost]


def run(kind):
    edges = inputs(kind)
    graph, operations = tasks(edges)
    data = {
        "edge_sha256": sha256(np.asarray(edges, dtype="<u4").tobytes()).hexdigest(),
        "edges": len(edges),
        "tasks": {},
    }
    rng = random.Random(SEED)
    for name, funcs in operations.items():
        impl = {lib: fn for lib, fn in zip(LIBS, funcs, strict=True) if fn}
        ref = checkable(name, "NetworkX", impl["NetworkX"](), graph, edges)
        samples = {lib: [] for lib in impl}
        orders = []
        for i in range(-WARMUPS, ROUNDS):
            order = list(impl)
            rng.shuffle(order)
            if i >= 0:
                orders.append(order)
            for lib in order:
                fn = impl[lib]
                start = perf_counter_ns()
                answer = fn()
                ms = (perf_counter_ns() - start) / 1e6
                actual = checkable(name, lib, answer, graph, edges)
                if actual != ref:
                    raise ValueError(
                        (
                            kind,
                            name,
                            lib,
                            len(actual),
                            len(ref),
                            next(((a, b) for a, b in zip(actual, ref) if a != b), None),
                        )
                    )
                del actual, answer
                if i >= 0:
                    samples[lib].append(ms)
        summary = {
            "BFS": lambda: sum(np.isfinite(ref).tolist()),
            "SSSP": lambda: sum(np.isfinite(ref).tolist()),
            "K-core": lambda: max(ref),
            "Triangles": lambda: sum(ref) // 3,
            "MSF": lambda: ref[1],
        }.get(name, lambda: len(ref))()
        data["tasks"][name] = {
            "ms": samples,
            "orders": orders,
            "reference_summary": summary,
            "reference_sha256": sha256(repr(ref).encode()).hexdigest(),
        }
        print(
            kind,
            name,
            summary,
            *(f"{k}={statistics.median(v):.3f}" for k, v in samples.items()),
            flush=True,
        )
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    env = {
        k: os.environ[k]
        for k in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "RAYON_NUM_THREADS",
            "OMP_NUM_THREADS",
        )
    }
    if set(env.values()) != {"1"} or nk.getMaxNumberOfThreads() != 1:
        raise ValueError("Use one thread per runtime")
    data = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "native_sha256": sha256(Path(tg._native.__file__).read_bytes()).hexdigest(),
        "script_sha256": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "platform": platform.platform(),
        "threads": env,
        "python": platform.python_version(),
        "libraries": {
            module.__name__: module.__version__
            for module in (tg, nk, ig, rx, scipy, nx, np)
        },
        "nodes": N,
        "seed": SEED,
        "warmups": WARMUPS,
        "rounds": ROUNDS,
        "graphs": {name: run(name) for name in ("hubs", "ring")},
    }
    with args.out.open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
