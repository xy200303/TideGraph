"""Undirected measures on the two smaller empirical graphs. Untimed output checks."""

import json
from pathlib import Path
from time import perf_counter_ns
import random
import sys
import hashlib
import igraph as ig
import networkit as nk
import networkx as nx
import numpy as np
import rustworkx as rx
import scipy.sparse as sp
from scipy.sparse import csgraph
import tidegraph as tg


def reference_rank(a):
    n = a.shape[0]
    p = a.sum(axis=1).A1
    m = a.T @ sp.diags(1 / np.maximum(p, 1))
    x = np.ones(n) / n
    for _ in range(1000):
        y = 0.85 * (m @ x) + (0.15 + 0.85 * x[p == 0].sum()) / n
        if np.abs(y - x).sum() < 1e-13:
            return y
        x = y
    raise ValueError("No reference fixed point")


def run(path):
    info = json.loads((path / "input.json").read_text())
    n = info["nodes"]
    ip = np.fromfile(path / "indptr", dtype="<i4")
    idx = np.fromfile(path / "indices", dtype="<i4")
    a = sp.csr_matrix((np.ones(len(idx)), idx, ip), shape=(n, n))
    u, v = sp.triu(a, 1).nonzero()
    pairs = list(zip(u.tolist(), v.tolist()))
    weights = (1 + ((u ^ v) & 7)).tolist()
    edges = [(i, j, w) for (i, j), w in zip(pairs, weights)]
    ag = tg.import_edges(edges, directed=False, num_nodes=n)
    ug = tg.import_edges([(i, j, 1.0) for i, j in pairs], directed=False, num_nodes=n)
    ng = nx.Graph()
    ng.add_nodes_from(range(n))
    ng.add_weighted_edges_from(edges)
    rg = rx.PyGraph(multigraph=False)
    rg.add_nodes_from(range(n))
    rg.add_edges_from(edges)
    kg = nk.Graph(n)
    for i, j in pairs:
        kg.addEdge(i, j)
    g = ig.Graph(n=n, edges=pairs, directed=False)
    g.es["weight"] = weights
    if (
        not g.is_simple()
        or len(edges) * 2 != ag.num_edges
        or g.ecount() != ng.number_of_edges()
    ):
        raise ValueError("Wrong shape")
    aw = a.copy()
    aw.data[:] = 1 + ((aw.nonzero()[0] ^ idx) & 7)

    def funcs(*entries):
        return {
            k: f
            for k, f in zip(
                ["TG", "igraph", "NetworKit", "rustworkx", "SciPy", "NetworkX"],
                entries,
                strict=True,
            )
            if f
        }

    tasks = {
        "Degree": funcs(
            lambda: ug.degree_centrality(engine="cpu"),
            lambda: np.array(g.degree()) / (n - 1),
            None,
            lambda: rx.graph_degree_centrality(rg),
            None,
            lambda: nx.degree_centrality(ng),
        ),
        "K-core": funcs(
            lambda: ug.k_core(engine="cpu"),
            lambda: g.coreness(),
            lambda: nk.centrality.CoreDecomposition(kg).run().scores(),
            lambda: rx.graph_core_number(rg),
            None,
            lambda: nx.core_number(ng),
        ),
        "Triangles": funcs(
            lambda: ug.triangles(engine="cpu").per_node_triangles,
            lambda: np.bincount(
                np.asarray(g.list_triangles(), dtype=int).ravel(), minlength=n
            ),
            None,
            None,
            None,
            lambda: nx.triangles(ng),
        ),
        "Clustering": funcs(
            lambda: ug.clustering_coefficient(engine="cpu"),
            lambda: g.transitivity_local_undirected(mode="zero"),
            lambda: nk.centrality.LocalClusteringCoefficient(kg).run().scores(),
            None,
            None,
            lambda: nx.clustering(ng),
        ),
        "Cuts": funcs(
            lambda: ug.articulation_points(engine="cpu"),
            lambda: g.articulation_points(),
            None,
            lambda: rx.articulation_points(rg),
            None,
            lambda: list(nx.articulation_points(ng)),
        ),
        "Bridges": funcs(
            lambda: ug.bridges(engine="cpu"),
            lambda: [g.es[i].tuple for i in g.bridges()],
            None,
            lambda: rx.bridges(rg),
            None,
            lambda: list(nx.bridges(ng)),
        ),
        "MSF": funcs(
            lambda: ag.mst(algorithm="kruskal", engine="cpu"),
            lambda: g.spanning_tree(weights="weight", return_tree=False),
            None,
            lambda: list(rx.minimum_spanning_edges(rg, weight_fn=float)),
            lambda: csgraph.minimum_spanning_tree(aw),
            lambda: list(
                nx.minimum_spanning_edges(ng, algorithm="kruskal", data=False)
            ),
        ),
        "PageRank": funcs(
            lambda: ug.pagerank(alpha=0.85, max_iters=200, tol_l1=1e-7, engine="cpu"),
            lambda: g.pagerank(directed=False, damping=0.85),
            lambda: nk.centrality.PageRank(kg, damp=0.85, tol=1e-10).run().scores(),
            None,
            None,
            lambda: nx.pagerank(
                ng, alpha=0.85, tol=1e-10 / n, max_iter=300, weight=None
            ),
        ),
    }

    def canonical(op, lib, data):
        if op == "MSF":
            if lib == "igraph":
                data = [edges[i] for i in data]
            if lib == "SciPy":
                t = data.tocoo()
                data = zip(t.row, t.col, t.data)
            tree = nx.utils.UnionFind(range(n))
            count = weight = 0
            for i, j, *w in data:
                cost = ng[i][j]["weight"]
                if tree[i] == tree[j] or w and w[0] != cost:
                    raise ValueError("invalid edge")
                tree.union(i, j)
                count += 1
                weight += cost
            return np.array([count, weight])
        if op == "Cuts":
            return np.array(sorted(data))
        if op == "Bridges":
            return np.array(sorted(tuple(sorted(pair)) for pair in data))
        if len(data) != n:
            raise ValueError("incomplete result")
        return np.array([data[i] for i in range(n)], dtype=float)

    rng = random.Random(7031)
    out = {}
    for op, libs in tasks.items():
        ref = (
            reference_rank(a)
            if op == "PageRank"
            else canonical(op, "NetworkX", libs["NetworkX"]())
        )
        result = {
            "reference_sha256": hashlib.sha256(ref.astype("<f8")).hexdigest(),
            "ms": {k: [] for k in libs},
            "orders": [],
            "max_abs": {k: 0.0 for k in libs},
        }
        for i in range(-1, 5):
            order = list(libs)
            rng.shuffle(order)
            if i >= 0:
                result["orders"].append(order)
            for lib in order:
                fn = libs[lib]
                t = perf_counter_ns()
                value = fn()
                elapsed = (perf_counter_ns() - t) / 1e6
                x = canonical(op, lib, value)
                del value
                if x.shape != ref.shape:
                    raise ValueError((info["name"], op, lib, x.shape, ref.shape))
                err = float(np.max(np.abs(x - ref), initial=0))
                limit = 1e-6 if op in ("Degree", "Clustering", "PageRank") else 0
                if not np.isfinite(err) or err > limit:
                    raise ValueError((info["name"], op, lib, err))
                result["max_abs"][lib] = max(result["max_abs"][lib], err)
                if i >= 0:
                    result["ms"][lib].append(elapsed)
        out[op] = result
        print(
            info["name"],
            op,
            *(k + "=%.4f" % np.median(v) for k, v in result["ms"].items()),
            flush=True,
        )
    return {
        "input": info,
        "tasks": out,
        "native_sha256": hashlib.sha256(
            Path(tg._native.__file__).read_bytes()
        ).hexdigest(),
        "rx": rx.__version__,
        "nx": nx.__version__,
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for case in ("ca-GrQc", "facebook_combined"):
        f = root / (case + "-extra.json")
        if not f.exists():
            f.write_text(json.dumps(run(root / case), indent=2) + "\n")
