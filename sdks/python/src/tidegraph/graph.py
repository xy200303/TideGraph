"""Unified dual-state `Graph` handle (`InMemory` CSR + `< 1 MB` `DiskScanned` out-of-core)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from tidegraph._engine import EngineName
    from tidegraph._native import NativeGraph


@dataclass(frozen=True, slots=True)
class TriangleStats:
    """Triangle counts and local/global clustering metrics returned by `Graph.triangles()`."""

    total_triangles: int
    per_node_triangles: list[int]
    local_clustering: list[float]
    average_clustering: float
    transitivity: float


class Graph:
    """Unified `Graph` handle transparently encapsulating `InMemory` CSR (with lazy VRAM cache)
    and `< 1 MB` `DiskScanned` out-of-core chunked graphs.
    """

    def __init__(self, native_graph: NativeGraph) -> None:
        self._graph = native_graph

    @property
    def num_nodes(self) -> int:
        return int(self._graph.num_nodes)

    @property
    def num_edges(self) -> int:
        return int(self._graph.num_edges)

    @property
    def is_directed(self) -> bool:
        return bool(self._graph.is_directed)

    @property
    def is_empty(self) -> bool:
        return bool(self._graph.is_empty)

    @property
    def is_disk_scanned(self) -> bool:
        return bool(self._graph.is_disk_scanned)

    @property
    def density(self) -> float:
        return float(self._graph.density)

    @property
    def average_degree(self) -> float:
        return float(self._graph.average_degree)

    @property
    def max_degree(self) -> int:
        return int(self._graph.max_degree)

    def clear_gpu_cache(self) -> None:
        """Release cached VRAM CSR buffers while retaining host memory."""
        self._graph.clear_gpu_cache()

    def degree(self, node_id: int) -> int:
        return int(self._graph.degree(node_id))

    def in_degree(self, node_id: int) -> int:
        return int(self._graph.in_degree(node_id))

    def out_degree(self, node_id: int) -> int:
        return int(self._graph.out_degree(node_id))

    def weighted_degree(self, node_id: int) -> float:
        return float(self._graph.weighted_degree(node_id))

    def degrees(self) -> list[int]:
        return list(self._graph.degrees())

    def degree_histogram(self) -> list[int]:
        return list(self._graph.degree_histogram())

    def neighbors(self, node_id: int) -> tuple[list[int], list[float]]:
        nbrs, wts = self._graph.neighbors(node_id)
        return list(nbrs), list(wts)

    def has_edge(self, src: int, dst: int) -> bool:
        return bool(self._graph.has_edge(src, dst))

    def edge_weight(self, src: int, dst: int) -> float | None:
        val = self._graph.edge_weight(src, dst)
        return None if val is None else float(val)

    def subgraph(self, seeds: list[int], hops: int = 1) -> Graph:
        return Graph(self._graph.subgraph(seeds, hops))

    def induced_subgraph(self, nodes: list[int]) -> Graph:
        return Graph(self._graph.induced_subgraph(nodes))

    def filter_edges(self, min_weight: float) -> Graph:
        return Graph(self._graph.filter_edges(min_weight))

    def to_undirected(self) -> Graph:
        return Graph(self._graph.to_undirected())

    def transpose(self) -> Graph:
        return Graph(self._graph.transpose())

    def csr_arrays(self) -> tuple[list[int], list[int], list[float]]:
        ip, idx, wt = self._graph.csr_arrays()
        return list(ip), list(idx), list(wt)

    def csr_buffers(self) -> tuple[bytes, bytes, bytes]:
        """Return `(indptr, indices, weights)` as little-endian `bytes`.

        `numpy.frombuffer(payload, dtype="<i8")` views each payload without copying, which avoids
        one Python object per CSR entry.
        """
        return self._graph.csr_buffers()

    def node_names(self) -> list[str] | None:
        """Return canonical `0..N-1` vertex ID names loaded from CSV or GraphAr, if present."""
        names = self._graph.node_names()
        return None if names is None else list(names)

    def export_graphar(self, root_dir: str, chunk_nodes: int = 250_000) -> None:
        self._graph.export_graphar(root_dir, chunk_nodes)

    def export_ipc(self, ipc_path: str) -> None:
        self._graph.export_ipc(ipc_path)

    def export_csv(self, csv_path: str, max_edges: int = 1_000) -> None:
        self._graph.export_csv(csv_path, max_edges)

    # Centrality Family
    def degree_centrality(
        self,
        weighted: bool = False,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.degree_centrality(weighted, engine))

    def eigenvector_centrality(
        self,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.eigenvector_centrality(max_iters, tol, engine))

    def katz_centrality(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.katz_centrality(alpha, beta, max_iters, tol, engine))

    def pagerank(
        self,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.pagerank(alpha, max_iters, tol_l1, engine))

    def ppr(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.ppr(seeds, alpha, max_iters, tol_l1, engine))

    def hits(
        self,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: EngineName | None = None,
    ) -> tuple[list[float], list[float]]:
        hubs, auths = self._graph.hits(max_iters, tol, engine)
        return list(hubs), list(auths)

    def betweenness_centrality(
        self,
        k_samples: int | None = None,
        normalized: bool = True,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.betweenness_centrality(k_samples, normalized, engine))

    def closeness_centrality(
        self,
        k_samples: int | None = None,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.closeness_centrality(k_samples, engine))

    def harmonic_centrality(
        self,
        k_samples: int | None = None,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.harmonic_centrality(k_samples, engine))

    # Traversal, Connectivity, Trees & Community
    def bfs(self, source: int, engine: EngineName | None = None) -> list[int]:
        return list(self._graph.bfs(source, engine))

    def sssp(
        self,
        source: int,
        delta: float = 0.5,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.sssp(source, delta, engine))

    def astar(
        self,
        source: int,
        target: int,
        engine: EngineName | None = None,
    ) -> tuple[float, list[int]] | None:
        res = self._graph.astar(source, target, engine)
        if res is None:
            return None
        cost, path = res
        return float(cost), list(path)

    def wcc(self, engine: EngineName | None = None) -> list[int]:
        return list(self._graph.wcc(engine))

    def scc(self, engine: EngineName | None = None) -> list[int]:
        return list(self._graph.scc(engine))

    def toposort(self, engine: EngineName | None = None) -> list[int]:
        return list(self._graph.toposort(engine))

    def mst(self, engine: EngineName | None = None) -> list[tuple[int, int, float]]:
        return [(int(u), int(v), float(w)) for (u, v, w) in self._graph.mst(engine)]

    def articulation_points(self, engine: EngineName | None = None) -> list[int]:
        return list(self._graph.articulation_points(engine))

    def bridges(self, engine: EngineName | None = None) -> list[tuple[int, int]]:
        return [(int(u), int(v)) for (u, v) in self._graph.bridges(engine)]

    def leiden(
        self,
        resolution: float = 1.0,
        objective: Literal["modularity", "cpm"] = "modularity",
        engine: EngineName | None = None,
    ) -> tuple[list[int], float]:
        labels, score = self._graph.leiden(resolution, objective, engine)
        return list(labels), float(score)

    def louvain(
        self,
        resolution: float = 1.0,
        engine: EngineName | None = None,
    ) -> tuple[list[int], float]:
        labels, score = self._graph.louvain(resolution, engine)
        return list(labels), float(score)

    def lpa(
        self,
        max_iters: int = 30,
        engine: EngineName | None = None,
    ) -> tuple[list[int], int]:
        labels, count = self._graph.lpa(max_iters, engine)
        return list(labels), int(count)

    def k_core(self, engine: EngineName | None = None) -> list[int]:
        return list(self._graph.k_core(engine))

    def triangles(self, engine: EngineName | None = None) -> TriangleStats:
        total, per_node, local_cc, avg_cc, trans = self._graph.triangles(engine)
        return TriangleStats(
            total_triangles=int(total),
            per_node_triangles=list(per_node),
            local_clustering=list(local_cc),
            average_clustering=float(avg_cc),
            transitivity=float(trans),
        )

    def clustering_coefficient(
        self,
        engine: EngineName | None = None,
    ) -> list[float]:
        return list(self._graph.clustering_coefficient(engine))
