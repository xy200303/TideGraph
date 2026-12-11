"""TideGraph Python SDK: zero-`ctx`, zero-`to_gpu` unified wrapper over the Rust engine.

All compute and out-of-core / GPU / ring scheduling resides in the Rust `tidegraph` workspace.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "EngineName",
    "FeatureSet",
    "Graph",
    "RingCluster",
    "TriangleStats",
    "VectorSet",
    "connect_ring",
    "encode_features_slice",
    "export_csv",
    "export_graphar",
    "export_ipc",
    "import_csr",
    "import_csv",
    "import_edges",
    "import_graphar",
    "import_ipc_mmap",
    "load_features_csv",
    "load_features_parquet",
    "load_vectors",
    "reset_engine",
    "scan_features_csv",
    "scan_features_parquet",
    "scan_graphar",
    "scan_ipc",
    "set_engine",
    "use_engine",
]

EngineName = Literal["auto", "cpu", "cpu_simd", "cpu_roaring", "gpu", "cuda", "wgpu"]


def _load_native() -> Any:
    try:
        from tidegraph import _native
    except ImportError as exc:
        msg = "TideGraph native Rust extension is not built; run `maturin develop --release` in sdks/python"
        raise RuntimeError(msg) from exc
    return _native


class TriangleStats:
    """Triangle counts and local/global clustering metrics returned by `Graph.triangles()`."""

    def __init__(
        self,
        total_triangles: int,
        per_node_triangles: list[int],
        local_clustering: list[float],
        average_clustering: float,
        transitivity: float,
    ) -> None:
        self.total_triangles = total_triangles
        self.per_node_triangles = per_node_triangles
        self.local_clustering = local_clustering
        self.average_clustering = average_clustering
        self.transitivity = transitivity


class RingCluster:
    """Unidirectional Arrow Flight distributed ring cluster specification (`connect_ring`)."""

    def __init__(self, native_ring: Any) -> None:
        self._ring = native_ring

    @property
    def local_rank(self) -> int:
        return int(self._ring.local_rank)

    @property
    def max_net_bw_bps(self) -> int:
        return int(self._ring.max_net_bw_bps)


class Graph:
    """Unified `Graph` handle transparently encapsulating `InMemory` CSR (with lazy VRAM cache)
    and `< 1 MB` `DiskScanned` out-of-core chunked graphs.
    """

    def __init__(self, native_graph: Any) -> None:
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

    def clustering_coefficient(self) -> list[float]:
        return list(self._graph.clustering_coefficient())


class FeatureSet:
    """Rarity-ordered sparse node-feature dataset handle."""

    def __init__(self, native_features: Any) -> None:
        self._features = native_features

    @property
    def num_nodes(self) -> int:
        return int(self._features.num_nodes)

    @property
    def num_features(self) -> int:
        return int(self._features.num_features)

    def implicit_ppr(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 30,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> tuple[list[float], list[float]]:
        node_scores, feat_scores = self._features.implicit_ppr(
            seeds,
            alpha,
            max_iters,
            tol_l1,
            engine,
        )
        return list(node_scores), list(feat_scores)

    def build_jaccard(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.30,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: EngineName | RingCluster | None = None,
    ) -> Graph:
        eng_str, ring_obj = _split_engine(engine)
        return Graph(
            self._features.build_jaccard(
                top_k=top_k,
                threshold_tau=threshold_tau,
                tile_nodes=tile_nodes,
                out_dir=out_dir,
                return_disk_scanned=return_disk_scanned,
                engine=eng_str,
                ring=ring_obj,
            )
        )

    def build_minhash(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.30,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: EngineName | RingCluster | None = None,
    ) -> Graph:
        eng_str, ring_obj = _split_engine(engine)
        return Graph(
            self._features.build_minhash(
                top_k=top_k,
                threshold_tau=threshold_tau,
                tile_nodes=tile_nodes,
                out_dir=out_dir,
                return_disk_scanned=return_disk_scanned,
                engine=eng_str,
                ring=ring_obj,
            )
        )


class VectorSet:
    """L2-normalized dense embedding dataset handle (`load_vectors`)."""

    def __init__(self, native_vectors: Any) -> None:
        self._vectors = native_vectors

    @property
    def num_nodes(self) -> int:
        return int(self._vectors.num_nodes)

    @property
    def dim(self) -> int:
        return int(self._vectors.dim)

    def build_cosine_knn(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.45,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: EngineName | None = None,
    ) -> Graph:
        return Graph(
            self._vectors.build_cosine_knn(
                top_k=top_k,
                threshold_tau=threshold_tau,
                tile_nodes=tile_nodes,
                out_dir=out_dir,
                return_disk_scanned=return_disk_scanned,
                engine=engine,
            )
        )


def _split_engine(engine: EngineName | RingCluster | None) -> tuple[str | None, Any]:
    if isinstance(engine, RingCluster):
        return None, engine._ring
    return engine, None


# ============================================================================
# Top-Level Engine Control & Verb Functions
# ============================================================================


def set_engine(engine: EngineName) -> None:
    """Set the process-wide default execution backend (`'auto'`, `'cpu'`, `'gpu'`, `'cuda'`, `'wgpu'`)."""
    _load_native().py_set_engine(engine)


def reset_engine() -> None:
    """Reset any process-wide `set_engine` override back to `TIDEGRAPH_ENGINE` / `'auto'`."""
    _load_native().py_reset_engine()


@contextmanager
def use_engine(engine: EngineName) -> Iterator[None]:
    """Thread-local context manager overriding the active execution backend inside a `with` block."""
    native = _load_native()
    native.py_push_scoped_engine(engine)
    try:
        yield
    finally:
        native.py_pop_scoped_engine()


def connect_ring(
    peers: list[str],
    local_rank: int,
    max_net_bw_bps: int = 150 * 1024 * 1024,
) -> RingCluster:
    """Declare a rate-limited unidirectional Arrow Flight distributed ring cluster."""
    return RingCluster(_load_native().py_connect_ring(peers, local_rank, max_net_bw_bps))


def import_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    directed: bool = False,
) -> Graph:
    return Graph(_load_native().py_import_csv(csv_path, has_header, delimiter, directed))


def import_edges(
    edges: list[tuple[int, int, float]],
    directed: bool = False,
    num_nodes: int | None = None,
) -> Graph:
    return Graph(_load_native().py_import_edges(edges, directed, num_nodes))


def import_csr(
    num_nodes: int,
    indptr: list[int],
    indices: list[int],
    weights: list[float],
) -> Graph:
    return Graph(_load_native().py_import_csr(num_nodes, indptr, indices, weights))


def import_graphar(root_dir: str) -> Graph:
    return Graph(_load_native().py_import_graphar(root_dir))


def import_ipc_mmap(ipc_path: str) -> Graph:
    return Graph(_load_native().py_import_ipc_mmap(ipc_path))


def scan_graphar(root_dir: str) -> Graph:
    """Lazily mount an Apache GraphAr directory (`< 1 MB` RAM) for out-of-core streaming."""
    return Graph(_load_native().py_scan_graphar(root_dir))


def scan_ipc(ipc_path: str, chunk_nodes: int = 250_000) -> Graph:
    """Lazily mount 64-byte aligned Arrow IPC graph files (`< 1 MB` RAM)."""
    return Graph(_load_native().py_scan_ipc(ipc_path, chunk_nodes))


def export_graphar(graph: Graph, root_dir: str, chunk_nodes: int = 250_000) -> None:
    graph.export_graphar(root_dir, chunk_nodes)


def export_ipc(graph: Graph, ipc_path: str) -> None:
    graph.export_ipc(ipc_path)


def export_csv(graph: Graph, csv_path: str, max_edges: int = 1_000) -> None:
    graph.export_csv(csv_path, max_edges)


def load_features_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    item_sep: str = "|",
    weighted_idf: bool = True,
) -> FeatureSet:
    return FeatureSet(
        _load_native().py_load_features_csv(csv_path, has_header, delimiter, item_sep, weighted_idf)
    )


def scan_features_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    item_sep: str = "|",
    weighted_idf: bool = True,
) -> FeatureSet:
    return load_features_csv(csv_path, has_header, delimiter, item_sep, weighted_idf)


def load_features_parquet(
    parquet_path: str,
    node_col: str,
    features_col: str,
    weighted_idf: bool = True,
) -> FeatureSet:
    return FeatureSet(
        _load_native().py_load_features_parquet(parquet_path, node_col, features_col, weighted_idf)
    )


def scan_features_parquet(
    parquet_path: str,
    node_col: str,
    features_col: str,
    weighted_idf: bool = True,
) -> FeatureSet:
    return load_features_parquet(parquet_path, node_col, features_col, weighted_idf)


def encode_features_slice(
    node_names: list[str],
    feature_sets: list[list[str]],
    weighted_idf: bool = True,
) -> FeatureSet:
    return FeatureSet(_load_native().py_encode_features_slice(node_names, feature_sets, weighted_idf))


def load_vectors(
    flat_data: list[float],
    dim: int,
    node_names: list[str] | None = None,
) -> VectorSet:
    return VectorSet(_load_native().py_load_vectors(flat_data, dim, node_names))
