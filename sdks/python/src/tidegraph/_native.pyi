"""Static PEP 484 type stubs for the compiled Rust PyO3 extension (`tidegraph._native`)."""

from __future__ import annotations

from collections.abc import Sequence

__version__: str

class TideGraphError(Exception): ...
class InvalidArgumentError(TideGraphError): ...
class IoError(TideGraphError): ...
class BackendUnavailableError(TideGraphError): ...
class BackendUnsupportedError(TideGraphError): ...
class TideGraphRuntimeError(TideGraphError): ...

class NativeRingCluster:
    @property
    def local_rank(self) -> int: ...
    @property
    def max_net_bw_bps(self) -> int: ...

class NativeGraph:
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_edges(self) -> int: ...
    @property
    def is_directed(self) -> bool: ...
    @property
    def is_empty(self) -> bool: ...
    @property
    def is_disk_scanned(self) -> bool: ...
    @property
    def density(self) -> float: ...
    @property
    def average_degree(self) -> float: ...
    @property
    def max_degree(self) -> int: ...
    def clear_gpu_cache(self) -> None: ...
    def degree(self, node_id: int) -> int: ...
    def in_degree(self, node_id: int) -> int: ...
    def out_degree(self, node_id: int) -> int: ...
    def weighted_degree(self, node_id: int) -> float: ...
    def degrees(self) -> list[int]: ...
    def degree_histogram(self) -> list[int]: ...
    def neighbors(self, node_id: int) -> tuple[list[int], list[float]]: ...
    def has_edge(self, src: int, dst: int) -> bool: ...
    def edge_weight(self, src: int, dst: int) -> float | None: ...
    def subgraph(self, seeds: list[int], hops: int = 1) -> NativeGraph: ...
    def induced_subgraph(self, nodes: list[int]) -> NativeGraph: ...
    def filter_edges(self, min_weight: float) -> NativeGraph: ...
    def to_undirected(self) -> NativeGraph: ...
    def transpose(self) -> NativeGraph: ...
    def csr_arrays(self) -> tuple[list[int], list[int], list[float]]: ...
    def csr_buffers(self) -> tuple[bytes, bytes, bytes]: ...
    def node_names(self) -> list[str] | None: ...
    def export_graphar(self, root_dir: str, chunk_nodes: int = 250_000) -> None: ...
    def export_ipc(self, ipc_path: str) -> None: ...
    def export_csv(self, csv_path: str, max_edges: int = 1_000) -> None: ...
    def degree_centrality(
        self,
        weighted: bool = False,
        engine: str | None = None,
    ) -> list[float]: ...
    def eigenvector_centrality(
        self,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: str | None = None,
    ) -> list[float]: ...
    def katz_centrality(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: str | None = None,
    ) -> list[float]: ...
    def pagerank(
        self,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: str | None = None,
    ) -> list[float]: ...
    def ppr(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: str | None = None,
    ) -> list[float]: ...
    def hits(
        self,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: str | None = None,
    ) -> tuple[list[float], list[float]]: ...
    def betweenness_centrality(
        self,
        k_samples: int | None = None,
        normalized: bool = True,
        engine: str | None = None,
    ) -> list[float]: ...
    def closeness_centrality(
        self,
        k_samples: int | None = None,
        engine: str | None = None,
    ) -> list[float]: ...
    def harmonic_centrality(
        self,
        k_samples: int | None = None,
        engine: str | None = None,
    ) -> list[float]: ...
    def bfs(self, source: int, engine: str | None = None) -> list[int]: ...
    def sssp(
        self,
        source: int,
        delta: float = 0.5,
        engine: str | None = None,
    ) -> list[float]: ...
    def astar(
        self,
        source: int,
        target: int,
        engine: str | None = None,
    ) -> tuple[float, list[int]] | None: ...
    def wcc(self, engine: str | None = None) -> list[int]: ...
    def scc(self, engine: str | None = None) -> list[int]: ...
    def toposort(self, engine: str | None = None) -> list[int]: ...
    def mst(self, engine: str | None = None) -> list[tuple[int, int, float]]: ...
    def articulation_points(self, engine: str | None = None) -> list[int]: ...
    def bridges(self, engine: str | None = None) -> list[tuple[int, int]]: ...
    def leiden(
        self,
        resolution: float = 1.0,
        objective: str = "modularity",
        engine: str | None = None,
    ) -> tuple[list[int], float]: ...
    def louvain(
        self,
        resolution: float = 1.0,
        engine: str | None = None,
    ) -> tuple[list[int], float]: ...
    def lpa(
        self,
        max_iters: int = 30,
        engine: str | None = None,
    ) -> tuple[list[int], int]: ...
    def k_core(self, engine: str | None = None) -> list[int]: ...
    def triangles(
        self,
        engine: str | None = None,
    ) -> tuple[int, list[int], list[float], float, float]: ...
    def clustering_coefficient(self) -> list[float]: ...

class NativeFeatureSet:
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_features(self) -> int: ...
    @property
    def is_disk_scanned(self) -> bool: ...
    def node_names(self) -> list[str] | None: ...
    def implicit_ppr(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 30,
        tol_l1: float = 1e-6,
        engine: str | None = None,
    ) -> tuple[list[float], list[float]]: ...
    def build_jaccard(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.30,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: str | None = None,
        ring: NativeRingCluster | None = None,
    ) -> NativeGraph: ...
    def build_minhash(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.30,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: str | None = None,
        ring: NativeRingCluster | None = None,
    ) -> NativeGraph: ...

class NativeVectorSet:
    @property
    def num_nodes(self) -> int: ...
    @property
    def dim(self) -> int: ...
    def build_cosine_knn(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.45,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: str | None = None,
    ) -> NativeGraph: ...

def py_set_engine(engine: str) -> None: ...
def py_reset_engine() -> None: ...
def py_push_scoped_engine(engine: str) -> None: ...
def py_pop_scoped_engine() -> None: ...
def py_connect_ring(
    peers: list[str],
    local_rank: int,
    max_net_bw_bps: int = 157_286_400,
) -> NativeRingCluster: ...
def py_import_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    directed: bool = False,
    src_col: str | None = None,
    dst_col: str | None = None,
    weight_col: str | None = None,
    nodes_csv: str | None = None,
    node_col: str | None = None,
    nodes_has_header: bool = True,
) -> NativeGraph: ...
def py_scan_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    directed: bool = False,
    src_col: str | None = None,
    dst_col: str | None = None,
    weight_col: str | None = None,
    nodes_csv: str | None = None,
    node_col: str | None = None,
    nodes_has_header: bool = True,
    chunk_nodes: int = 250_000,
    cache_dir: str | None = None,
) -> NativeGraph: ...
def py_import_edges(
    edges: list[tuple[int, int, float]],
    directed: bool = False,
    num_nodes: int | None = None,
) -> NativeGraph: ...
def py_import_edges_bytes(
    src: bytes,
    dst: bytes,
    weights: bytes | None = None,
    directed: bool = False,
    num_nodes: int | None = None,
) -> NativeGraph: ...
def py_import_csr(
    num_nodes: int,
    indptr: list[int],
    indices: list[int],
    weights: list[float],
) -> NativeGraph: ...
def py_import_graphar(root_dir: str) -> NativeGraph: ...
def py_import_ipc_mmap(ipc_path: str) -> NativeGraph: ...
def py_scan_graphar(root_dir: str) -> NativeGraph: ...
def py_scan_ipc(ipc_path: str, chunk_nodes: int = 250_000) -> NativeGraph: ...
def py_load_features_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    item_sep: str = "|",
    weighted_idf: bool = True,
    node_col: str | None = None,
    features_col: str | None = None,
) -> NativeFeatureSet: ...
def py_scan_features_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    item_sep: str = "|",
    weighted_idf: bool = True,
    node_col: str | None = None,
    features_col: str | None = None,
    tile_nodes: int = 250_000,
    cache_dir: str | None = None,
) -> NativeFeatureSet: ...
def py_load_features_parquet(
    parquet_path: str,
    node_col: str,
    features_col: str,
    weighted_idf: bool = True,
) -> NativeFeatureSet: ...
def py_encode_features_slice(
    node_names: list[str],
    feature_sets: list[list[str]],
    weighted_idf: bool = True,
) -> NativeFeatureSet: ...
def py_load_vectors(
    flat_data: Sequence[float] | bytes,
    dim: int,
    node_names: list[str] | None = None,
) -> NativeVectorSet: ...
