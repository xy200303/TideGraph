"""Static PEP 484 type stubs for the compiled Rust PyO3 extension (`tidegraph._native`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

__version__: str

class TideGraphError(Exception): ...
class InvalidArgumentError(TideGraphError): ...
class IoError(TideGraphError): ...
class BackendUnavailableError(TideGraphError): ...
class BackendUnsupportedError(TideGraphError): ...
class TideGraphRuntimeError(TideGraphError): ...
class BudgetExceededError(TideGraphRuntimeError):
    worker: str
    resource: str
    resource_id: int | None
    requested_bytes: int
    available_bytes: int | None

class BufferView:
    def __len__(self) -> int: ...
    @property
    def shape(self) -> list[int]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def itemsize(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def data_ptr(self) -> int: ...
    def to_bytes(self) -> bytes: ...
    @property
    def __array_interface__(self) -> dict[str, Any]: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(
        self,
        stream: Any = None,
        *,
        max_version: Any = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]: ...

class ArrowRecordBatchView:
    @property
    def num_rows(self) -> int: ...
    @property
    def num_columns(self) -> int: ...
    @property
    def column_names(self) -> list[str]: ...
    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]: ...
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...

class NativeBackendRegistration:
    @property
    def name(self) -> str: ...
    @property
    def generation(self) -> int: ...

class NativeClusterHandle:
    @property
    def registration(self) -> NativeBackendRegistration: ...
    @property
    def name(self) -> str: ...
    @property
    def world_size(self) -> int: ...
    @property
    def peers(self) -> list[str]: ...
    def ping_all(self) -> None: ...
    def stats(self) -> dict[str, int]: ...

class NativeWorkerServer:
    @property
    def addr(self) -> str: ...
    def stats(self) -> dict[str, int]: ...
    def shutdown(self) -> None: ...

class CancellationToken:
    def __init__(self) -> None: ...
    def cancel(self) -> None: ...

class NativeNeighborSampler:
    def excluding_edges(
        self, pairs: Sequence[tuple[int, int]], exclude_reverse: bool
    ) -> NativeNeighborSampler: ...
    def sample(self, seeds: list[int], prefix: bool) -> NativeNeighborBatch: ...
    def prefetch(
        self, seeds: list[int], batch_size: int, depth: int, limit_bytes: int
    ) -> NativeNeighborBatches: ...

class NativeNeighborBatches:
    def next_batch(self) -> NativeNeighborBatch | None: ...
    def close(self) -> None: ...

class NativeTrainingWriter:
    def __init__(
        self, graph: NativeGraph, root: str | Path, revision: str,
        cancellation: CancellationToken | None = None,
    ) -> None: ...
    def write_partition(self, revision: str, data: Any) -> None: ...
    def finish(self) -> str: ...
    def close(self) -> None: ...

class NativeTrainingSnapshot:
    def __init__(
        self, graph: NativeGraph, root: str | Path, checkpoint: str, model_checkpoint: int,
        cancellation: CancellationToken | None = None,
    ) -> None: ...
    @staticmethod
    def retire(
        root: str | Path, checkpoint: str, cancellation: CancellationToken | None = None,
    ) -> None: ...
    def training_prefix(
        self, sampler: NativeNeighborSampler, seeds: list[int],
    ) -> NativeNeighborBatch: ...
    def build_cosine_knn(
        self, out_dir: str | Path, top_k: int, threshold_tau: float, tile_nodes: int,
        work_dir: str | Path | None = None, engine: str | None = None,
        cancellation: CancellationToken | None = None,
        neighbors: str = "directed",
    ) -> NativeGraph: ...

class NativeNeighborBatch:
    features: BufferView | None
    labels: BufferView | None
    split: BufferView | None
    training_checkpoint: str | None
    node_ids: BufferView
    seed_positions: BufferView
    hop_indptr: BufferView
    edge_index: BufferView
    weights: BufferView
    timestamps_ms: BufferView | None
    peak_bytes: int
    payload_bytes: int
    chunk_reads: int
    def matches_graph(self, graph: NativeGraph) -> bool: ...

class NativeGraph:
    def neighbor_sampler(
        self, fanouts: list[int | None], direction: str, replacement: bool,
        cutoff_ms: int | None, random_seed: int, max_bytes: int | None,
        cancellation: CancellationToken | None,
    ) -> NativeNeighborSampler: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_edges(self) -> int: ...
    @property
    def logical_num_edges(self) -> int: ...
    @property
    def num_self_loops(self) -> int: ...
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
    def csr_views(self) -> tuple[BufferView, BufferView, BufferView]: ...
    def timestamps_view(self) -> BufferView | None: ...
    def host_memory_usage(self) -> tuple[int, int, int]: ...
    def edge_index_view(self) -> BufferView: ...
    def pyg_views(self) -> tuple[int, BufferView, BufferView, BufferView | None]: ...
    @property
    def pending_delta_edges(self) -> int: ...
    @property
    def has_timestamps(self) -> bool: ...
    def add_edges(self, edges: list[tuple[int, int, float]]) -> None: ...
    def add_temporal_edges(self, edges: list[tuple[int, int, float, int]]) -> None: ...
    def add_typed_edges(self, edges: list[tuple[int, int, float, int, int]]) -> None: ...
    def set_node_types(self, updates: list[tuple[int, int]]) -> None: ...
    def node_type(self, node_id: int) -> int: ...
    def remove_edges(self, pairs: list[tuple[int, int]]) -> None: ...
    def remove_edges_by_id(self, ids: list[tuple[int, int, int]]) -> None: ...
    def compact_disk(
        self, ipc_path: str, *, cancellation: CancellationToken | None = None,
    ) -> None: ...
    def compact(self) -> None: ...
    def compact_to_ipc(self, ipc_path: str) -> None: ...
    def set_auto_compact_threshold(self, threshold_edges: int) -> None: ...
    def filter_nodes_roaring(self, roaring_bytes: bytes) -> NativeGraph: ...
    def subgraph_roaring(
        self,
        seeds: list[int],
        roaring_bytes: bytes,
        hops: int = 1,
    ) -> NativeGraph: ...
    def bfs_roaring(self, source: int, roaring_bytes: bytes) -> list[int]: ...
    def pagerank_roaring(
        self,
        roaring_bytes: bytes,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]: ...
    def ppr_roaring(
        self,
        seeds: list[int],
        roaring_bytes: bytes,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]: ...
    def leiden_roaring(
        self,
        roaring_bytes: bytes,
        resolution: float = 1.0,
    ) -> tuple[list[int], float]: ...
    def edge_timestamp_ms(self, src: int, dst: int) -> int | None: ...
    def filter_time_window(self, min_ts_ms: int, max_ts_ms: int) -> NativeGraph: ...
    def set_node_properties(self, data: Any = None) -> None: ...
    def set_edge_properties(self, data: Any = None) -> None: ...
    def node_properties(self) -> ArrowRecordBatchView | None: ...
    def edge_properties(self) -> ArrowRecordBatchView | None: ...
    def node_names(self) -> list[str] | None: ...
    def export_graphar(self, root_dir: str, chunk_nodes: int = 250_000) -> None: ...
    def export_ipc(self, ipc_path: str) -> None: ...
    def export_csv(self, csv_path: str, max_edges: int = 1_000) -> None: ...
    def export_pg(self, dsn: str, table: str) -> int: ...
    def export_node_scores_pg(self, dsn: str, table: str, scores: Sequence[float]) -> int: ...
    def export_node_labels_pg(self, dsn: str, table: str, labels: Sequence[int]) -> int: ...
    def layout_forceatlas2(
        self,
        iterations: int = 120,
        communities: Sequence[int] | None = None,
    ) -> tuple[list[float], list[float]]: ...
    def to_html(
        self,
        title: str = "TideGraph Network Explorer",
        coords: tuple[Sequence[float], Sequence[float]] | None = None,
        communities: Sequence[int] | None = None,
        node_scores: Sequence[float] | None = None,
        max_nodes: int = 100_000,
        max_edges: int = 500_000,
        dark_mode: bool = True,
    ) -> str: ...
    def export_html(
        self,
        html_path: str,
        title: str = "TideGraph Network Explorer",
        coords: tuple[Sequence[float], Sequence[float]] | None = None,
        communities: Sequence[int] | None = None,
        node_scores: Sequence[float] | None = None,
        max_nodes: int = 100_000,
        max_edges: int = 500_000,
        dark_mode: bool = True,
    ) -> None: ...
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
    def pagerank_view(
        self,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: str | None = None,
    ) -> BufferView: ...
    def explain_pagerank_batches_json(
        self,
        *,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: str | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
    ) -> str: ...
    def pagerank_batches_json(
        self,
        visit: Callable[[int, list[float]], object],
        *,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: str | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
        cancellation: CancellationToken | None = None,
    ) -> str: ...
    def ppr(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: str | None = None,
    ) -> list[float]: ...
    def ppr_view(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: str | None = None,
    ) -> BufferView: ...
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
    def explain_bfs_batches_json(
        self,
        source: int,
        *,
        engine: str | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
    ) -> str: ...
    def bfs_batches_json(
        self,
        source: int,
        visit: Callable[[int, list[int]], object],
        *,
        engine: str | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
        cancellation: CancellationToken | None = None,
    ) -> str: ...
    def explain_wcc_batches_json(
        self,
        *,
        engine: str | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
    ) -> str: ...
    def wcc_batches_json(
        self,
        visit: Callable[[int, list[int]], object],
        *,
        engine: str | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        cancellation: CancellationToken | None = None,
    ) -> str: ...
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
    def mst_run(
        self, *, algorithm: str | None = None, engine: str | None = None, report: bool = False
    ) -> tuple[list[tuple[int, int, float]], str | None]: ...
    def explain_mst_json(
        self, *, algorithm: str | None = None, engine: str | None = None
    ) -> str: ...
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
    def clustering_coefficient(self, engine: str | None = None) -> list[float]: ...
    def bellman_ford(
        self,
        source: int,
        engine: str | None = None,
    ) -> tuple[bool, list[float], list[int]]: ...
    def k_shortest_paths(
        self,
        source: int,
        target: int,
        k: int = 5,
        engine: str | None = None,
    ) -> list[tuple[float, list[int]]]: ...
    def find_cycle(
        self,
        source: int | None = None,
        engine: str | None = None,
    ) -> list[int] | None: ...
    def max_flow(
        self,
        source: int,
        sink: int,
        engine: str | None = None,
    ) -> tuple[float, list[bool]]: ...
    def k_truss(
        self,
        engine: str | None = None,
    ) -> tuple[int, list[tuple[int, int, int]]]: ...
    def greedy_coloring(
        self,
        engine: str | None = None,
    ) -> tuple[int, list[int]]: ...
    def link_prediction(
        self,
        pairs: Sequence[tuple[int, int]],
        metric: str = "adamic_adar",
        engine: str | None = None,
    ) -> list[float]: ...
    def max_weight_matching(
        self,
        max_cardinality: bool = False,
        engine: str | None = None,
    ) -> tuple[float, list[tuple[int, int, float]]]: ...
    def steiner_tree(
        self,
        terminals: Sequence[int],
        engine: str | None = None,
    ) -> list[tuple[int, int, float]]: ...
    def sbm_fit_json(
        self,
        labels: Sequence[int],
        group_count: int,
        method: str,
        engine: str | None = None,
        cancellation: CancellationToken | None = None,
    ) -> str: ...
    def ergm_fit_json(
        self,
        opts_json: str,
        engine: str | None = None,
    ) -> str: ...
    def ergm_simulate_json(
        self,
        opts_json: str,
        engine: str | None = None,
    ) -> NativeGraph: ...
    def ergm_gof_json(
        self,
        opts_json: str,
        engine: str | None = None,
    ) -> str: ...
    def map_edges_kernel(
        self,
        spec_json: str,
        nodes: Any = None,
        node_name_col: str | None = None,
        vectors: Any = None,
        vector_dim: int | None = None,
        sparse_features: NativeFeatureSet | None = None,
        engine: str | None = None,
    ) -> NativeGraph: ...
    def propagate_kernel(
        self,
        spec_json: str,
        init_state: Any,
        channels: int = 1,
        nodes: Any = None,
        node_name_col: str | None = None,
        vectors: Any = None,
        vector_dim: int | None = None,
        sparse_features: NativeFeatureSet | None = None,
        engine: str | None = None,
    ) -> tuple[list[float], int, int, float]: ...
    def context_subgraph(
        self,
        anchors: list[tuple[int, float]],
        alpha: float = 0.85,
        eps: float = 1e-4,
        degree_penalty: float = 0.5,
        reverse_weight_scale: float = 0.7,
        max_nodes: int = 48,
        max_edges: int = 128,
        max_hops: int = 3,
        bridge_anchors: bool = True,
        node_type_mask: int = 0,
        edge_type_mask: int = 0,
        roaring_mask: bytes | None = None,
        time_half_life_ms: int | None = None,
        reference_ts_ms: int | None = None,
        time_window_ms: tuple[int, int] | None = None,
        causal_order: str = "none",
        max_hop_lag_ms: int | None = None,
        engine: str | None = None,
    ) -> tuple[
        list[tuple[int, str | None, int, float, float, float, int, bool, bool]],
        list[tuple[int, int, float, int, int, int | None, bool]],
        NativeGraph,
    ]: ...
    def causal_subgraph(
        self,
        seeds: list[tuple[int, int | None]],
        max_hops: int = 4,
        max_nodes: int = 64,
        max_edges: int = 192,
        order: str = "non_decreasing",
        time_window_ms: tuple[int, int] | None = None,
        max_hop_lag_ms: int | None = None,
        node_type_mask: int = 0,
        edge_type_mask: int = 0,
        roaring_mask: bytes | None = None,
        engine: str | None = None,
    ) -> tuple[
        list[tuple[int, str | None, int, int | None, int]],
        list[tuple[int, int, float, int, int, int | None, bool]],
        NativeGraph,
    ]: ...

class NativeImplicitGraph:
    def __init__(
        self,
        num_nodes: int,
        dim: int,
        query_factors: Any,
        key_factors: Any = None,
        feature_map_json: str | None = None,
        node_names: list[str] | None = None,
    ) -> None: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def raw_dim(self) -> int: ...
    @property
    def effective_dim(self) -> int: ...
    @property
    def is_symmetric(self) -> bool: ...
    def out_degrees(self) -> list[float]: ...
    def in_degrees(self) -> list[float]: ...
    def spmv_forward(self, x: Any) -> list[float]: ...
    def spmv_transpose(self, x: Any) -> list[float]: ...
    def pagerank(
        self,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]: ...
    def ppr(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]: ...
    def hits(self, max_iters: int = 50, tol: float = 1e-6) -> tuple[list[float], list[float]]: ...
    def eigenvector_centrality(self, max_iters: int = 100, tol: float = 1e-6) -> list[float]: ...
    def katz_centrality(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        max_iters: int = 100,
        tol: float = 1e-6,
    ) -> list[float]: ...
    def diffuse(
        self,
        signal: Any,
        channels: int = 1,
        alpha: float = 0.5,
        steps: int = 3,
    ) -> list[float]: ...
    def materialize_topk(self, top_k: int = 16, threshold_tau: float = 0.0) -> NativeGraph: ...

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
        work_dir: str | None = None,
        neighbors: str = "directed",
    ) -> NativeGraph: ...
    def build_minhash(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.30,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: str | None = None,
        work_dir: str | None = None,
        neighbors: str = "directed",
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
        precision: str = "f32",
        engine: str | None = None,
        work_dir: str | None = None,
        neighbors: str = "directed",
    ) -> NativeGraph: ...

class NativeMetaStore:
    def __init__(self, db_path: str) -> None: ...
    @property
    def num_nodes(self) -> int: ...
    def intern_nodes(self, keys: list[str]) -> list[int]: ...
    def intern_space_nodes(self, space_id: str, keys: list[str]) -> list[int]: ...
    def resolve_space_nodes(self, space_id: str, ids: list[int]) -> list[str]: ...
    def lookup_id(self, key: str) -> int | None: ...
    def lookup_key(self, node_id: int) -> str | None: ...
    def set_watermark(
        self,
        graph_name: str,
        last_seq_id: int,
        snapshot_path: str | None = None,
    ) -> None: ...
    def get_watermark(
        self,
        graph_name: str,
    ) -> tuple[str, int, str | None, int] | None: ...

def py_set_engine(engine: str) -> None: ...
def py_current_engine() -> str: ...
def py_reset_engine() -> None: ...
def py_push_scoped_engine(engine: str) -> None: ...
def py_pop_scoped_engine() -> None: ...
def py_register_backend(
    name: str,
    supported_ops: list[str],
    handler: Any,
    tier: str = "distributed",
    replace: NativeBackendRegistration | None = None,
) -> NativeBackendRegistration: ...
def py_unregister_backend(owner: NativeBackendRegistration) -> bool: ...
def py_list_backends_json() -> str: ...
def py_connect_cluster(
    peers: list[str],
    name: str = "distributed",
    token: str | None = None,
    checkpoint_dir: str | None = None,
    checkpoint_interval: int = 10,
    shared_root: str | None = None,
) -> NativeClusterHandle: ...
def py_register_inproc_cluster(
    world_size: int,
    name: str = "distributed",
    worker_engine: str = "cpu",
) -> NativeClusterHandle: ...
def py_start_worker(
    listen_addr: str = "127.0.0.1:0",
    engine: str = "auto",
    token: str | None = None,
    shared_root: str | None = None,
    output_root: str | None = None,
    scratch_dir: str | None = None,
) -> NativeWorkerServer: ...
def py_serve_worker_blocking(
    listen_addr: str = "0.0.0.0:7687",
    engine: str = "auto",
    token: str | None = None,
) -> None: ...
class NativeImportSource:
    @staticmethod
    def arrow(
        data: Any, src_col: str, dst_col: str,
        weight_col: str | None, timestamp_col: str | None,
        edge_type_col: str | None, edge_seq_id_col: str | None,
        directed: bool, num_nodes: int | None, retain_extra_properties: bool,
        chunk_nodes: int, cache_dir: str | None, cancellation: CancellationToken | None = None,
    ) -> NativeImportSource: ...
    @staticmethod
    def postgres(
        dsn: str, query: str, directed: bool, direct_node_ids: bool,
        num_nodes_hint: int | None, nodes_query: str | None,
        chunk_nodes: int, cache_dir: str | None, cancellation: CancellationToken | None = None,
    ) -> NativeImportSource: ...
    @staticmethod
    def catalog(path: str, format: str, chunk_nodes: int) -> NativeImportSource: ...
    @staticmethod
    def csv(
        csv_path: str, has_header: bool, delimiter: str, directed: bool,
        src_col: str | None, dst_col: str | None, weight_col: str | None,
        nodes_csv: str | None, node_col: str | None, nodes_has_header: bool,
        chunk_nodes: int, cache_dir: str | None, timestamp_col: str | None,
        cancellation: CancellationToken | None = None,
    ) -> NativeImportSource: ...
    def import_graph(
        self, mode: str, host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
    ) -> NativeGraph: ...
    def preflight(
        self, probe: str, max_probe_bytes: int, max_probe_rows: int, max_record_bytes: int,
        timeout_ms: int, host_limit_bytes: int | None, scratch_limit_bytes: int | None,
        target_op: str | None, algorithm: str | None = None, pg_plan_timeout_ms: int | None = None,
    ) -> str: ...

def py_import_edges(
    edges: list[tuple[int, int, float]],
    directed: bool = False,
    num_nodes: int | None = None,
) -> NativeGraph: ...
def py_import_temporal_edges(
    edges: list[tuple[int, int, float, int]],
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
def py_load_features_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    item_sep: str = "|",
    weighted_idf: bool = True,
    node_col: str | None = None,
    features_col: str | None = None,
    mode: str = "auto",
    tile_nodes: int = 250_000,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
) -> NativeFeatureSet: ...
def py_load_features_parquet(
    parquet_path: str,
    node_col: str | None = None,
    features_col: str | None = None,
    weighted_idf: bool = True,
    mode: str = "auto",
    tile_nodes: int = 250_000,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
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
def py_load_vectors_pg(dsn: str, query: str) -> NativeVectorSet: ...
def py_has_postgres_backend() -> bool: ...
def py_has_redb_backend() -> bool: ...
def py_has_object_store_backend() -> bool: ...
def py_import_graphar_uri(uri: str) -> NativeGraph: ...
def py_import_typed_edges(
    edges: list[tuple[int, int, float, int, int]],
    directed: bool = False,
    num_nodes: int | None = None,
    node_types: list[int] | None = None,
) -> NativeGraph: ...
def py_encode_roaring(nodes: list[int]) -> bytes: ...
def py_decode_roaring(roaring_bytes: bytes) -> list[int]: ...
def py_build_from_kernel(
    spec_json: str,
    nodes: Any = None,
    node_name_col: str | None = None,
    vectors: Any = None,
    vector_dim: int | None = None,
    sparse_features: NativeFeatureSet | None = None,
    num_nodes: int | None = None,
    engine: str | None = None,
    out_dir: str | None = None,
    work_dir: str | None = None,
) -> NativeGraph: ...
