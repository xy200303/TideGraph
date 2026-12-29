"""Unified dual-state `Graph` handle (`InMemory` CSR + `< 1 MB` `DiskScanned` out-of-core)."""

from __future__ import annotations

import importlib
import json
import webbrowser
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tidegraph.learning import NeighborSampler
from tidegraph.training import TrainingSnapshot, TrainingWriter

if TYPE_CHECKING:
    from tidegraph._engine import EngineName
    from tidegraph._native import ArrowRecordBatchView, BufferView, CancellationToken, NativeGraph
    from tidegraph.features import FeatureSet, VectorSet
    from tidegraph.programmable import (
        CompiledEdgeKernel,
        CompiledScalarKernel,
        EdgeDirection,
        PropagateDir,
        PropagateOutput,
        ReduceKind,
    )
    from tidegraph.training import TrainingRevision


LinkPredictionMetricName = Literal[
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "resource_allocation",
]


@dataclass(frozen=True, slots=True)
class SbmPair:
    """One unordered pair of groups, including within-group estimates."""

    left: int
    right: int
    possible_dyads: int
    observed_edges: int
    probability: float | None
    reason: Literal["no_dyads"] | None


@dataclass(frozen=True, slots=True)
class SbmFitOutput:
    """Group totals, estimates and observed execution from the Rust solver."""

    group_sizes: list[int]
    pairs: list[SbmPair]
    possible_dyads: int
    observed_edges: int
    execution: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TriangleStats:
    """Triangle counts and local/global clustering metrics returned by `Graph.triangles()`."""

    total_triangles: int
    per_node_triangles: list[int]
    local_clustering: list[float]
    average_clustering: float
    transitivity: float


@dataclass(frozen=True, slots=True)
class BellmanFordOutput:
    """Negative-weight single-source shortest paths and reachable negative-cycle indicator."""

    has_negative_cycle: bool
    distances: list[float]
    predecessors: list[int]


@dataclass(frozen=True, slots=True)
class MaxFlowOutput:
    """Maximum `s-t` flow value and minimum `s-t` cut source-side vertex membership."""

    max_flow: float
    source_partition: list[bool]


@dataclass(frozen=True, slots=True)
class TrussEdgeInfo:
    """Undirected edge `(src < dst)` annotated with its maximum `k`-truss level (`>= 2`)."""

    src: int
    dst: int
    trussness: int


@dataclass(frozen=True, slots=True)
class KTrussOutput:
    """Wang-Cheng triangle-support K-Truss edge decomposition output."""

    max_truss: int
    edges: list[TrussEdgeInfo]


@dataclass(frozen=True, slots=True)
class ColoringOutput:
    """Welsh-Powell greedy vertex coloring assignment (`0..num_colors-1`)."""

    num_colors: int
    colors: list[int]


@dataclass(frozen=True, slots=True)
class MatchingOutput:
    """General-graph Edmonds Blossom maximum-weight matching output."""

    total_weight: float
    pairs: list[tuple[int, int, float]]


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
    def logical_num_edges(self) -> int:
        """Count each relationship once, including repeated edges and loops."""
        return int(self._graph.logical_num_edges)

    @property
    def num_self_loops(self) -> int:
        """Count each self-loop, including multiple loops on the same vertex."""
        return int(self._graph.num_self_loops)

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
        return self._graph.degrees()

    def degree_histogram(self) -> list[int]:
        return self._graph.degree_histogram()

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

    def csr_views(self) -> tuple[BufferView, BufferView, BufferView]:
        """Return true zero-copy `(indptr, indices, weights)` `BufferView` handles implementing
        `__array_interface__` (`np.asarray`), `__dlpack__` (`torch.from_dlpack`), and
        `__arrow_c_array__` (`pyarrow.array`, `polars.Series`).
        """
        return self._graph.csr_views()

    def timestamps_view(self) -> BufferView | None:
        """Return a zero-copy `Int64` millisecond timestamp `BufferView` (`len == num_edges`),
        or `None` when no edge timestamps are attached.
        """
        return self._graph.timestamps_view()

    def host_memory_usage(self) -> dict[str, int]:
        """Snapshot the shared worker budget for this graph.

        Reserved bytes include the resident subset. The peak covers all TG
        reservations since this budget was created. OS and training framework
        allocations outside TG are excluded.
        """
        reserved, resident, peak = self._graph.host_memory_usage()
        return {"reserved_bytes": reserved, "resident_bytes": resident, "peak_bytes": peak}

    def edge_index_view(self) -> BufferView:
        """Allocate int64 source and target rows in CSR order (16 bytes per entry).

        DLPack shares the resulting CPU buffer. Keep it read-only while shared.
        """
        return self._graph.edge_index_view()

    def to_scipy_csr(self) -> Any:
        """Construct a `scipy.sparse.csr_array` (or `csr_matrix`) over zero-copy NumPy CSR views."""
        np = importlib.import_module("numpy")
        sp = importlib.import_module("scipy.sparse")
        ip_view, idx_view, wt_view = self.csr_views()
        indptr = np.asarray(ip_view)
        indices = np.asarray(idx_view)
        weights = np.asarray(wt_view)
        n = self.num_nodes
        ctor = getattr(sp, "csr_array", sp.csr_matrix)
        return ctor((weights, indices, indptr), shape=(n, n))

    def training_writer(
        self,
        root: str | Path,
        revision: TrainingRevision,
        *,
        cancellation: CancellationToken | None = None,
    ) -> TrainingWriter:
        """Begin an immutable, partitioned training revision on a local filesystem."""
        from tidegraph._native import NativeTrainingWriter

        return TrainingWriter(
            NativeTrainingWriter(self._graph, root, revision.to_json(), cancellation)
        )

    def restore_training(
        self,
        root: str | Path,
        checkpoint: str,
        *,
        model_checkpoint: int,
        cancellation: CancellationToken | None = None,
    ) -> TrainingSnapshot:
        """Verify this graph and the exact version stored alongside the model."""
        from tidegraph._native import NativeTrainingSnapshot

        return TrainingSnapshot(
            NativeTrainingSnapshot(self._graph, root, checkpoint, model_checkpoint, cancellation)
        )

    def neighbor_sampler(
        self,
        fanouts: Sequence[int | None],
        *,
        direction: Literal["in", "out"] = "in",
        replacement: bool = False,
        cutoff_ms: int | None = None,
        random_seed: int = 0,
        max_bytes: int | None = None,
        cancellation: CancellationToken | None = None,
    ) -> NeighborSampler:
        """Pin this snapshot. None visits all eligible edges of a hop once.

        Time filtering includes edges at the cutoff. max_bytes caps the TG
        workspace per batch, in addition to the shared worker memory budget.
        """
        return NeighborSampler(
            self._graph.neighbor_sampler(
                list(fanouts),
                direction,
                replacement,
                cutoff_ms,
                random_seed,
                max_bytes,
                cancellation,
            )
        )

    def to_pyg_data(self, node_features: Any = None) -> Any:
        """Export a resident snapshot. Feature row i must belong to internal node i.

        The COO conversion allocates 16 bytes per stored entry. Weights and
        timestamps share the graph's CPU storage. Clone before modifying them.
        """
        if node_features is not None and len(node_features) != self.num_nodes:
            raise ValueError("expected one feature row per graph node, including isolated nodes")
        torch = importlib.import_module("torch")
        pyg_data = importlib.import_module("torch_geometric.data")
        nodes, index, weights, times = self._graph.pyg_views()
        kwargs: dict[str, Any] = {
            "x": node_features,
            "edge_index": torch.from_dlpack(index),
            "edge_weight": torch.from_dlpack(weights),
            "num_nodes": nodes,
        }
        if times is not None:
            kwargs["edge_time"] = torch.from_dlpack(times)
        return pyg_data.Data(**kwargs)

    @property
    def pending_delta_edges(self) -> int:
        """Number of uncompacted incremental delta upsert and tombstone entries buffered."""
        return int(self._graph.pending_delta_edges)

    @property
    def has_timestamps(self) -> bool:
        """Whether per-edge millisecond timestamps are attached to this graph."""
        return bool(self._graph.has_timestamps)

    def add_edges(self, edges: list[tuple[int, int, float]]) -> None:
        """Replace all occurrences at each endpoint pair in this graph."""
        self._graph.add_edges(edges)

    def add_temporal_edges(self, edges: list[tuple[int, int, float, int]]) -> None:
        """Replace each pair with one weighted, timestamped edge."""
        self._graph.add_temporal_edges(edges)

    def remove_edges(self, pairs: list[tuple[int, int]]) -> None:
        """Remove all occurrences of each endpoint pair."""
        self._graph.remove_edges(pairs)

    def remove_edges_by_id(self, ids: list[tuple[int, int, int]]) -> None:
        """Remove one edge per (source, destination, edge_seq_id) in one batch.

        Each ID must be nonzero and unique within its pair. Supply only one
        orientation for undirected graphs. An invalid target rejects the batch.
        """
        self._graph.remove_edges_by_id(ids)

    def compact_disk(
        self, ipc_path: str, *, cancellation: CancellationToken | None = None
    ) -> None:
        """Write a fresh IPC prefix and move this disk graph to the new files.

        Other readers keep their original views. A completed export belongs
        to the caller even if validation or installation later fails.
        """
        self._graph.compact_disk(ipc_path, cancellation=cancellation)

    def compact(self) -> None:
        """Explicitly compact buffered delta upserts and tombstones into the sorted base CSR."""
        self._graph.compact()

    def compact_to_ipc(self, ipc_path: str) -> None:
        """Write a new immutable IPC copy and keep the current graph unchanged."""
        self._graph.compact_to_ipc(ipc_path)

    def set_auto_compact_threshold(self, threshold_edges: int) -> None:
        """Set buffered delta entry threshold triggering automatic CSR compaction."""
        self._graph.set_auto_compact_threshold(threshold_edges)

    def filter_nodes_roaring(self, roaring_bytes: bytes) -> Graph:
        """Extract induced subgraph over vertices present in standard portable `RoaringBitmap`
        bytes (`roaring_bytes`), avoiding full compaction on `DeltaOverlay` and pruning `scan_*`.
        """
        return Graph(self._graph.filter_nodes_roaring(roaring_bytes))

    def subgraph_roaring(
        self,
        seeds: Sequence[int],
        roaring_bytes: bytes,
        hops: int = 1,
    ) -> Graph:
        """Extract `hops`-hop neighborhood around `seeds` restricted strictly to `roaring_bytes`."""
        return Graph(
            self._graph.subgraph_roaring([int(s) for s in seeds], roaring_bytes, int(hops))
        )

    def bfs_roaring(self, source: int, roaring_bytes: bytes) -> list[int]:
        """BFS hop distances (`0..num_nodes`, `0xFFFFFFFF` if unreachable or outside mask)."""
        return [int(d) for d in self._graph.bfs_roaring(int(source), roaring_bytes)]

    def pagerank_roaring(
        self,
        roaring_bytes: bytes,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]:
        """Zero-copy PageRank restricted strictly to `roaring_bytes` (`0.0` outside mask)."""
        return [
            float(s)
            for s in self._graph.pagerank_roaring(roaring_bytes, alpha, max_iters, tol_l1)
        ]

    def ppr_roaring(
        self,
        seeds: Sequence[int],
        roaring_bytes: bytes,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]:
        """Zero-copy Personalized PageRank from `seeds` restricted strictly to `roaring_bytes`."""
        return [
            float(s)
            for s in self._graph.ppr_roaring(
                [int(u) for u in seeds],
                roaring_bytes,
                alpha,
                max_iters,
                tol_l1,
            )
        ]

    def leiden_roaring(
        self,
        roaring_bytes: bytes,
        resolution: float = 1.0,
    ) -> tuple[list[int], float]:
        """Leiden community detection restricted to `roaring_bytes` (`0xFFFFFFFF` outside mask)."""
        labels, mod = self._graph.leiden_roaring(roaring_bytes, resolution)
        return [int(c) for c in labels], float(mod)

    def edge_timestamp_ms(self, src: int, dst: int) -> int | None:
        """Query millisecond timestamp of edge `(src, dst)`."""
        val = self._graph.edge_timestamp_ms(src, dst)
        return None if val is None else int(val)

    def filter_time_window(self, min_ts_ms: int, max_ts_ms: int) -> Graph:
        """Retain only edges whose millisecond timestamp falls inside `[min_ts_ms, max_ts_ms]`."""
        return Graph(self._graph.filter_time_window(min_ts_ms, max_ts_ms))

    def set_node_properties(self, data: Any | None) -> None:
        """Attach or clear an Arrow vertex property table (`num_rows == num_nodes`)."""
        self._graph.set_node_properties(data)

    def set_edge_properties(self, data: Any | None) -> None:
        """Attach or clear an Arrow edge property table (`num_rows == num_edges`)."""
        self._graph.set_edge_properties(data)

    def node_properties(self) -> ArrowRecordBatchView | None:
        """Return attached vertex properties as a zero-copy `ArrowRecordBatchView`."""
        return self._graph.node_properties()

    def edge_properties(self) -> ArrowRecordBatchView | None:
        """Return attached edge properties as a zero-copy `ArrowRecordBatchView`."""
        return self._graph.edge_properties()

    def node_names(self) -> list[str] | None:
        """Return canonical `0..N-1` vertex ID names loaded from CSV or GraphAr, if present."""
        names = self._graph.node_names()
        return None if names is None else list(names)

    def export_graphar(self, root_dir: str, chunk_nodes: int = 250_000) -> None:
        """Create a new GraphAr directory with an independent output chunk size."""
        self._graph.export_graphar(root_dir, chunk_nodes)

    def export_ipc(self, ipc_path: str) -> None:
        """Write topology and scalar columns. Use a fresh prefix for each snapshot."""
        self._graph.export_ipc(ipc_path)

    def export_csv(self, csv_path: str, max_edges: int = 1_000) -> None:
        """Create a new CSV with up to max_edges stored entries, highest weight first.

        Ties follow ascending source and destination IDs. Undirected non-loops
        contribute both directions. Use GraphAr for a complete property snapshot.
        """
        self._graph.export_csv(csv_path, max_edges)

    def export_pg(self, dsn: str, table: str) -> int:
        """Bulk-write graph edges (`(src, dst[, weight])`) into PostgreSQL via binary `COPY`."""
        return int(self._graph.export_pg(dsn, table))

    def export_node_scores_pg(self, dsn: str, table: str, scores: Sequence[float]) -> int:
        """Bulk-write per-vertex float scores (`(node_id, score)`) into PostgreSQL `table`."""
        return int(self._graph.export_node_scores_pg(dsn, table, list(scores)))

    def export_node_labels_pg(self, dsn: str, table: str, labels: Sequence[int]) -> int:
        """Bulk-write per-vertex integer labels (`(node_id, label)`) into PostgreSQL `table`."""
        return int(self._graph.export_node_labels_pg(dsn, table, list(labels)))

    def layout_forceatlas2(
        self,
        iterations: int = 120,
        communities: Sequence[int] | None = None,
    ) -> tuple[list[float], list[float]]:
        """Explicitly compute 2D Barnes-Hut ForceAtlas2 `(x, y)` coordinates in `[-1.0, 1.0]`."""
        comm_list = None if communities is None else [int(c) for c in communities]
        xs, ys = self._graph.layout_forceatlas2(iterations, comm_list)
        return list(xs), list(ys)

    def to_html(
        self,
        *,
        title: str = "TideGraph Network Explorer",
        coords: tuple[Sequence[float], Sequence[float]] | None = None,
        communities: Sequence[int] | None = None,
        node_scores: Sequence[float] | None = None,
        max_nodes: int = 100_000,
        max_edges: int = 500_000,
        dark_mode: bool = True,
    ) -> str:
        """Pure zero-compute serialization of this graph into a standalone Cosmos.gl
        (`@cosmos.gl/graph` WebGL2 GPU Nebula Atlas) interactive HTML string.

        Does not execute hidden community detection, centrality, or layout iterations:
        only attaches `coords`, `communities`, or `node_scores` explicitly passed by the caller.
        """
        coords_arg = (
            None
            if coords is None
            else ([float(x) for x in coords[0]], [float(y) for y in coords[1]])
        )
        comm_arg = None if communities is None else [int(c) for c in communities]
        score_arg = None if node_scores is None else [float(s) for s in node_scores]
        return self._graph.to_html(
            title,
            coords_arg,
            comm_arg,
            score_arg,
            max_nodes,
            max_edges,
            dark_mode,
        )

    def export_html(
        self,
        html_path: str,
        *,
        title: str = "TideGraph Network Explorer",
        coords: tuple[Sequence[float], Sequence[float]] | None = None,
        communities: Sequence[int] | None = None,
        node_scores: Sequence[float] | None = None,
        max_nodes: int = 100_000,
        max_edges: int = 500_000,
        dark_mode: bool = True,
        open_browser: bool = False,
    ) -> str:
        """Pure zero-compute export of this graph into a standalone Cosmos.gl
        (`@cosmos.gl/graph` WebGL2 GPU Nebula Atlas) interactive HTML file, optionally opening it in
        the default browser (`open_browser=True`).

        Does not execute hidden community detection, centrality, or layout iterations:
        only serializes the graph topology and any `coords`, `communities`, or `node_scores`
        explicitly passed by the caller.
        """
        coords_arg = (
            None
            if coords is None
            else ([float(x) for x in coords[0]], [float(y) for y in coords[1]])
        )
        comm_arg = None if communities is None else [int(c) for c in communities]
        score_arg = None if node_scores is None else [float(s) for s in node_scores]
        self._graph.export_html(
            html_path,
            title,
            coords_arg,
            comm_arg,
            score_arg,
            max_nodes,
            max_edges,
            dark_mode,
        )
        resolved = str(Path(html_path).resolve())
        if open_browser:
            webbrowser.open(Path(resolved).as_uri())
        return resolved

    def to_cosmograph(
        self,
        *,
        coords: tuple[Sequence[float], Sequence[float]] | None = None,
        communities: Sequence[int] | None = None,
        node_scores: Sequence[float] | None = None,
        max_edges: int | None = None,
        **cosmo_kwargs: Any,
    ) -> Any:
        """Construct an interactive Jupyter `cosmograph.cosmo` widget directly from this graph
        (zero algorithm execution; requires optional `pip install cosmograph`).
        """
        try:
            cosmo_mod = importlib.import_module("cosmograph")
        except ModuleNotFoundError as exc:
            msg = (
                "Graph.to_cosmograph() requires optional package 'cosmograph' "
                "(`pip install cosmograph`), or use `g.export_html('net.html')` for "
                "standalone browser Cosmograph HTML export."
            )
            raise ModuleNotFoundError(msg) from exc

        pd = importlib.import_module("pandas")
        np = importlib.import_module("numpy")

        n = self.num_nodes
        if communities is not None and len(communities) != n:
            raise ValueError(f"communities length ({len(communities)}) must equal num_nodes ({n})")
        if node_scores is not None and len(node_scores) != n:
            raise ValueError(f"node_scores length ({len(node_scores)}) must equal num_nodes ({n})")
        if coords is not None and (len(coords[0]) != n or len(coords[1]) != n):
            raise ValueError(f"coords lengths must equal num_nodes ({n})")

        names = self.node_names()
        labels = names if names is not None else [f"#{i}" for i in range(n)]
        degrees = self.degrees()
        point_cols: dict[str, Any] = {
            "id": np.arange(n, dtype=np.uint32),
            "label": labels,
            "degree": np.asarray(degrees, dtype=np.uint32),
        }
        defaults: dict[str, Any] = {
            "point_id_by": "id",
            "point_label_by": "label",
            "point_size_by": "degree",
            "link_source_by": "source",
            "link_target_by": "target",
            "link_weight_by": "weight",
        }
        if communities is not None:
            point_cols["community"] = [f"C{int(c)}" for c in communities]
            defaults["point_color_by"] = "community"
            defaults["point_cluster_by"] = "community"
        if node_scores is not None:
            point_cols["score"] = np.asarray(node_scores, dtype=np.float32)
            defaults["point_size_by"] = "score"
        if coords is not None:
            point_cols["x"] = np.asarray(coords[0], dtype=np.float32)
            point_cols["y"] = np.asarray(coords[1], dtype=np.float32)
            defaults["point_x_by"] = "x"
            defaults["point_y_by"] = "y"

        if not self.is_disk_scanned:
            ip_view, idx_view, wt_view = self.csr_views()
            indptr = np.asarray(ip_view)
            dst_arr = np.asarray(idx_view)
            wt_arr = np.asarray(wt_view)
            row_counts = np.diff(indptr)
            src_arr = np.repeat(np.arange(n, dtype=np.uint32), row_counts)
            if not self.is_directed:
                mask = src_arr <= dst_arr
                src_arr = src_arr[mask]
                dst_arr = dst_arr[mask]
                wt_arr = wt_arr[mask]
            if max_edges is not None and len(src_arr) > max_edges:
                src_arr = src_arr[:max_edges]
                dst_arr = dst_arr[:max_edges]
                wt_arr = wt_arr[:max_edges]
        else:
            edge_cap = 500_000 if max_edges is None else max_edges
            src_list: list[int] = []
            dst_list: list[int] = []
            wt_list: list[float] = []
            directed = self.is_directed
            for u in range(n):
                if len(src_list) >= edge_cap:
                    break
                nbrs, wts = self.neighbors(u)
                for v, w in zip(nbrs, wts, strict=False):
                    if directed or u <= v:
                        src_list.append(u)
                        dst_list.append(v)
                        wt_list.append(w)
                        if len(src_list) >= edge_cap:
                            break
            src_arr = np.asarray(src_list, dtype=np.uint32)
            dst_arr = np.asarray(dst_list, dtype=np.uint32)
            wt_arr = np.asarray(wt_list, dtype=np.float32)

        points_df = pd.DataFrame(point_cols)
        links_df = pd.DataFrame({"source": src_arr, "target": dst_arr, "weight": wt_arr})
        defaults.update(cosmo_kwargs)
        return cosmo_mod.cosmo(points=points_df, links=links_df, **defaults)

    # Centrality Family
    def degree_centrality(
        self,
        weighted: bool = False,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.degree_centrality(weighted, engine)

    def eigenvector_centrality(
        self,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.eigenvector_centrality(max_iters, tol, engine)

    def katz_centrality(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.katz_centrality(alpha, beta, max_iters, tol, engine)

    def pagerank(
        self,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.pagerank(alpha, max_iters, tol_l1, engine)

    def pagerank_view(
        self,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> BufferView:
        """Borrow the float32 result via NumPy or Arrow until its last view is released."""
        return self._graph.pagerank_view(alpha, max_iters, tol_l1, engine)

    def explain_pagerank_batches(
        self,
        *,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Plan score and accumulator storage before scanning edges."""
        return json.loads(
            self._graph.explain_pagerank_batches_json(
                alpha=alpha,
                max_iters=max_iters,
                tol_l1=tol_l1,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                chunk_cache_limit_bytes=chunk_cache_limit_bytes,
            )
        )

    def pagerank_batches(
        self,
        visit: Callable[[int, list[float]], object],
        *,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
        cancellation: CancellationToken | None = None,
    ) -> dict[str, Any]:
        """Deliver final scores in node order, at most 1,024 scores per callback.

        The caller owns each list. Callback errors stop delivery. Cancellation
        raises InterruptedError. Check work.converged before publishing results.
        """
        return json.loads(
            self._graph.pagerank_batches_json(
                visit,
                alpha=alpha,
                max_iters=max_iters,
                tol_l1=tol_l1,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                chunk_cache_limit_bytes=chunk_cache_limit_bytes,
                cancellation=cancellation,
            )
        )

    def ppr(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.ppr(seeds, alpha, max_iters, tol_l1, engine)

    def ppr_view(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> BufferView:
        """Borrow the float32 result via NumPy or Arrow until its last view is released."""
        return self._graph.ppr_view(seeds, alpha, max_iters, tol_l1, engine)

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
        """Brandes betweenness centrality (`k_samples=None` exact; `K` sampled pivots)."""
        return self._graph.betweenness_centrality(k_samples, normalized, engine)

    def closeness_centrality(
        self,
        k_samples: int | None = None,
        engine: EngineName | None = None,
    ) -> list[float]:
        """Wasserman-Faust closeness centrality (`k_samples=None` exact; `K` sampled pivots)."""
        return self._graph.closeness_centrality(k_samples, engine)

    def harmonic_centrality(
        self,
        k_samples: int | None = None,
        engine: EngineName | None = None,
    ) -> list[float]:
        """Harmonic centrality (`k_samples=None` exact; `K` sampled pivots)."""
        return self._graph.harmonic_centrality(k_samples, engine)

    # Traversal, Connectivity, Trees & Community
    def bfs(self, source: int, engine: EngineName | None = None) -> list[int]:
        return self._graph.bfs(source, engine)

    def explain_bfs_batches(
        self,
        source: int,
        *,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Plan a bounded BFS. By default block reuse starts on a backward step.

        Set chunk_cache_limit_bytes to zero for one window or a positive limit
        to allow reuse from the first block.
        """
        return json.loads(
            self._graph.explain_bfs_batches_json(
                source,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                chunk_cache_limit_bytes=chunk_cache_limit_bytes,
            )
        )

    def bfs_batches(
        self,
        source: int,
        visit: Callable[[int, list[int]], object],
        *,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
        cancellation: CancellationToken | None = None,
    ) -> dict[str, Any]:
        """Call visit(first_node, distances) for ordered batches of at most 1024 nodes.

        Unreachable nodes have distance 2**32 - 1. Raising stops delivery and removes
        scratch files. The caller owns retained lists. Returns the plan and I/O counters.
        Cancellation during traversal or delivery raises InterruptedError.
        """
        return json.loads(
            self._graph.bfs_batches_json(
                source,
                visit,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                chunk_cache_limit_bytes=chunk_cache_limit_bytes,
                cancellation=cancellation,
            )
        )

    def explain_wcc_batches(
        self,
        *,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Plan one pass over the edges and report the selected parent storage."""
        return json.loads(
            self._graph.explain_wcc_batches_json(
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
            )
        )

    def wcc_batches(
        self,
        visit: Callable[[int, list[int]], object],
        *,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        cancellation: CancellationToken | None = None,
    ) -> dict[str, Any]:
        """Deliver dense component labels in node order, up to 1024 per call.

        Raising in visit stops delivery. The caller owns retained Python lists.
        """
        return json.loads(
            self._graph.wcc_batches_json(
                visit,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                cancellation=cancellation,
            )
        )

    def sssp(
        self,
        source: int,
        delta: float = 0.5,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.sssp(source, delta, engine)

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
        return self._graph.wcc(engine)

    def scc(self, engine: EngineName | None = None) -> list[int]:
        return self._graph.scc(engine)

    def toposort(self, engine: EngineName | None = None) -> list[int]:
        return self._graph.toposort(engine)

    def mst(
        self,
        *,
        algorithm: Literal["boruvka", "kruskal"] | None = None,
        engine: EngineName | None = None,
    ) -> list[tuple[int, int, float]]:
        """Minimum spanning forest of the undirected projection. Defaults to Boruvka."""
        edges, _ = self._graph.mst_run(algorithm=algorithm, engine=engine)
        return edges

    def mst_with_report(
        self,
        *,
        algorithm: Literal["boruvka", "kruskal"] | None = None,
        engine: EngineName | None = None,
    ) -> tuple[list[tuple[int, int, float]], dict[str, Any]]:
        """Return the forest and its execution report from a single solver call."""
        edges, raw = self._graph.mst_run(algorithm=algorithm, engine=engine, report=True)
        if raw is None:
            raise RuntimeError("missing MST execution report")
        return edges, json.loads(raw)

    def explain_mst(
        self,
        *,
        algorithm: Literal["boruvka", "kruskal"] | None = None,
        engine: EngineName | None = None,
    ) -> dict[str, Any]:
        """Describe the selected MST implementation and extra host memory in bytes."""
        return json.loads(self._graph.explain_mst_json(algorithm=algorithm, engine=engine))

    def articulation_points(self, engine: EngineName | None = None) -> list[int]:
        return self._graph.articulation_points(engine)

    def bridges(self, engine: EngineName | None = None) -> list[tuple[int, int]]:
        return [(int(u), int(v)) for (u, v) in self._graph.bridges(engine)]

    def leiden(
        self,
        resolution: float = 1.0,
        objective: Literal["modularity", "cpm"] = "modularity",
        engine: EngineName | None = None,
    ) -> tuple[list[int], float]:
        """Heuristic Leiden community detection (NP-hard objective; connected clusters)."""
        labels, score = self._graph.leiden(resolution, objective, engine)
        return list(labels), float(score)

    def louvain(
        self,
        resolution: float = 1.0,
        engine: EngineName | None = None,
    ) -> tuple[list[int], float]:
        """Heuristic multi-level Louvain modularity clustering."""
        labels, score = self._graph.louvain(resolution, engine)
        return list(labels), float(score)

    def lpa(
        self,
        max_iters: int = 30,
        engine: EngineName | None = None,
    ) -> tuple[list[int], int]:
        """Heuristic weighted Label Propagation community clustering."""
        return self._graph.lpa(max_iters, engine)

    def k_core(self, engine: EngineName | None = None) -> list[int]:
        return self._graph.k_core(engine)

    def triangles(self, engine: EngineName | None = None) -> TriangleStats:
        total, per_node, local_cc, avg_cc, trans = self._graph.triangles(engine)
        return TriangleStats(
            total_triangles=total,
            per_node_triangles=per_node,
            local_clustering=local_cc,
            average_clustering=avg_cc,
            transitivity=trans,
        )

    def clustering_coefficient(
        self,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.clustering_coefficient(engine)

    def bellman_ford(
        self,
        source: int,
        engine: EngineName | None = None,
    ) -> BellmanFordOutput:
        has_neg, dists, preds = self._graph.bellman_ford(source, engine)
        return BellmanFordOutput(
            has_negative_cycle=bool(has_neg),
            distances=list(dists),
            predecessors=list(preds),
        )

    def k_shortest_paths(
        self,
        source: int,
        target: int,
        k: int = 5,
        engine: EngineName | None = None,
    ) -> list[tuple[float, list[int]]]:
        raw = self._graph.k_shortest_paths(source, target, k, engine)
        return [(float(d), list(nodes)) for (d, nodes) in raw]

    def find_cycle(
        self,
        source: int | None = None,
        engine: EngineName | None = None,
    ) -> list[int] | None:
        cyc = self._graph.find_cycle(source, engine)
        return None if cyc is None else list(cyc)

    def max_flow(
        self,
        source: int,
        sink: int,
        engine: EngineName | None = None,
    ) -> MaxFlowOutput:
        flow, part = self._graph.max_flow(source, sink, engine)
        return MaxFlowOutput(
            max_flow=float(flow),
            source_partition=[bool(b) for b in part],
        )

    def k_truss(
        self,
        engine: EngineName | None = None,
    ) -> KTrussOutput:
        max_truss, edges = self._graph.k_truss(engine)
        return KTrussOutput(
            max_truss=int(max_truss),
            edges=[
                TrussEdgeInfo(src=int(u), dst=int(v), trussness=int(tr))
                for (u, v, tr) in edges
            ],
        )

    def greedy_coloring(
        self,
        engine: EngineName | None = None,
    ) -> ColoringOutput:
        """Welsh-Powell greedy vertex coloring (heuristic upper bound `num_colors >= chi(G)`)."""
        num_colors, colors = self._graph.greedy_coloring(engine)
        return ColoringOutput(
            num_colors=int(num_colors),
            colors=list(colors),
        )

    def link_prediction(
        self,
        pairs: Sequence[tuple[int, int]],
        metric: LinkPredictionMetricName = "adamic_adar",
        engine: EngineName | None = None,
    ) -> list[float]:
        norm_pairs = [(int(u), int(v)) for (u, v) in pairs]
        return self._graph.link_prediction(norm_pairs, metric, engine)

    def max_weight_matching(
        self,
        max_cardinality: bool = False,
        engine: EngineName | None = None,
    ) -> MatchingOutput:
        total_w, pairs = self._graph.max_weight_matching(max_cardinality, engine)
        return MatchingOutput(
            total_weight=float(total_w),
            pairs=[(int(u), int(v), float(w)) for (u, v, w) in pairs],
        )

    def steiner_tree(
        self,
        terminals: Sequence[int],
        engine: EngineName | None = None,
    ) -> list[tuple[int, int, float]]:
        """Kou-Markowsky-Berman `2(1 - 1/|L|)`-approximation Steiner Tree over `terminals`
        (general graph Steiner Tree is NP-hard; returns a bounded-ratio approximate tree)."""
        norm_terms = [int(t) for t in terminals]
        raw = self._graph.steiner_tree(norm_terms, engine)
        return [(int(u), int(v), float(w)) for (u, v, w) in raw]

    def sbm_fit(
        self,
        labels: Sequence[int],
        *,
        group_count: int,
        method: Literal["analytic_mle"],
        engine: EngineName | None = None,
        cancellation: CancellationToken | None = None,
    ) -> SbmFitOutput:
        """Fit a fully observed Bernoulli SBM on a simple undirected graph.

        Supply one zero-based group per internal node ID, including isolates.
        Empty groups are allowed. A pair with no eligible dyads has probability None.
        The result has group_count * (group_count + 1) / 2 cells.
        """
        raw = self._graph.sbm_fit_json(labels, group_count, method, engine, cancellation)
        values = json.loads(raw)
        values["pairs"] = [SbmPair(**pair) for pair in values["pairs"]]
        return SbmFitOutput(**values)

    def ergm_fit(
        self,
        terms: Sequence[str | Mapping[str, Any]],
        *,
        method: Literal["mple", "mcmc_mle"],
        neg_sample_ratio: int = 0,
        bootstrap_reps: int = 0,
        max_iters: int = 50,
        tol: float = 1e-7,
        l2_penalty: float = 0.0,
        mcmc_phases: int = 6,
        mcmc_burn_in: int = 20_000,
        mcmc_samples: int = 2_048,
        mcmc_interval: int = 64,
        mcmc_chains: int = 8,
        seed: int = 42,
        engine: EngineName | None = None,
    ) -> ErgmFitOutput:
        """Fit an Exponential Random Graph Model (`ERGM`, `statistical_estimator`).

        Choose `method="mple"` or `method="mcmc_mle"`. MPLE evaluates all dyads
        by default, including during MCMC initialization. A positive ratio permits
        sampling. Covering all non-edges still yields an exact MPLE fit.
        """
        norm_terms: list[str | dict[str, Any]] = [
            dict(t) if isinstance(t, Mapping) else str(t) for t in terms
        ]
        payload: dict[str, Any] = {
            "terms": norm_terms,
            "method": method,
            "neg_sample_ratio": int(neg_sample_ratio),
            "bootstrap_reps": int(bootstrap_reps),
            "max_iters": int(max_iters),
            "tol": float(tol),
            "l2_penalty": float(l2_penalty),
            "mcmc_phases": int(mcmc_phases),
            "mcmc_burn_in": int(mcmc_burn_in),
            "mcmc_samples": int(mcmc_samples),
            "mcmc_interval": int(mcmc_interval),
            "mcmc_chains": int(mcmc_chains),
            "seed": int(seed),
        }
        raw_json = self._graph.ergm_fit_json(json.dumps(payload), engine)
        data = json.loads(raw_json)
        return ErgmFitOutput(
            method_used=str(data["method_used"]),
            is_approximate=bool(data["is_approximate"]),
            precision_note=str(data["precision_note"]),
            estimates=[
                ErgmTermResult(
                    name=str(item["name"]),
                    theta=float(item["theta"]),
                    std_error=float(item["std_error"]),
                    z_score=float(item["z_score"]),
                    p_value=float(item["p_value"]),
                    observed_stat=float(item["observed_stat"]),
                    mcmc_t_ratio=(
                        None
                        if item.get("mcmc_t_ratio") is None
                        else float(item["mcmc_t_ratio"])
                    ),
                    mcmc_lag1_autocorr=(
                        None
                        if item.get("mcmc_lag1_autocorr") is None
                        else float(item["mcmc_lag1_autocorr"])
                    ),
                    mcmc_ess=(
                        None
                        if item.get("mcmc_ess") is None
                        else float(item["mcmc_ess"])
                    ),
                )
                for item in data["estimates"]
            ],
            covariance=[float(v) for v in data["covariance"]],
            log_likelihood=float(data["log_likelihood"]),
            aic=float(data["aic"]),
            bic=float(data["bic"]),
            num_nodes=int(data["num_nodes"]),
            num_edges=int(data["num_edges"]),
            evaluated_dyads=int(data["evaluated_dyads"]),
            iterations=int(data["iterations"]),
            converged=bool(data["converged"]),
            degeneracy_warning=bool(data["degeneracy_warning"]),
            terms_spec=tuple(norm_terms),
        )

    def ergm_simulate(
        self,
        terms: ErgmFitOutput | Sequence[str | Mapping[str, Any]],
        theta: Sequence[float] | None = None,
        *,
        burn_in: int = 25_000,
        start_from_observed: bool = False,
        seed: int = 42,
        engine: EngineName | None = None,
    ) -> Graph:
        """Simulate a binary simple `Graph` from an Exponential Random Graph Model via
        Tie-No-Tie (`TNT`) Metropolis-Hastings MCMC (`statistical_estimator`).

        Accepts either `(terms, theta=[...])` or a fitted `ErgmFitOutput` directly.
        """
        norm_terms, eff_theta = _unpack_ergm_terms_and_theta(
            terms,
            theta,
            "ergm_simulate",
        )
        payload: dict[str, Any] = {
            "terms": norm_terms,
            "theta": eff_theta,
            "burn_in": int(burn_in),
            "start_from_observed": bool(start_from_observed),
            "seed": int(seed),
        }
        return Graph(self._graph.ergm_simulate_json(json.dumps(payload), engine))

    def ergm_gof(
        self,
        terms: ErgmFitOutput | Sequence[str | Mapping[str, Any]],
        theta: Sequence[float] | None = None,
        *,
        nsim: int = 100,
        burn_in: int = 20_000,
        interval: int = 512,
        mcmc_chains: int = 8,
        max_degree_bin: int = 16,
        max_esp_bin: int = 12,
        max_distance_bin: int = 10,
        include_distance: bool = True,
        distance_pivots: int = 0,
        start_from_observed: bool = False,
        seed: int = 42,
        engine: EngineName | None = None,
    ) -> ErgmGofOutput:
        """Run parallel Tie-No-Tie (`TNT`) Monte Carlo Goodness-of-Fit (`GOF`) diagnostics
        comparing observed model terms, degree distribution, edgewise shared partners (`ESP`),
        and geodesic shortest-path distances against `nsim` simulated ERGM networks.

        Accepts either a fitted `ErgmFitOutput` directly (`g.ergm_gof(fit, nsim=100)`) or
        explicit `(terms, theta=[...])`.
        """
        norm_terms, eff_theta = _unpack_ergm_terms_and_theta(terms, theta, "ergm_gof")
        payload: dict[str, Any] = {
            "terms": norm_terms,
            "theta": eff_theta,
            "nsim": int(nsim),
            "burn_in": int(burn_in),
            "interval": int(interval),
            "mcmc_chains": int(mcmc_chains),
            "max_degree_bin": int(max_degree_bin),
            "max_esp_bin": int(max_esp_bin),
            "max_distance_bin": int(max_distance_bin),
            "include_distance": bool(include_distance),
            "distance_pivots": int(distance_pivots),
            "start_from_observed": bool(start_from_observed),
            "seed": int(seed),
        }
        raw_json = self._graph.ergm_gof_json(json.dumps(payload), engine)
        data = json.loads(raw_json)
        return ErgmGofOutput(
            nsim=int(data["nsim"]),
            burn_in=int(data["burn_in"]),
            interval=int(data["interval"]),
            num_nodes=int(data["num_nodes"]),
            num_edges=int(data["num_edges"]),
            is_directed=bool(data["is_directed"]),
            is_approximate=bool(data["is_approximate"]),
            precision_note=str(data["precision_note"]),
            max_model_abs_t_ratio=float(data["max_model_abs_t_ratio"]),
            min_p_value=float(data["min_p_value"]),
            pass_rate_05=float(data["pass_rate_05"]),
            bins=[
                ErgmGofBin(
                    category=str(b["category"]),
                    label=str(b["label"]),
                    bin_index=int(b["bin_index"]),
                    observed=float(b["observed"]),
                    sim_mean=float(b["sim_mean"]),
                    sim_sd=float(b["sim_sd"]),
                    sim_min=float(b["sim_min"]),
                    sim_q025=float(b["sim_q025"]),
                    sim_median=float(b["sim_median"]),
                    sim_q975=float(b["sim_q975"]),
                    sim_max=float(b["sim_max"]),
                    z_score=float(b["z_score"]),
                    p_value=float(b["p_value"]),
                )
                for b in data["bins"]
            ],
        )

    def map_edges(
        self,
        kernel: CompiledEdgeKernel | Callable[..., Any] | Mapping[str, Any] | str,
        *,
        nodes: Any = None,
        node_name_col: str | None = None,
        vectors: VectorSet | Any = None,
        vector_dim: int | None = None,
        sparse_features: FeatureSet | None = None,
        top_k: int = 0,
        threshold_tau: float = -3.402823e38,
        direction: EdgeDirection = "forward",
        engine: EngineName | None = None,
    ) -> Graph:
        """Two-stage `O(|E|)` edge refinement: reweights, filters, re-orients, Top-K prunes,
        and computes new Arrow `edge_properties` over existing graph edges."""
        from tidegraph.programmable import (
            CompiledEdgeKernel,
            edge_kernel,
            mapping_to_dict,
            unpack_vectors_arg,
        )

        if isinstance(kernel, str):
            spec_json = kernel
        elif isinstance(kernel, Mapping):
            spec_json = json.dumps(mapping_to_dict(kernel))
        else:
            compiled = kernel if isinstance(kernel, CompiledEdgeKernel) else edge_kernel(kernel)
            spec_json = json.dumps(
                compiled.to_spec_dict(
                    top_k=top_k,
                    threshold_tau=threshold_tau,
                    direction=direction,
                )
            )
        raw_vecs, eff_dim = unpack_vectors_arg(vectors, vector_dim)
        raw_fs = sparse_features.native_handle if sparse_features is not None else None
        return Graph(
            self._graph.map_edges_kernel(
                spec_json,
                nodes,
                node_name_col,
                raw_vecs,
                eff_dim,
                raw_fs,
                engine,
            )
        )

    def propagate(
        self,
        init_state: Sequence[float] | Any,
        *,
        message: CompiledScalarKernel | Callable[..., Any] | Mapping[str, Any],
        reduce: ReduceKind = "sum",
        update: CompiledScalarKernel | Callable[..., Any] | Mapping[str, Any] | None = None,
        active: CompiledScalarKernel | Callable[..., Any] | Mapping[str, Any] | None = None,
        direction: PropagateDir = "out_to_in",
        channels: int | None = None,
        nodes: Any = None,
        node_name_col: str | None = None,
        vectors: VectorSet | Any = None,
        vector_dim: int | None = None,
        sparse_features: FeatureSet | None = None,
        max_iters: int = 30,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> PropagateOutput:
        """Synchronous programmable message passing / generalized semirings across
        CPU InMemory, `< 1 MB` Out-of-Core, physical GPU WGSL shaders, and Distributed workers."""
        from tidegraph.programmable import (
            CompiledScalarKernel,
            PropagateOutput,
            mapping_to_dict,
            message_kernel,
            unpack_vectors_arg,
            update_kernel,
        )

        raw_init, inferred_c = unpack_vectors_arg(init_state, channels)
        eff_channels = max(int(inferred_c if inferred_c is not None else (channels or 1)), 1)

        active_expr: dict[str, Any] | None = None
        if isinstance(message, Mapping):
            msg_expr: dict[str, Any] = mapping_to_dict(message)
        else:
            cm = message if isinstance(message, CompiledScalarKernel) else message_kernel(message)
            msg_expr = cm.expr
            if cm.where_expr is not None:
                active_expr = cm.where_expr

        if active is not None:
            if isinstance(active, Mapping):
                act_ir: dict[str, Any] = mapping_to_dict(active)
            else:
                ca = active if isinstance(active, CompiledScalarKernel) else message_kernel(active)
                act_ir = ca.expr
            active_expr = (
                act_ir
                if active_expr is None
                else {"op": "binary", "func": "and", "lhs": active_expr, "rhs": act_ir}
            )

        if update is None:
            upd_expr: dict[str, Any] = {"op": "agg"}
        elif isinstance(update, Mapping):
            upd_expr = mapping_to_dict(update)
        else:
            cu = update if isinstance(update, CompiledScalarKernel) else update_kernel(update)
            upd_expr = cu.expr

        empty_init: list[float] = []
        spec_dict: dict[str, Any] = {
            "channels": eff_channels,
            "init_state": empty_init,
            "direction": direction,
            "active_expr": active_expr,
            "ir_version": 1,
            "message_expr": msg_expr,
            "reduce_op": reduce,
            "update_expr": upd_expr,
            "max_iters": max(int(max_iters), 1),
            "tol_l1": float(tol_l1),
        }
        raw_vecs, eff_dim = unpack_vectors_arg(vectors, vector_dim)
        raw_fs = sparse_features.native_handle if sparse_features is not None else None
        states, out_c, iters, res = self._graph.propagate_kernel(
            json.dumps(spec_dict),
            raw_init,
            eff_channels,
            nodes,
            node_name_col,
            raw_vecs,
            eff_dim,
            raw_fs,
            engine,
        )
        return PropagateOutput(
            states=list(states),
            channels=int(out_c),
            iterations=int(iters),
            residual_l1=float(res),
        )

    def add_typed_edges(self, edges: Sequence[tuple[int, int, float, int, int]]) -> None:
        """Insert or update `(src, dst, weight, edge_type, edge_seq_id)` edges via DeltaOverlay."""
        self._graph.add_typed_edges(
            [(int(u), int(v), float(w), int(et), int(seq)) for (u, v, w, et, seq) in edges]
        )

    def set_node_types(self, updates: Sequence[tuple[int, int]]) -> None:
        """Assign compact 16-bit ontology vertex types `(node_id, node_type)`."""
        self._graph.set_node_types([(int(u), int(nt)) for (u, nt) in updates])

    def node_type(self, node_id: int) -> int:
        """Return the compact 16-bit vertex ontology type (`0` if unset)."""
        return int(self._graph.node_type(int(node_id)))

    def context_subgraph(
        self,
        anchors: Sequence[tuple[int, float] | int],
        *,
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
        causal_order: Literal["none", "non_decreasing", "strictly_increasing"] = "none",
        max_hop_lag_ms: int | None = None,
        engine: EngineName | None = None,
    ) -> ContextSubgraphOutput:
        """Extract a bounded GraphRAG core subgraph (heuristic: `eps`-truncated local forward-push
        approximate PPR, hub damping, greedy multi-anchor bridges, and Roaring/ontology masks).
        """
        norm_anchors: list[tuple[int, float]] = [
            (int(a[0]), float(a[1])) if isinstance(a, tuple) else (int(a), 1.0)
            for a in anchors
        ]
        raw_nodes, raw_edges, sub = self._graph.context_subgraph(
            norm_anchors,
            alpha=float(alpha),
            eps=float(eps),
            degree_penalty=float(degree_penalty),
            reverse_weight_scale=float(reverse_weight_scale),
            max_nodes=int(max_nodes),
            max_edges=int(max_edges),
            max_hops=int(max_hops),
            bridge_anchors=bool(bridge_anchors),
            node_type_mask=int(node_type_mask),
            edge_type_mask=int(edge_type_mask),
            roaring_mask=roaring_mask,
            time_half_life_ms=time_half_life_ms,
            reference_ts_ms=reference_ts_ms,
            time_window_ms=time_window_ms,
            causal_order=causal_order,
            max_hop_lag_ms=max_hop_lag_ms,
            engine=engine,
        )
        return ContextSubgraphOutput(
            nodes=[
                ContextNodeInfo(
                    node_id=int(nid),
                    external_id=ext,
                    node_type=int(nt),
                    anchor_score=float(asc),
                    ppr_score=float(psc),
                    fused_score=float(fsc),
                    hop=int(hop),
                    is_anchor=bool(ia),
                    is_bridge=bool(ib),
                )
                for (nid, ext, nt, asc, psc, fsc, hop, ia, ib) in raw_nodes
            ],
            edges=[
                ContextEdgeInfo(
                    src=int(s),
                    dst=int(d),
                    weight=float(w),
                    edge_type=int(et),
                    edge_seq_id=int(seq),
                    timestamp_ms=ts,
                    is_bridge=bool(ib),
                )
                for (s, d, w, et, seq, ts, ib) in raw_edges
            ],
            subgraph=Graph(sub),
        )

    def causal_subgraph(
        self,
        seeds: Sequence[tuple[int, int | None] | int],
        *,
        max_hops: int = 4,
        max_nodes: int = 64,
        max_edges: int = 192,
        order: Literal["non_decreasing", "strictly_increasing"] = "non_decreasing",
        time_window_ms: tuple[int, int] | None = None,
        max_hop_lag_ms: int | None = None,
        node_type_mask: int = 0,
        edge_type_mask: int = 0,
        roaring_mask: bytes | None = None,
        engine: EngineName | None = None,
    ) -> CausalSubgraphOutput:
        """Extract a cross-hop monotonic temporal causal subgraph (`t_{k+1} >= t_k` or `>`)."""
        norm_seeds: list[tuple[int, int | None]] = [
            (int(s[0]), int(s[1]) if s[1] is not None else None)
            if isinstance(s, tuple)
            else (int(s), None)
            for s in seeds
        ]
        raw_nodes, raw_edges, sub = self._graph.causal_subgraph(
            norm_seeds,
            max_hops=int(max_hops),
            max_nodes=int(max_nodes),
            max_edges=int(max_edges),
            order=order,
            time_window_ms=time_window_ms,
            max_hop_lag_ms=max_hop_lag_ms,
            node_type_mask=int(node_type_mask),
            edge_type_mask=int(edge_type_mask),
            roaring_mask=roaring_mask,
            engine=engine,
        )
        return CausalSubgraphOutput(
            nodes=[
                CausalNodeInfo(
                    node_id=int(nid),
                    external_id=ext,
                    node_type=int(nt),
                    earliest_arrival_ts_ms=ts,
                    hop=int(hop),
                )
                for (nid, ext, nt, ts, hop) in raw_nodes
            ],
            edges=[
                ContextEdgeInfo(
                    src=int(s),
                    dst=int(d),
                    weight=float(w),
                    edge_type=int(et),
                    edge_seq_id=int(seq),
                    timestamp_ms=ts,
                    is_bridge=bool(ib),
                )
                for (s, d, w, et, seq, ts, ib) in raw_edges
            ],
            subgraph=Graph(sub),
        )


@dataclass(frozen=True, slots=True)
class ContextNodeInfo:
    node_id: int
    external_id: str | None
    node_type: int
    anchor_score: float
    ppr_score: float
    fused_score: float
    hop: int
    is_anchor: bool
    is_bridge: bool


@dataclass(frozen=True, slots=True)
class ContextEdgeInfo:
    src: int
    dst: int
    weight: float
    edge_type: int
    edge_seq_id: int
    timestamp_ms: int | None
    is_bridge: bool


@dataclass(frozen=True, slots=True)
class ContextSubgraphOutput:
    nodes: list[ContextNodeInfo]
    edges: list[ContextEdgeInfo]
    subgraph: Graph


@dataclass(frozen=True, slots=True)
class CausalNodeInfo:
    node_id: int
    external_id: str | None
    node_type: int
    earliest_arrival_ts_ms: int | None
    hop: int


@dataclass(frozen=True, slots=True)
class CausalSubgraphOutput:
    nodes: list[CausalNodeInfo]
    edges: list[ContextEdgeInfo]
    subgraph: Graph


@dataclass(frozen=True, slots=True)
class ErgmTermResult:
    name: str
    theta: float
    std_error: float
    z_score: float
    p_value: float
    observed_stat: float
    mcmc_t_ratio: float | None
    mcmc_lag1_autocorr: float | None = None
    mcmc_ess: float | None = None


@dataclass(frozen=True, slots=True)
class ErgmFitOutput:
    method_used: str
    is_approximate: bool
    precision_note: str
    estimates: list[ErgmTermResult]
    covariance: list[float]
    log_likelihood: float
    aic: float
    bic: float
    num_nodes: int
    num_edges: int
    evaluated_dyads: int
    iterations: int
    converged: bool
    degeneracy_warning: bool
    terms_spec: tuple[str | dict[str, Any], ...] = ()

    def summary_text(self) -> str:
        """Format an R `summary(fit)`-style parameter and MCMC diagnostic table."""
        lines = [
            f"ERGM Fit ({self.method_used}) | N={self.num_nodes}, E={self.num_edges}, "
            f"dyads={self.evaluated_dyads}",
            f"logLik={self.log_likelihood:.4f} | AIC={self.aic:.4f} | BIC={self.bic:.4f} | "
            f"converged={self.converged} | degeneracy_warning={self.degeneracy_warning}",
            f"{'Term':<20} {'Estimate':>10} {'Std.Err':>10} {'Z':>8} "
            f"{'p-value':>10} {'t-ratio':>9} {'Lag1':>7} {'ESS':>8}",
            "-" * 88,
        ]
        for e in self.estimates:
            tr_s = "-" if e.mcmc_t_ratio is None else f"{e.mcmc_t_ratio:+.3f}"
            l1_s = "-" if e.mcmc_lag1_autocorr is None else f"{e.mcmc_lag1_autocorr:+.3f}"
            ess_s = "-" if e.mcmc_ess is None else f"{e.mcmc_ess:.0f}"
            lines.append(
                f"{e.name:<20} {e.theta:>+10.4f} {e.std_error:>10.4f} {e.z_score:>+8.2f} "
                f"{e.p_value:>10.4g} {tr_s:>9} {l1_s:>7} {ess_s:>8}"
            )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ErgmGofBin:
    category: str
    label: str
    bin_index: int
    observed: float
    sim_mean: float
    sim_sd: float
    sim_min: float
    sim_q025: float
    sim_median: float
    sim_q975: float
    sim_max: float
    z_score: float
    p_value: float


@dataclass(frozen=True, slots=True)
class ErgmGofOutput:
    nsim: int
    burn_in: int
    interval: int
    num_nodes: int
    num_edges: int
    is_directed: bool
    is_approximate: bool
    precision_note: str
    max_model_abs_t_ratio: float
    min_p_value: float
    pass_rate_05: float
    bins: list[ErgmGofBin]

    def summary_text(self) -> str:
        """Format an R `summary(gof(fit))`-style Goodness-of-Fit diagnostic table."""
        lines = [
            f"ERGM Goodness-of-Fit (nsim={self.nsim}, N={self.num_nodes}, E={self.num_edges}) | "
            f"pass_rate(p>=0.05)={self.pass_rate_05 * 100.0:.1f}% | "
            f"min_p={self.min_p_value:.4f} | max_model_|t|={self.max_model_abs_t_ratio:.3f}",
            f"{'Category':<11} {'Stat':<16} {'Obs':>9} {'SimMean':>9} "
            f"{'2.5%':>8} {'97.5%':>8} {'MC p':>8}",
            "-" * 75,
        ]
        for b in self.bins:
            lines.append(
                f"{b.category:<11} {b.label:<16} {b.observed:>9.2f} {b.sim_mean:>9.2f} "
                f"{b.sim_q025:>8.2f} {b.sim_q975:>8.2f} {b.p_value:>8.4f}"
            )
        return "\n".join(lines)


def _unpack_ergm_terms_and_theta(
    terms_or_fit: ErgmFitOutput | Sequence[str | Mapping[str, Any]],
    theta: Sequence[float] | None,
    caller: str,
) -> tuple[list[str | dict[str, Any]], list[float]]:
    from tidegraph._errors import InvalidArgumentError

    if isinstance(terms_or_fit, ErgmFitOutput):
        if not terms_or_fit.terms_spec:
            raise InvalidArgumentError(
                f"{caller}: ErgmFitOutput has empty terms_spec; pass explicit (terms, theta)"
            )
        norm_terms: list[str | dict[str, Any]] = [
            dict(t) if isinstance(t, Mapping) else str(t)
            for t in terms_or_fit.terms_spec
        ]
        eff_theta = (
            [float(v) for v in theta]
            if theta is not None
            else [float(e.theta) for e in terms_or_fit.estimates]
        )
        return norm_terms, eff_theta
    if theta is None:
        raise InvalidArgumentError(
            f"{caller} requires `theta` when passing `terms` (or pass a fitted `ErgmFitOutput`)"
        )
    norm_terms = [
        dict(t) if isinstance(t, Mapping) else str(t) for t in terms_or_fit
    ]
    return norm_terms, [float(v) for v in theta]
