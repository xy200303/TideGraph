"""Unified dual-state `Graph` handle (`InMemory` CSR + `< 1 MB` `DiskScanned` out-of-core)."""

from __future__ import annotations

import importlib
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tidegraph.graph.operators import GraphOperatorsMixin
from tidegraph.graph.statistics import GraphStatisticsMixin
from tidegraph.graph.subgraph import GraphSubgraphMixin
from tidegraph.learning import NeighborSampler
from tidegraph.training import TrainingSnapshot, TrainingWriter

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from tidegraph._engine import EngineName
    from tidegraph._native import (
        ArrowRecordBatchView,
        BufferView,
        CancellationToken,
        NativeGraph,
    )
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


class Graph(GraphOperatorsMixin, GraphSubgraphMixin, GraphStatisticsMixin):
    """Unified TideGraph handle transparently wrapping `InMemory` and `DiskScanned` topologies."""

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

    def edge_timestamp_ms(self, src: int, dst: int) -> int | None:
        """Query millisecond timestamp of edge `(src, dst)`."""
        val = self._graph.edge_timestamp_ms(src, dst)
        return None if val is None else int(val)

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
        """Two-stage `O(|E|)` edge refinement over existing graph edges."""
        from tidegraph.programmable import encode_map_edges_spec, unpack_vectors_arg

        spec_json = encode_map_edges_spec(
            kernel, top_k=top_k, threshold_tau=threshold_tau, direction=direction
        )
        raw_vecs, eff_dim = unpack_vectors_arg(vectors, vector_dim)
        raw_fs = sparse_features.native_handle if sparse_features is not None else None
        return Graph(
            self._graph.map_edges_kernel(
                spec_json, nodes, node_name_col, raw_vecs, eff_dim, raw_fs, engine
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
        """Synchronous programmable message passing / generalized semirings."""
        from tidegraph.programmable import run_propagate_kernel

        return run_propagate_kernel(
            self._graph,
            init_state,
            message=message,
            reduce=reduce,
            update=update,
            active=active,
            direction=direction,
            channels=channels,
            nodes=nodes,
            node_name_col=node_name_col,
            vectors=vectors,
            vector_dim=vector_dim,
            sparse_features=sparse_features,
            max_iters=max_iters,
            tol_l1=tol_l1,
            engine=engine,
        )
