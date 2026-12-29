"""Top-level `import_*`, `scan_*`, `export_*`, `load_*`, and `encode_*` entrypoints."""

from __future__ import annotations

import importlib
import json
from typing import TYPE_CHECKING, Any, Literal

from tidegraph._engine import native
from tidegraph.features import FeatureSet, VectorSet
from tidegraph.graph import Graph

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tidegraph._native import CancellationToken


def import_csv(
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
    timestamp_col: str | None = None,
    *,
    mode: Literal["auto", "full", "lazy"] = "auto",
    chunk_nodes: int = 250_000,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
    scratch_limit_bytes: int | None = None,
    cancellation: CancellationToken | None = None,
) -> Graph:
    """Import CSV topology. Auto prefers full when the measured budgets allow it.

    Lazy may read the input to build an index. Explicit modes never switch loaders.
    """
    source = native.NativeImportSource.csv(
        csv_path, has_header, delimiter, directed, src_col, dst_col, weight_col,
        nodes_csv, node_col, nodes_has_header, chunk_nodes, cache_dir, timestamp_col, cancellation,
    )
    return Graph(source.import_graph(mode, host_limit_bytes, scratch_limit_bytes))


def preflight_import(
    path: str,
    *,
    format: Literal["csv", "graphar", "ipc"] = "csv",
    has_header: bool = True,
    delimiter: str = ",",
    directed: bool = False,
    src_col: str | None = None,
    dst_col: str | None = None,
    weight_col: str | None = None,
    nodes_csv: str | None = None,
    node_col: str | None = None,
    nodes_has_header: bool = True,
    timestamp_col: str | None = None,
    chunk_nodes: int | None = None,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
    scratch_limit_bytes: int | None = None,
    probe: Literal["metadata", "sample", "complete"] = "sample",
    max_probe_bytes: int = 4_194_304,
    max_probe_rows: int = 100_000,
    max_record_bytes: int = 1_048_576,
    timeout_ms: int = 2000,
    target_op: Literal["mst", "bfs_batches", "wcc_batches", "pagerank_batches"] | None = None,
    algorithm: Literal["kruskal", "boruvka"] | None = None,
) -> dict[str, Any]:
    """Inspect a CSV, a GraphAr directory or an IPC prefix without writing a cache.

    Complete reads both CSV tables or the catalog index. The probe never reads
    catalog adjacency. Metadata alone cannot establish IPC counts.
    A target estimates memory for a resident CPU run. Only MST takes an algorithm.
    This estimate does not bind an execution engine or alter the import mode.
    """
    if format == "csv":
        source = native.NativeImportSource.csv(
            path, has_header, delimiter, directed, src_col, dst_col, weight_col,
            nodes_csv, node_col, nodes_has_header, 250_000 if chunk_nodes is None else chunk_nodes,
            cache_dir, timestamp_col,
        )
    else:
        if (
            directed or not has_header or delimiter != "," or not nodes_has_header
            or any(value is not None for value in (
                src_col, dst_col, weight_col, nodes_csv, node_col, timestamp_col, cache_dir,
            ))
        ):
            raise ValueError("CSV options require format='csv'")
        source = native.NativeImportSource.catalog(path, format, chunk_nodes or 0)
    raw = source.preflight(
        probe, max_probe_bytes, max_probe_rows, max_record_bytes, timeout_ms,
        host_limit_bytes, scratch_limit_bytes, target_op, algorithm,
    )
    return json.loads(raw)


def import_edges(
    edges: list[tuple[int, int, float]],
    directed: bool = False,
    num_nodes: int | None = None,
) -> Graph:
    return Graph(native.py_import_edges(edges, directed, num_nodes))


def import_temporal_edges(
    edges: list[tuple[int, int, float, int]],
    directed: bool = False,
    num_nodes: int | None = None,
) -> Graph:
    """Import timestamped `(src, dst, weight, timestamp_ms)` edges into an `InMemory` `Graph`."""
    return Graph(native.py_import_temporal_edges(edges, directed, num_nodes))


def import_typed_edges(
    edges: list[tuple[int, int, float, int, int]],
    directed: bool = False,
    num_nodes: int | None = None,
    node_types: list[int] | None = None,
) -> Graph:
    """Import typed provenance `(src, dst, weight, edge_type, edge_seq_id)` edges and optional
    per-vertex `node_types` into an `InMemory` `Graph`.
    """
    return Graph(native.py_import_typed_edges(edges, directed, num_nodes, node_types))


def import_graphar_uri(uri: str) -> Graph:
    """Import an Apache GraphAr Parquet directory directly from an object store URI
    (`s3://`, `oss://`, `cos://`, `http(s)://`, `file://`, `memory://`).
    """
    return Graph(native.py_import_graphar_uri(uri))


def _arrow_data(data: Any) -> Any:
    source = data
    if (
        not (hasattr(source, "__arrow_c_stream__") or hasattr(source, "__arrow_c_array__"))
        and type(source).__name__ == "DataFrame"
        and type(source).__module__.startswith("pandas")
    ):
        pa = importlib.import_module("pyarrow")
        source = pa.Table.from_pandas(source, preserve_index=False)
    return source


def import_arrow(
    data: Any,
    src_col: str = "src",
    dst_col: str = "dst",
    weight_col: str | None = None,
    timestamp_col: str | None = None,
    directed: bool = True,
    num_nodes: int | None = None,
    retain_extra_properties: bool = True,
    *,
    edge_type_col: str | None = None,
    edge_seq_id_col: str | None = None,
    chunk_nodes: int = 250_000,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
    scratch_limit_bytes: int | None = None,
    cancellation: CancellationToken | None = None,
    mode: Literal["auto", "full", "lazy"] = "auto",
) -> Graph:
    """Build a graph from an Arrow-compatible table or stream.

    For a forward-only reader, TG charges and processes one decoded page at
    a time. Auto can move buffered rows to disk during the read. Already loaded
    tables and inputs with selected property columns retain their batches.
    Use small batches at the producer to limit memory before admission.
    Lazy stores topology, weights and millisecond timestamps. It rejects
    requested properties, edge types and sequence IDs that it cannot preserve.
    """
    source = native.NativeImportSource.arrow(
        _arrow_data(data), src_col, dst_col, weight_col, timestamp_col,
        edge_type_col, edge_seq_id_col, directed, num_nodes, retain_extra_properties,
        chunk_nodes, cache_dir, cancellation,
    )
    return Graph(source.import_graph(mode, host_limit_bytes, scratch_limit_bytes))


def preflight_arrow(
    data: Any,
    src_col: str = "src",
    dst_col: str = "dst",
    weight_col: str | None = None,
    timestamp_col: str | None = None,
    directed: bool = True,
    num_nodes: int | None = None,
    retain_extra_properties: bool = True,
    *,
    edge_type_col: str | None = None,
    edge_seq_id_col: str | None = None,
    chunk_nodes: int = 250_000,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
    scratch_limit_bytes: int | None = None,
    cancellation: CancellationToken | None = None,
    target_op: Literal["mst", "bfs_batches", "wcc_batches", "pagerank_batches"] | None = None,
    algorithm: Literal["kruskal", "boruvka"] | None = None,
) -> dict[str, Any]:
    """Check all Arrow pages and graph budgets without writing files.

    Complete inspection consumes and retains all pages until return. Use a
    fresh reader for import. For large one-shot sources, call import_arrow
    directly to admit pages as they arrive.
    """
    source = native.NativeImportSource.arrow(
        _arrow_data(data), src_col, dst_col, weight_col, timestamp_col,
        edge_type_col, edge_seq_id_col, directed, num_nodes, retain_extra_properties,
        chunk_nodes, cache_dir, cancellation,
    )
    return json.loads(source.preflight(
        "complete", 0, 0, 0, 0, host_limit_bytes, scratch_limit_bytes, target_op, algorithm,
    ))


def import_edges_bytes(
    src: bytes,
    dst: bytes,
    weights: bytes | None = None,
    directed: bool = False,
    num_nodes: int | None = None,
) -> Graph:
    """Build a graph from little-endian `u32`/`f32` buffers instead of a Python tuple list.

    `numpy.asarray(src, dtype="<u4").tobytes()` and `array.array("I", src)` both fit, which avoids
    building one Python tuple per edge.
    """
    return Graph(native.py_import_edges_bytes(src, dst, weights, directed, num_nodes))


def import_csr(
    num_nodes: int,
    indptr: list[int],
    indices: list[int],
    weights: list[float],
) -> Graph:
    return Graph(native.py_import_csr(num_nodes, indptr, indices, weights))


def import_graphar(
    root_dir: str, *, mode: Literal["auto", "full", "lazy"] = "auto",
    host_limit_bytes: int | None = None,
) -> Graph:
    """Open a GraphAr directory. Keep all files immutable while mounted."""
    source = native.NativeImportSource.catalog(root_dir, "graphar", 0)
    return Graph(source.import_graph(mode, host_limit_bytes))


def import_ipc(
    ipc_path: str, *, mode: Literal["auto", "full", "lazy"] = "auto",
    chunk_nodes: int = 250_000, host_limit_bytes: int | None = None,
) -> Graph:
    """Open a TG IPC prefix. Lazy keeps the index and reads adjacency on demand."""
    source = native.NativeImportSource.catalog(ipc_path, "ipc", chunk_nodes)
    return Graph(source.import_graph(mode, host_limit_bytes))


def export_graphar(graph: Graph, root_dir: str, chunk_nodes: int = 250_000) -> None:
    graph.export_graphar(root_dir, chunk_nodes)


def export_ipc(graph: Graph, ipc_path: str) -> None:
    graph.export_ipc(ipc_path)


def export_csv(graph: Graph, csv_path: str, max_edges: int = 1_000) -> None:
    graph.export_csv(csv_path, max_edges)


def export_html(
    graph: Graph,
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
    """Pure zero-compute export of `graph` as a standalone Cosmos.gl
    (`@cosmos.gl/graph` WebGL2 GPU Nebula Atlas) HTML file.
    """
    return graph.export_html(
        html_path,
        title=title,
        coords=coords,
        communities=communities,
        node_scores=node_scores,
        max_nodes=max_nodes,
        max_edges=max_edges,
        dark_mode=dark_mode,
        open_browser=open_browser,
    )


def load_features_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    item_sep: str = "|",
    weighted_idf: bool = True,
    node_col: str | None = None,
    features_col: str | None = None,
    *,
    mode: Literal["auto", "full", "lazy"] = "auto",
    tile_nodes: int = 250_000,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
) -> FeatureSet:
    """Load sparse features. Lazy builds or reuses Arrow IPC tiles with a global IDF table."""
    return FeatureSet(
        native.py_load_features_csv(
            csv_path,
            has_header,
            delimiter,
            item_sep,
            weighted_idf,
            node_col,
            features_col,
            mode,
            tile_nodes,
            cache_dir,
            host_limit_bytes,
        )
    )


def load_features_parquet(
    parquet_path: str,
    node_col: str | None = None,
    features_col: str | None = None,
    weighted_idf: bool = True,
    *,
    mode: Literal["auto", "full", "lazy"] = "auto",
    tile_nodes: int = 250_000,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
) -> FeatureSet:
    """Load sparse features. Lazy builds or reuses Arrow IPC tiles with a global IDF table."""
    return FeatureSet(
        native.py_load_features_parquet(
            parquet_path,
            node_col,
            features_col,
            weighted_idf,
            mode,
            tile_nodes,
            cache_dir,
            host_limit_bytes,
        )
    )


def encode_features_slice(
    node_names: list[str],
    feature_sets: list[list[str]],
    weighted_idf: bool = True,
) -> FeatureSet:
    return FeatureSet(native.py_encode_features_slice(node_names, feature_sets, weighted_idf))


def load_vectors(
    flat_data: Sequence[float] | bytes,
    dim: int,
    node_names: list[str] | None = None,
) -> VectorSet:
    """Load `N x dim` row-major vectors.

    `flat_data` accepts any float sequence, or raw little-endian `f32` bytes for bulk loads:
    `numpy.asarray(matrix, dtype="<f4").tobytes()` skips the per-element conversion entirely.
    """
    return VectorSet(native.py_load_vectors(flat_data, dim, node_names))


def import_pg(
    dsn: str,
    query: str,
    *,
    mode: Literal["auto", "full", "lazy"] = "auto",
    directed: bool = True,
    direct_node_ids: bool = False,
    num_nodes_hint: int | None = None,
    nodes_query: str | None = None,
    chunk_nodes: int = 65_536,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
    scratch_limit_bytes: int | None = None,
    cancellation: CancellationToken | None = None,
) -> Graph:
    """Read one PostgreSQL snapshot. Auto may spill buffered rows without reissuing SQL."""
    source = native.NativeImportSource.postgres(
        dsn, query, directed, direct_node_ids, num_nodes_hint, nodes_query, chunk_nodes, cache_dir,
        cancellation,
    )
    return Graph(source.import_graph(mode, host_limit_bytes, scratch_limit_bytes))


def preflight_pg(
    dsn: str,
    query: str,
    *,
    directed: bool = True,
    direct_node_ids: bool = False,
    num_nodes_hint: int | None = None,
    nodes_query: str | None = None,
    chunk_nodes: int = 65_536,
    cache_dir: str | None = None,
    host_limit_bytes: int | None = None,
    scratch_limit_bytes: int | None = None,
    explain_timeout_ms: int | None = None,
    target_op: Literal["mst", "bfs_batches", "wcc_batches", "pagerank_batches"] | None = None,
    algorithm: Literal["kruskal", "boruvka"] | None = None,
) -> dict[str, Any]:
    """Inspect locally. A positive timeout opts into read-only EXPLAIN for trusted SQL."""
    source = native.NativeImportSource.postgres(
        dsn, query, directed, direct_node_ids, num_nodes_hint, nodes_query, chunk_nodes, cache_dir,
    )
    return json.loads(source.preflight(
        "metadata", 0, 0, 0, 0, host_limit_bytes, scratch_limit_bytes,
        target_op, algorithm, explain_timeout_ms,
    ))


def load_vectors_pg(dsn: str, query: str) -> VectorSet:
    """Stream `pgvector` (`vector` / `halfvec`) or `float4[]` / `float8[]` embeddings from
    PostgreSQL via binary `COPY` into an L2-normalized `VectorSet`.
    """
    return VectorSet(native.py_load_vectors_pg(dsn, query))


def export_pg(graph: Graph, dsn: str, table: str) -> int:
    """Bulk-write edges of `graph` into PostgreSQL `table` via binary `COPY FROM STDIN`."""
    return graph.export_pg(dsn, table)


def export_node_scores_pg(
    graph: Graph,
    dsn: str,
    table: str,
    scores: Sequence[float],
) -> int:
    """Bulk-write per-vertex float scores (`(node_id, score)`) into PostgreSQL `table`."""
    return graph.export_node_scores_pg(dsn, table, scores)


def export_node_labels_pg(
    graph: Graph,
    dsn: str,
    table: str,
    labels: Sequence[int],
) -> int:
    """Bulk-write per-vertex integer labels (`(node_id, label)`) into PostgreSQL `table`."""
    return graph.export_node_labels_pg(dsn, table, labels)


def has_postgres_backend() -> bool:
    """Return `True` when the native TideGraph extension was compiled with `--features postgres`."""
    return bool(native.py_has_postgres_backend())


def compact_to_ipc(graph: Graph, ipc_path: str) -> None:
    """Stream a single-pass linear merge of `graph` and pending delta mutations to Arrow IPC."""
    graph.compact_to_ipc(ipc_path)


def has_redb_backend() -> bool:
    """Return `True` when the native TideGraph extension was compiled with `--features redb`."""
    return bool(native.py_has_redb_backend())


def has_object_store_backend() -> bool:
    """Return `True` when the native extension was compiled with `--features object-store`."""
    return bool(native.py_has_object_store_backend())


def encode_roaring(nodes: Sequence[int]) -> bytes:
    """Serialize `u32` vertex IDs into standard portable 32-bit `RoaringBitmap` bytes,
    compatible with PostgreSQL `pg_roaringbitmap`, Go `roaring`, Python `pyroaring`, and `CRoaring`.
    """
    return bytes(native.py_encode_roaring([int(u) for u in nodes]))


def decode_roaring(roaring_bytes: bytes) -> list[int]:
    """Deserialize standard portable 32-bit `RoaringBitmap` bytes into sorted vertex IDs."""
    return [int(u) for u in native.py_decode_roaring(roaring_bytes)]

