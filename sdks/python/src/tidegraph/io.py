"""Top-level `import_*`, `scan_*`, `export_*`, `load_*`, and `encode_*` entrypoints."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from tidegraph._engine import native
from tidegraph.features import FeatureSet, VectorSet
from tidegraph.graph import Graph

if TYPE_CHECKING:
    from collections.abc import Sequence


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
) -> Graph:
    """Import an existing CSV/TSV edge list into memory, optionally selecting columns by name
    (`src_col`, `dst_col`, `weight_col`, `timestamp_col`) or attaching a vertex CSV
    (`nodes_csv`, `node_col`).
    """
    return Graph(
        native.py_import_csv(
            csv_path,
            has_header,
            delimiter,
            directed,
            src_col,
            dst_col,
            weight_col,
            nodes_csv,
            node_col,
            nodes_has_header,
            timestamp_col,
        )
    )


def scan_csv(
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
    timestamp_col: str | None = None,
) -> Graph:
    """Lazily mount a large CSV/TSV edge list via external 2-pass bucket-sorting into disk chunks
    (`< 1 MB` `DiskScanned` handle) for out-of-core streaming and on-demand local subgraphs.
    """
    return Graph(
        native.py_scan_csv(
            csv_path,
            has_header,
            delimiter,
            directed,
            src_col,
            dst_col,
            weight_col,
            nodes_csv,
            node_col,
            nodes_has_header,
            chunk_nodes,
            cache_dir,
            timestamp_col,
        )
    )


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


def import_arrow(
    data: Any,
    src_col: str = "src",
    dst_col: str = "dst",
    weight_col: str | None = None,
    timestamp_col: str | None = None,
    directed: bool = True,
    num_nodes: int | None = None,
    retain_extra_properties: bool = True,
) -> Graph:
    """Import an edge table zero-copy via the Apache Arrow PyCapsule Interface
    (`pyarrow.Table`, `RecordBatch`, `polars.DataFrame`, `duckdb`, or `pandas.DataFrame`).
    """
    source = data
    if (
        not (hasattr(source, "__arrow_c_stream__") or hasattr(source, "__arrow_c_array__"))
        and type(source).__name__ == "DataFrame"
        and type(source).__module__.startswith("pandas")
    ):
        pa = importlib.import_module("pyarrow")
        source = pa.Table.from_pandas(source, preserve_index=False)
    return Graph(
        native.py_import_arrow(
            source,
            src_col,
            dst_col,
            weight_col,
            timestamp_col,
            directed,
            num_nodes,
            retain_extra_properties,
        )
    )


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


def import_graphar(root_dir: str) -> Graph:
    return Graph(native.py_import_graphar(root_dir))


def import_ipc_mmap(ipc_path: str) -> Graph:
    return Graph(native.py_import_ipc_mmap(ipc_path))


def scan_graphar(root_dir: str) -> Graph:
    """Lazily mount an Apache GraphAr directory (`< 1 MB` RAM) for out-of-core streaming."""
    return Graph(native.py_scan_graphar(root_dir))


def scan_ipc(ipc_path: str, chunk_nodes: int = 250_000) -> Graph:
    """Lazily mount 64-byte aligned Arrow IPC graph files (`< 1 MB` RAM)."""
    return Graph(native.py_scan_ipc(ipc_path, chunk_nodes))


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
) -> FeatureSet:
    return FeatureSet(
        native.py_load_features_csv(
            csv_path,
            has_header,
            delimiter,
            item_sep,
            weighted_idf,
            node_col,
            features_col,
        )
    )


def scan_features_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    item_sep: str = "|",
    weighted_idf: bool = True,
    node_col: str | None = None,
    features_col: str | None = None,
    tile_nodes: int = 250_000,
    cache_dir: str | None = None,
) -> FeatureSet:
    """Lazily shard and rarity-encode a multi-gigabyte CSV feature table onto Arrow IPC disk tiles
    for out-of-core `build_jaccard`, `build_minhash`, and `implicit_ppr`.
    """
    return FeatureSet(
        native.py_scan_features_csv(
            csv_path,
            has_header,
            delimiter,
            item_sep,
            weighted_idf,
            node_col,
            features_col,
            tile_nodes,
            cache_dir,
        )
    )


def load_features_parquet(
    parquet_path: str,
    node_col: str,
    features_col: str,
    weighted_idf: bool = True,
) -> FeatureSet:
    return FeatureSet(
        native.py_load_features_parquet(parquet_path, node_col, features_col, weighted_idf)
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
    directed: bool = True,
    direct_node_ids: bool = False,
    num_nodes_hint: int | None = None,
    nodes_query: str | None = None,
) -> Graph:
    """Import a graph into memory from PostgreSQL via `COPY (<query>) TO STDOUT (FORMAT BINARY)`."""
    return Graph(
        native.py_import_pg(
            dsn,
            query,
            directed,
            direct_node_ids,
            num_nodes_hint,
            nodes_query,
        )
    )


def scan_pg(
    dsn: str,
    query: str,
    *,
    cache_dir: str | None = None,
    directed: bool = True,
    direct_node_ids: bool = False,
    num_nodes_hint: int | None = None,
    nodes_query: str | None = None,
    chunk_nodes: int = 65_536,
) -> Graph:
    """Stream a larger-than-RAM PostgreSQL edge query into an out-of-core `DiskScanned` `Graph`."""
    return Graph(
        native.py_scan_pg(
            dsn,
            query,
            cache_dir,
            directed,
            direct_node_ids,
            num_nodes_hint,
            nodes_query,
            chunk_nodes,
        )
    )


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

