"""Top-level `import_*`, `scan_*`, `export_*`, `load_*`, and `encode_*` entrypoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
) -> Graph:
    """Import an existing CSV/TSV edge list into memory, optionally selecting columns by name
    (`src_col`, `dst_col`, `weight_col`) or attaching a vertex CSV (`nodes_csv`, `node_col`).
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
        )
    )


def import_edges(
    edges: list[tuple[int, int, float]],
    directed: bool = False,
    num_nodes: int | None = None,
) -> Graph:
    return Graph(native.py_import_edges(edges, directed, num_nodes))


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
