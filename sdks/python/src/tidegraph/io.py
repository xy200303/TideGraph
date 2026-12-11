"""Top-level `import_*`, `scan_*`, `export_*`, `load_*`, and `encode_*` entrypoints."""

from __future__ import annotations

from tidegraph._engine import native
from tidegraph.features import FeatureSet, VectorSet
from tidegraph.graph import Graph


def import_csv(
    csv_path: str,
    has_header: bool = True,
    delimiter: str = ",",
    directed: bool = False,
) -> Graph:
    return Graph(native.py_import_csv(csv_path, has_header, delimiter, directed))


def import_edges(
    edges: list[tuple[int, int, float]],
    directed: bool = False,
    num_nodes: int | None = None,
) -> Graph:
    return Graph(native.py_import_edges(edges, directed, num_nodes))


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
) -> FeatureSet:
    return FeatureSet(
        native.py_load_features_csv(csv_path, has_header, delimiter, item_sep, weighted_idf)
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
    flat_data: list[float],
    dim: int,
    node_names: list[str] | None = None,
) -> VectorSet:
    return VectorSet(native.py_load_vectors(flat_data, dim, node_names))
