"""TideGraph Python SDK: zero-`ctx`, zero-`to_gpu` unified wrapper over the Rust engine."""

from __future__ import annotations

from tidegraph._engine import (
    EngineName,
    RingCluster,
    connect_ring,
    reset_engine,
    set_engine,
    use_engine,
)
from tidegraph.features import FeatureSet, VectorSet
from tidegraph.graph import Graph, TriangleStats
from tidegraph.io import (
    encode_features_slice,
    export_csv,
    export_graphar,
    export_ipc,
    import_csr,
    import_csv,
    import_edges,
    import_graphar,
    import_ipc_mmap,
    load_features_csv,
    load_features_parquet,
    load_vectors,
    scan_csv,
    scan_features_csv,
    scan_features_parquet,
    scan_graphar,
    scan_ipc,
)

__version__ = "0.2.0"

__all__ = [
    "EngineName",
    "FeatureSet",
    "Graph",
    "RingCluster",
    "TriangleStats",
    "VectorSet",
    "__version__",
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
    "scan_csv",
    "scan_features_csv",
    "scan_features_parquet",
    "scan_graphar",
    "scan_ipc",
    "set_engine",
    "use_engine",
]
