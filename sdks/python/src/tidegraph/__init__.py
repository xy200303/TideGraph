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
from tidegraph._errors import (
    BackendUnavailableError,
    BackendUnsupportedError,
    InvalidArgumentError,
    IoError,
    TideGraphError,
    TideGraphRuntimeError,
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
    import_edges_bytes,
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

# Comes from the compiled module, so it needs no separate literal. A plain source checkout has no
# extension; importing the package still works and the first call raises with install instructions.
try:
    from tidegraph._native import __version__
except ImportError:
    __version__ = "0.0.0+no-native"

__all__ = [
    "BackendUnavailableError",
    "BackendUnsupportedError",
    "EngineName",
    "FeatureSet",
    "Graph",
    "InvalidArgumentError",
    "IoError",
    "RingCluster",
    "TideGraphError",
    "TideGraphRuntimeError",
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
    "import_edges_bytes",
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
