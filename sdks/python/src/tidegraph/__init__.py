"""TideGraph Python SDK: pluggable CPU/GPU/Distributed wrapper over the Rust engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tidegraph import backends
from tidegraph._engine import (
    BackendStatus,
    BuiltinEngineName,
    ClusterHandle,
    EngineName,
    WorkerServer,
    connect_cluster,
    current_engine,
    list_backends,
    register_backend,
    register_inproc_cluster,
    reset_engine,
    serve_worker,
    set_engine,
    start_worker,
    unregister_backend,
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
from tidegraph.graph import Graph, PropertyFilter, TriangleStats
from tidegraph.io import (
    encode_features_slice,
    export_csv,
    export_graphar,
    export_html,
    export_ipc,
    import_arrow,
    import_csr,
    import_csv,
    import_edges,
    import_edges_bytes,
    import_graphar,
    import_ipc_mmap,
    import_temporal_edges,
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
if TYPE_CHECKING:
    from tidegraph._native import ArrowRecordBatchView, BufferView, __version__
else:
    try:
        from tidegraph._native import ArrowRecordBatchView, BufferView, __version__
    except ImportError:
        ArrowRecordBatchView = None
        BufferView = None
        __version__ = "0.0.0+no-native"

__all__ = [
    "ArrowRecordBatchView",
    "BackendStatus",
    "BackendUnavailableError",
    "BackendUnsupportedError",
    "BufferView",
    "BuiltinEngineName",
    "ClusterHandle",
    "EngineName",
    "FeatureSet",
    "Graph",
    "InvalidArgumentError",
    "IoError",
    "PropertyFilter",
    "TideGraphError",
    "TideGraphRuntimeError",
    "TriangleStats",
    "VectorSet",
    "WorkerServer",
    "__version__",
    "backends",
    "connect_cluster",
    "current_engine",
    "encode_features_slice",
    "export_csv",
    "export_graphar",
    "export_html",
    "export_ipc",
    "import_arrow",
    "import_csr",
    "import_csv",
    "import_edges",
    "import_edges_bytes",
    "import_graphar",
    "import_ipc_mmap",
    "import_temporal_edges",
    "list_backends",
    "load_features_csv",
    "load_features_parquet",
    "load_vectors",
    "register_backend",
    "register_inproc_cluster",
    "reset_engine",
    "scan_csv",
    "scan_features_csv",
    "scan_features_parquet",
    "scan_graphar",
    "scan_ipc",
    "serve_worker",
    "set_engine",
    "start_worker",
    "unregister_backend",
    "use_engine",
]
