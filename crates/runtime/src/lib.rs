//! `tg-runtime`: Unified `Graph` / `FeatureSet` / `VectorSet` handles, pluggable [`BackendRegistry`]
//! dispatch, Ping-Pong out-of-core double-buffered streaming, and atomic checkpointing.

pub mod builtin;
pub mod checkpoint;
pub mod graph_handle;
pub mod implicit_graph;
pub mod viz;

pub use builtin::{ensure_builtin_backends, has_cuda_backend, has_gpu_backend, has_wgpu_backend};
pub use checkpoint::CheckpointManifest;
pub use graph_handle::{
    BuildOpts, CausalGraphResult, ContextGraphResult, DistributedFeatureBuilder, FeatureSet, Graph,
    VectorSet, build_from_kernel, build_from_kernel_on, compact_to_ipc, decode_roaring,
    encode_features_csr, encode_features_slice, encode_roaring, export_csv, export_graphar,
    export_html, export_html_with, export_ipc, export_node_labels_pg, export_node_scores_pg,
    export_pg, has_object_store_backend, has_postgres_backend, has_redb_backend, import_arrow,
    import_csr, import_csv, import_csv_with, import_edges, import_graphar, import_graphar_uri,
    import_ipc_mmap, import_pg, import_pg_with, import_temporal_edges, import_typed_edges,
    load_features_csv, load_features_csv_with, load_features_parquet, load_vectors,
    load_vectors_pg, register_distributed_builder, scan_csv, scan_csv_with, scan_features_csv,
    scan_features_csv_with, scan_features_parquet, scan_graphar, scan_ipc, scan_pg, scan_pg_with,
};
pub use implicit_graph::ImplicitGraph;
pub use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendInfo, BackendRegistry, BackendTier, BellmanFordResult,
    BinaryOp, CandidateBlocking, ColoringResult, CommunityResult, EdgeDirectionMode,
    EdgeKernelSpec, Engine, ErgmFitOpts, ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult,
    ErgmMethod, ErgmSimulateOpts, ErgmTerm, ErgmTermEstimate, HitsResult, ImplicitFeatureMap,
    ImplicitPprResult, KTrussResult, KernelExpr, KernelOp, KernelPlugin, LinkPredictionMetric,
    MatchingResult, MaxFlowResult, NodeFeatureTable, NodeSide, OpPrecision, PageRankResult,
    PropagateDirection, PropagateReduceOp, PropagateResult, PropagateSpec, QualityObjective,
    ShortestPath, SimilarityMode, Support, TopKHeapWorkspace, TriangleResult, TrussEdge,
    UNREACHABLE_HOP, UnaryOp, VectorPrecision, current_engine, global_registry, list_backends,
    list_backends_json, pop_scoped_engine, push_scoped_engine, register_analytics_plugin,
    register_kernel_plugin, reset_engine, resolve_engine, set_engine, set_engine_by_name,
    unregister_plugin, with_engine,
};
pub use tg_core::{
    ArrowEdgeOpts, CausalNode, CausalSubgraphOpts, CausalSubgraphResult, CausalTimeOrder,
    CompactionReport, ContextEdge, ContextNode, ContextSubgraphOpts, ContextSubgraphResult,
    DEFAULT_META_SPACE_ID, DeltaEdgeRecord, DeltaOverlay, GraphSnapshot, LocalMetaStore,
    ManagedSpaceInfo, MicroDeltaSegment, PgColKind, PgDeltaRow, PgEdgeOpts, RecordBatch,
    RemoteGraphArMeta, SnapshotRowScratch, SnapshotSpace, SnapshotWatermark, SpaceManager,
    UndirectedCsrView, causal_subgraph_catalog, causal_subgraph_snapshot, clear_memory_objects,
    context_subgraph_catalog, context_subgraph_snapshot, load_graphar_chunk_uri, put_memory_object,
    read_graphar_meta_uri, type_mask_allows,
};
pub use tg_kernels_cpu::{attach_computed_edge_attrs, build_from_kernel_cpu};
pub use viz::{
    Layout2D, VizOpts, compute_layout_forceatlas2, export_interactive_html, render_interactive_html,
};
