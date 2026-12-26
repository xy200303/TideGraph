//! # TideGraph (`tidegraph`)
//!
//! Unified Rust facade for the TideGraph all-scale graph computing and information mining engine.
//!
//! - **Pluggable CPU / GPU / Distributed backends**: Physical separation of `tg-kernels-cpu` /
//!   `tg-analytics-cpu`, optional `tg-kernels-gpu` / `tg-analytics-gpu` (`--features gpu`),
//!   Python `GraphScope` cluster bridge, and single-process `tg-distributed` worker mesh, all
//!   routed through [`BackendRegistry`].
//! - **Strict explicit-backend contract**: `Engine::Auto` routes locally across CPU/GPU by cost;
//!   explicit `"gpu"`, `"cuda"`, `"wgpu"`, `"graphscope"`, or `"distributed"` never silently
//!   downgrades to local CPU.

pub use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendInfo, BackendRegistry, BackendTier, BellmanFordResult,
    BinaryOp, BipartiteShardView, CandidateBlocking, ColoringResult, CommunityResult, CompiledExpr,
    DagShardView, EdgeDirectionMode, EdgeFeatureTable, EdgeKernelSpec, Engine, ErgmFitOpts,
    ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmMethod, ErgmSimulateOpts, ErgmTerm,
    ErgmTermEstimate, EvalContext, HitsResult, ImplicitFeatureMap, ImplicitPprResult, KTrussResult,
    KernelExpr, KernelOp, KernelPlugin, LinkPredictionMetric, MatchingResult, MaxFlowResult,
    NeighborCandidate, NodeFeatureTable, NodeSide, OpPrecision, OpaqueDeviceShard, PageRankResult,
    PartitionShardView, PropagateDirection, PropagateReduceOp, PropagateResult, PropagateSpec,
    QualityObjective, ShardComputePlugin, ShardPullMode, ShardPullOutput, ShortestPath,
    SimilarityMode, Support, SymShardView, TopKHeapWorkspace, TriangleResult, TrussEdge,
    UNREACHABLE_HOP, UnaryOp, VectorPrecision, compact_labels_inplace, current_engine,
    global_registry, list_backends, list_backends_json, pop_scoped_engine, push_scoped_engine,
    register_analytics_plugin, register_kernel_plugin, register_shard_plugin, reset_engine,
    resolve_engine, set_engine, set_engine_by_name, unregister_plugin, with_engine,
};
pub use tg_core::{
    ArrowCsrView, ArrowEdgeOpts, BipartiteFeatureSet, CausalNode, CausalSubgraphOpts,
    CausalSubgraphResult, CausalTimeOrder, CompactionReport, ContextEdge, ContextNode,
    ContextSubgraphOpts, ContextSubgraphResult, CsrChunk, CsrGraph, CsvEdgeOpts, CsvFeatureOpts,
    DEFAULT_META_SPACE_ID, DeltaEdgeRecord, DeltaOverlay, DenseVectorSet, DiskFeatureCatalog,
    DiskGraphCatalog, EntityTileShard, Error, GraphSnapshot, LocalMetaStore, ManagedSpaceInfo,
    MicroDeltaSegment, PgColKind, PgDeltaRow, PgEdgeOpts, RecordBatch, RemoteGraphArMeta, Result,
    SnapshotRowScratch, SnapshotSpace, SnapshotWatermark, SpaceManager, StreamingGraphArWriter,
    UndirectedCsrView, VectorTileShard, causal_subgraph_catalog, causal_subgraph_snapshot,
    clear_memory_objects, concat_record_batches, context_subgraph_catalog,
    context_subgraph_snapshot, load_graphar_chunk_uri, put_memory_object, read_graphar_meta_uri,
    type_mask_allows,
};
pub use tg_distributed::{
    ClusterHandle, ClusterOptions, DistributedClusterPlugin, GraphPartitionShard, InProcTransport,
    Partitioner, RangePartitioner, ReduceOp, TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL,
    TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT, TRAFFIC_MODEL_MULTILEVEL_LEIDEN,
    TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY, TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE, TrafficModel,
    Transport, TransportStats, VertexCut2DGrid, WORKER_EXCHANGE_CMD, WorkerServer, WorkerState,
    connect_cluster, connect_cluster_with_options, has_flight_transport,
    load_partition_shard_from_catalog, load_partition_shard_from_uri, register_inproc_cluster,
    register_inproc_cluster_with_engine,
};
pub use tg_model::{
    BackendCache, BackingKind, FeatureView, Fragment, GraphSchema, GraphStorageView, GraphView,
    PropertyDef, PropertyType,
};
pub use tg_runtime::{
    BuildOpts, CausalGraphResult, CheckpointManifest, ContextGraphResult,
    DistributedFeatureBuilder, FeatureSet, Graph, ImplicitGraph, Layout2D, VectorSet, VizOpts,
    build_from_kernel, build_from_kernel_on, compact_to_ipc, decode_roaring, encode_features_csr,
    encode_features_slice, encode_roaring, ensure_builtin_backends, export_csv, export_graphar,
    export_html, export_html_with, export_ipc, export_node_labels_pg, export_node_scores_pg,
    export_pg, has_cuda_backend, has_gpu_backend, has_object_store_backend, has_postgres_backend,
    has_redb_backend, has_wgpu_backend, import_arrow, import_csr, import_csv, import_csv_with,
    import_edges, import_graphar, import_graphar_uri, import_ipc_mmap, import_pg, import_pg_with,
    import_temporal_edges, import_typed_edges, load_features_csv, load_features_csv_with,
    load_features_parquet, load_vectors, load_vectors_pg, register_distributed_builder, scan_csv,
    scan_csv_with, scan_features_csv, scan_features_csv_with, scan_features_parquet, scan_graphar,
    scan_ipc, scan_pg, scan_pg_with,
};
