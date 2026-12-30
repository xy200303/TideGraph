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

/// Version of the linked Rust engine, independent of the consumer package.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use tg_backend::bfs::BFS_CONTRACT_VERSION;
pub use tg_backend::mst::MST_CONTRACT_VERSION;
pub use tg_backend::pagerank::PAGERANK_CONTRACT_VERSION;
pub use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendInfo, BackendPlugins, BackendRegistration,
    BackendRegistry, BackendTier, BellmanFordResult, BetweennessStats, BfsEntry, BfsKernel,
    BfsWork, BinaryOp, BipartiteShardView, CandidateBlocking, CausalEntry, ColoringResult,
    CommunityResult, CompiledExpr, ContextEntry, ERGM_CONTRACT_VERSION, EdgeDirectionMode,
    EdgeFeatureTable, EdgeKernelSpec, Engine, EngineSource, EntityAllReduceHook, ErgmEntry,
    ErgmFitOpts, ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmKernel, ErgmMethod,
    ErgmSimulateOpts, ErgmTerm, ErgmTermEstimate, EvalContext, ForestEdge, HitsResult,
    Implementation, ImplicitFeatureMap, ImplicitPprResult, ImplicitPprStats, KTrussResult,
    KernelExpr, KernelOp, KernelPlugin, LinkPredictionMetric, MatchingResult, MaxFlowResult,
    MstAlgorithm, MstEntry, MstKernel, MstRun, NeighborCandidate, NodeFeatureTable, NodeSide,
    OpPrecision, OpaqueDeviceShard, PageRankResult, PartitionShardView, PropagateDirection,
    PropagateReduceOp, PropagateResult, PropagateSpec, QualityObjective, RegistrySnapshot,
    SBM_CONTRACT_VERSION, SbmEntry, SbmEstimates, SbmKernel, SbmMembership, SbmMethod, SbmPair,
    SbmUnavailable, ShardComputePlugin, ShardPullMode, ShardPullOutput, ShortestPath,
    SimilarityMode, SubgraphEntry, SubgraphView, Support, SymShardView, TopKHeapWorkspace,
    TopKInput, TopKLayout, TopKReceipt, TopKRequest, TriangleResult, TrussEdge, UNREACHABLE_HOP,
    UnaryOp, VectorPrecision, compact_labels_inplace, current_engine, pop_scoped_engine,
    push_scoped_engine, register_analytics_plugin, register_kernel_plugin, register_shard_plugin,
    reset_engine, resolve_engine, set_engine, set_engine_by_name, top_k_range, unregister_plugin,
    with_engine,
};
pub use tg_backend::{
    EdgeTile, MapEdgesEntry, RULE_IR_VERSION, RuleBlockEntry, RuleBlockKernel, RuleBlockPair,
    RuleInputs, RuleRows, RuleSpan, RuleStreamEntry, RuleWork,
};
pub use tg_backend::{
    PageRankEntry, PageRankKernel, PageRankParams, PageRankStorage, PageRankWork,
};
pub use tg_backend::{spectral, traversal};
pub use tg_core::ExecutionWork;
pub use tg_core::catalog::{
    ChunkIo, ChunkWindow, DEFAULT_CHUNK_CACHE_BYTES, EdgePage, EdgeScan, EdgeSweep,
    MaterializationPlan, RowSelection, SelectedRows,
};
pub use tg_core::workspace::{
    BlockIo, PAGE_NODES, PageIo, PageLayout, PriorityQueue, VertexPages, Workspace,
    WorkspaceBuffer, WorkspaceLease,
};
pub use tg_core::{
    ArrowCsrView, ArrowEdgeOpts, BipartiteFeatureSet, CancellationToken, CausalNode,
    CausalSubgraphOpts, CausalSubgraphResult, CausalTimeOrder, CompactionReport, ContextEdge,
    ContextNode, ContextSubgraphOpts, ContextSubgraphResult, CsrChunk, CsrGraph, CsvEdgeOpts,
    DEFAULT_META_SPACE_ID, DeltaEdgeRecord, DeltaKeys, DeltaOverlay, DenseVectorSet,
    DiskFeatureCatalog, DiskGraphCatalog, EdgeColumns, EdgeIdentity, EdgeTargets, EntityTileShard,
    Error, FeatureFormat, FeatureLoadOpts, GraphArPartition, GraphEdit, GraphSnapshot,
    IncomingCscIndex, LocalMetaStore, ManagedSpaceInfo, MicroDeltaSegment, NeighborPolicy,
    PartitionReceipt, PgColKind, PgDeltaRow, PgEdgeOpts, RecordBatch, RemoteGraphArMeta, Result,
    ResultBuffer, SealedPartition, SharedOutput, SnapshotRowScratch, SnapshotSpace,
    SnapshotWatermark, SpaceManager, StreamingGraphArWriter, UndirectedCsrView, VectorTileShard,
    causal_subgraph_catalog, causal_subgraph_snapshot, clear_memory_objects, concat_record_batches,
    context_subgraph_catalog, context_subgraph_snapshot, load_graphar_chunk_uri, put_memory_object,
    read_graphar_meta_uri, type_mask_allows,
};
pub use tg_core::{
    BudgetUsage, DEFAULT_MEMORY_WATERMARK_PCT, EdgeCounts, Reservation, Resource, ResourceBudget,
    process_budget,
};
pub use tg_core::{
    ByteRange, Headroom, ImportCosts, ImportStage, ProbeLimits, SourceStats, StopReason,
};
pub use tg_core::{CatalogSource, DEFAULT_IPC_CHUNK_NODES};
#[cfg(feature = "flight")]
pub use tg_distributed::remote;

pub use tg_distributed::{
    ClusterHandle, ClusterOptions, DistributedClusterPlugin, GraphPartitionShard, InProcTransport,
    MountStats, Partitioner, PullPartitioning, PullStats, RangePartitioner, ReduceOp,
    TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL, TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT,
    TRAFFIC_MODEL_MULTILEVEL_LEIDEN, TRAFFIC_MODEL_PARTITION_INSTALL,
    TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY, TRAFFIC_MODEL_REMOTE_BIPARTITE,
    TRAFFIC_MODEL_REMOTE_HITS, TRAFFIC_MODEL_REMOTE_NEIGHBORS, TRAFFIC_MODEL_REMOTE_PATHS,
    TRAFFIC_MODEL_REMOTE_PULL, TRAFFIC_MODEL_REMOTE_TOP_K, TRAFFIC_MODEL_REMOTE_TRIANGLES,
    TRAFFIC_MODEL_REMOTE_WCC, TRAFFIC_MODEL_SHARED_MOUNT, TRAFFIC_MODEL_SHARED_TOP_K,
    TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE, TopKStats, TrafficModel, Transport, TransportStats,
    VertexCut2DGrid, WORKER_EXCHANGE_CMD, WccStats, WorkerServer, WorkerState, WorkerStorage,
    connect_cluster, connect_cluster_with_options, has_flight_transport,
    load_partition_shard_from_catalog, load_partition_shard_from_uri, register_inproc_cluster,
    register_inproc_cluster_with_engine, register_inproc_cluster_with_pull_policy,
};
pub use tg_model::{
    BackendCache, BackingKind, CacheLayout, CacheScope, FeatureView, Fragment, GraphSchema,
    GraphStorageView, GraphView, PropertyDef, PropertyType,
};
pub use tg_runtime::{
    ArrowPages, ArrowStream, BatchCursor, BatchExecution, BatchOptions, BfsCursor, BfsExecution,
    BfsPlan, BuildOpts, CausalGraphResult, ContextGraphResult, DiskCompaction,
    DistributedFeatureBuilder, ErgmAccess, ErgmExecution, ErgmFitOutcome, ErgmGofOutcome,
    ErgmOptions, ErgmPlan, ErgmSimulateOutcome, ExecutionPlanner, FeatureSet, Graph, GraphSource,
    ImplicitGraph, ImportBudget, ImportReport, ImportTarget, JointPlan, JointResult, JointTask,
    KernelBinding, Layout2D, LoadMode, MinimumSpanningForest, MstAccess, MstExecution, MstOptions,
    MstPlan, PageRankCursor, PageRankExecution, PageRankPlan, PreflightOpts, Probe, RuleColumn,
    RulePageStats, SbmAccess, SbmExecution, SbmFitOptions, SbmFitResult, SbmGroups, SbmPlan,
    ScoredRows, TopKExecution, TopKPartition, TopKPlan, TopKSource, VectorSet, Verdict,
    VertexStorage, VizOpts, build_from_kernel, build_from_kernel_on, compact_to_ipc,
    decode_roaring, encode_features_csr, encode_features_slice, encode_roaring,
    ensure_builtin_backends, export_csv, export_graphar, export_html, export_html_with, export_ipc,
    export_node_labels_pg, export_node_scores_pg, export_pg, global_registry, has_cuda_backend,
    has_gpu_backend, has_object_store_backend, has_postgres_backend, has_redb_backend,
    has_wgpu_backend, import_arrow, import_csr, import_csv, import_csv_with, import_edges,
    import_graphar, import_graphar_uri, import_ipc, import_pg, import_pg_with,
    import_temporal_edges, import_typed_edges, list_backends, list_backends_json,
    load_features_csv, load_features_parquet, load_vectors, load_vectors_pg, preflight_import, wcc,
};
pub use tg_runtime::{
    NeighborBatch, NeighborBatches, NeighborSampler, NodeKeys, NodeTable, PrefetchStats,
    SampleDirection, SampleOptions, SampleSnapshot, SampledRows, TableVersion, TrainingCheckpoint,
    TrainingKind, TrainingRevision, TrainingSnapshot, TrainingTables, TrainingVersions,
    TrainingWriter,
};
