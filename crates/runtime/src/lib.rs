//! `tg-runtime`: Unified `Graph` / `FeatureSet` / `VectorSet` handles, pluggable [`BackendRegistry`]
//! dispatch, Ping-Pong out-of-core double-buffered streaming, and atomic checkpointing.

pub mod builtin;
mod checkpoint;
#[doc(hidden)]
pub use checkpoint::Checkpoints as TopKCheckpoints;
mod identity;
mod learning;
pub use learning::{
    NeighborBatch, NeighborBatches, NeighborPartitions, NeighborSampler, NodeKeys, NodeTable,
    PrefetchStats, RemoteNeighborRows, SampleDirection, SampleOptions, SampleSnapshot, SampledRows,
    TableVersion, TrainingCheckpoint, TrainingKind, TrainingRevision, TrainingSnapshot,
    TrainingTables, TrainingVersions, TrainingWriter,
};
mod planner;
pub use planner::{
    ArrowPages, ArrowStream, BatchCursor, BatchExecution, BatchOptions, BfsCursor, BfsExecution,
    BfsPlan, ErgmAccess, ErgmExecution, ErgmFitOutcome, ErgmGofOutcome, ErgmOptions, ErgmPlan,
    ErgmSimulateOutcome, ExecutionPlanner, GraphSource, ImportBudget, ImportReport, ImportTarget,
    ImportedGraph, JointPlan, JointResult, JointTask, KernelBinding, LoadMode,
    MinimumSpanningForest, MstAccess, MstExecution, MstOptions, MstPlan, PageRankCursor,
    PageRankExecution, PageRankPlan, PreflightOpts, Probe, SbmAccess, SbmExecution, SbmFitOptions,
    SbmFitResult, SbmGroups, SbmPlan, Verdict, VertexStorage, import_arrow, import_csr, import_csv,
    import_csv_with, import_edges, import_graphar, import_ipc, import_pg, import_pg_with,
    import_temporal_edges, preflight_import, wcc,
};
pub mod features;
pub mod graph_handle;
pub mod implicit_graph;
pub mod vectors;
pub mod viz;

pub use builtin::cpu_intersection;
pub use builtin::{
    ensure_builtin_backends, global_registry, has_cuda_backend, has_gpu_backend, has_wgpu_backend,
    list_backends, list_backends_json,
};
pub use graph_handle::{
    BuildOpts, CausalGraphResult, ContextGraphResult, DiskCompaction, DistributedFeatureBuilder,
    FeatureSet, Graph, RuleColumn, RulePageStats, ScoredRows, TopKExecution, TopKPartition,
    TopKPlan, TopKSource, VectorSet, build_from_kernel, build_from_kernel_on, build_rule_rows,
    compact_to_ipc, decode_roaring, encode_features_csr, encode_features_slice, encode_roaring,
    export_csv, export_graphar, export_html, export_html_with, export_ipc, export_node_labels_pg,
    export_node_scores_pg, export_pg, has_object_store_backend, has_postgres_backend,
    has_redb_backend, import_graphar_uri, import_typed_edges, load_features_csv,
    load_features_parquet, load_vectors, load_vectors_pg,
};
pub use implicit_graph::ImplicitGraph;
pub use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendInfo, BackendPlugins, BackendRegistration,
    BackendRegistry, BackendTier, BellmanFordResult, BetweennessStats, BinaryOp, CandidateBlocking,
    ColoringResult, CommunityResult, ERGM_CONTRACT_VERSION, EdgeDirectionMode, EdgeKernelSpec,
    Engine, EntityAllReduceHook, ErgmEntry, ErgmFitOpts, ErgmFitResult, ErgmGofBin, ErgmGofOpts,
    ErgmGofResult, ErgmKernel, ErgmMethod, ErgmSimulateOpts, ErgmTerm, ErgmTermEstimate,
    HitsResult, ImplicitFeatureMap, ImplicitPprResult, ImplicitPprStats, KTrussResult, KernelExpr,
    KernelOp, KernelPlugin, LinkPredictionMetric, MatchingResult, MaxFlowResult, NodeFeatureTable,
    NodeSide, OpPrecision, PageRankParams, PageRankResult, PropagateDirection, PropagateReduceOp,
    PropagateResult, PropagateSpec, QualityObjective, RegistrySnapshot, SBM_CONTRACT_VERSION,
    SbmEntry, SbmEstimates, SbmKernel, SbmMembership, SbmMethod, SbmPair, SbmUnavailable,
    ShortestPath, SimilarityMode, Support, TopKHeapWorkspace, TriangleResult, TrussEdge,
    UNREACHABLE_HOP, UnaryOp, VectorPrecision, current_engine, pop_scoped_engine,
    push_scoped_engine, register_analytics_plugin, register_kernel_plugin, reset_engine,
    resolve_engine, set_engine, set_engine_by_name, unregister_plugin, with_engine,
};
pub use tg_core::{
    ArrowEdgeOpts, CausalNode, CausalSubgraphOpts, CausalSubgraphResult, CausalTimeOrder,
    CompactionReport, ContextEdge, ContextNode, ContextSubgraphOpts, ContextSubgraphResult,
    DEFAULT_META_SPACE_ID, DeltaEdgeRecord, DeltaOverlay, GraphSnapshot, LocalMetaStore,
    ManagedSpaceInfo, MicroDeltaSegment, PgColKind, PgDeltaRow, PgEdgeOpts, RecordBatch,
    RemoteGraphArMeta, ResultBuffer, SnapshotRowScratch, SnapshotSpace, SnapshotWatermark,
    SpaceManager, UndirectedCsrView, Workspace, WorkspaceBuffer, WorkspaceLease,
    causal_subgraph_catalog, causal_subgraph_snapshot, clear_memory_objects,
    context_subgraph_catalog, context_subgraph_snapshot, load_graphar_chunk_uri, put_memory_object,
    read_graphar_meta_uri, type_mask_allows,
};
pub use tg_core::{CatalogSource, DEFAULT_IPC_CHUNK_NODES};
pub use viz::{
    Layout2D, VizOpts, compute_layout_forceatlas2, export_interactive_html, render_interactive_html,
};
