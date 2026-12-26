//! `tg-backend`: Pluggable compute & distributed backend contract (`AnalyticsPlugin`, `KernelPlugin`),
//! dynamic [`BackendRegistry`], open [`Engine`] selector, and shared result/workspace types.

pub mod doph_sig;
pub mod plugin;
pub mod programmable;
pub mod registry;
pub mod shard;
pub mod topk_heap;
pub mod types;

pub use doph_sig::{
    DEFAULT_DOPH_SEED, DOPH_BINS, DophSignatureShard, SIG_WORDS, encode_doph_signatures,
    estimate_doph_jaccard_simd,
};
pub use plugin::{
    AnalyticsOp, AnalyticsPlugin, BackendTier, KernelOp, KernelPlugin, OpPrecision, Support,
    unsupported_analytics_op, unsupported_kernel_op,
};
pub use programmable::{
    BinaryOp, CandidateBlocking, CompiledExpr, EdgeDirectionMode, EdgeFeatureTable, EdgeKernelSpec,
    EvalContext, ImplicitFeatureMap, KernelExpr, MAX_KERNEL_LOCALS, MAX_VM_STACK, NodeFeatureTable,
    NodeSide, PackedGpuNodeColumns, PropagateDirection, PropagateReduceOp, PropagateResult,
    PropagateSpec, UnaryOp, WGSL_KERNEL_PREAMBLE, WgslTargetKind, emit_wgsl_expr_block,
};
pub use registry::{
    AUTO_GPU_MIN_COSINE_OPS, AUTO_GPU_MIN_EDGES, AUTO_GPU_MIN_MINHASH_PAIRS, BackendInfo,
    BackendRegistry, Engine, current_engine, global_registry, list_backends, list_backends_json,
    pop_scoped_engine, push_scoped_engine, register_analytics_plugin, register_kernel_plugin,
    register_shard_plugin, reset_engine, resolve_engine, set_builtin_initializer, set_engine,
    set_engine_by_name, unregister_plugin, with_engine,
};
pub use shard::{
    BipartiteShardView, DagShardView, OpaqueDeviceShard, PartitionShardView, ShardComputePlugin,
    ShardPullMode, ShardPullOutput, SymShardView,
};
pub use topk_heap::{
    NeighborCandidate, TopKHeapWorkspace, is_better_candidate, update_row_topk_heap_inplace,
};
pub use types::{
    BellmanFordResult, ColoringResult, CommunityResult, EntityAllReduceHook, ErgmFitOpts,
    ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmMethod, ErgmSimulateOpts, ErgmTerm,
    ErgmTermEstimate, HitsResult, ImplicitPprResult, KTrussResult, LinkPredictionMetric,
    MatchingResult, MaxFlowResult, PageRankResult, QualityObjective, ShortestPath, SimilarityMode,
    TriangleResult, TrussEdge, UNREACHABLE_HOP, VectorPrecision, compact_labels_inplace,
    f16_bits_to_f32, f32_to_f16_bits, pack_f16x2_rows,
};
