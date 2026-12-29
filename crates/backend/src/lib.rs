//! `tg-backend`: Pluggable compute & distributed backend contract (`AnalyticsPlugin`, `KernelPlugin`),
//! dynamic [`BackendRegistry`], open [`Engine`] selector, and shared result/workspace types.

pub mod pagerank;
pub mod spectral;
pub mod traversal;
pub use pagerank::{PageRankEntry, PageRankKernel, PageRankParams, PageRankStorage, PageRankWork};
pub mod bfs;
pub mod k_core;
pub mod lpa;
pub mod symmetric;
pub mod triangles;
pub mod wcc;
pub use bfs::{BfsEntry, BfsKernel, BfsWork};
/// Typed implementations declare the concrete view and the working space it needs.
#[derive(Clone, Copy)]
pub enum Implementation {
    Mst(MstKernel),
    Sbm(SbmKernel),
    ContextSubgraph(ContextEntry),
    CausalSubgraph(CausalEntry),
    Bfs(BfsKernel),
    Wcc(wcc::Kernel),
    PageRank(PageRankKernel),
    Eigenvector(spectral::Kernel<spectral::Iteration, 2>),
    Katz(spectral::Kernel<spectral::Katz, 2>),
    Hits(spectral::Kernel<spectral::Iteration, 3>),
    Traversal(traversal::Kernel),
}

pub mod build;
pub use build::{
    DistributedFeatureBuilder, TopKInput, TopKLayout, TopKReceipt, TopKRequest,
    jaccard_scratch_bytes, top_k_range, top_k_writer_bytes,
};
pub mod doph_sig;
pub mod subgraph;
pub use subgraph::{CausalEntry, ContextEntry, SubgraphEntry, SubgraphView};
pub mod sbm;
pub use sbm::{SbmEntry, SbmKernel};
pub mod mst;
pub use mst::{ForestEdge, MstAlgorithm, MstEntry, MstKernel, MstRun};
pub mod plugin;
pub mod programmable;
pub mod registry;
mod rules;
pub use rules::{
    EdgeAttrsEntry, EdgeTile, MapEdgesEntry, RULE_IR_VERSION, RuleBlockEntry, RuleBlockKernel,
    RuleBlockPair, RuleInputs, RuleRows, RuleSpan, RuleStreamEntry, RuleWork,
};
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
    BackendPlugins, BackendRegistration, BackendRegistry, Engine, EngineSource, RegistrySnapshot,
    current_engine, global_registry, list_backends, list_backends_json, pop_scoped_engine,
    push_scoped_engine, register_analytics_plugin, register_kernel_plugin, register_shard_plugin,
    reset_engine, resolve_engine, resolve_engine_with_source, set_engine, set_engine_by_name,
    unregister_plugin, with_engine,
};
pub use shard::{
    BipartiteShardView, OpaqueDeviceShard, PartitionShardView, PropagationShardView,
    ShardComputePlugin, ShardPullMode, ShardPullOutput, SymShardView,
};
pub use topk_heap::{
    NeighborCandidate, TopKHeapWorkspace, is_better_candidate, update_row_topk_heap_inplace,
};
pub use types::{
    BellmanFordResult, ColoringResult, CommunityResult, EntityAllReduceHook, HitsResult,
    ImplicitPprResult, KTrussResult, LinkPredictionMetric, MatchingResult, MaxFlowResult,
    PageRankResult, QualityObjective, ShortestPath, SimilarityMode, TriangleResult, TrussEdge,
    UNREACHABLE_HOP, VectorPrecision, compact_labels_inplace, f16_bits_to_f32, f32_to_f16_bits,
    pack_f16x2_rows,
};

pub use tg_statistics::{
    ErgmFitOpts, ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmMethod,
    ErgmSimulateOpts, ErgmTerm, ErgmTermEstimate, SBM_CONTRACT_VERSION, SbmEstimates,
    SbmMembership, SbmMethod, SbmPair, SbmUnavailable,
};
