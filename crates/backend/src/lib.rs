//! `tg-backend`: Pluggable compute & distributed backend contract (`AnalyticsPlugin`, `KernelPlugin`),
//! dynamic [`BackendRegistry`], open [`Engine`] selector, and shared result/workspace types.

pub mod build;
pub mod contracts;
pub mod plugin;
pub mod programmable;
pub mod registry;
mod rules;
pub mod shard;
pub mod structures;
pub mod types;

pub use bfs::{BfsEntry, BfsKernel, BfsWork};
pub use contracts::*;
pub use ergm::{ErgmEntry, ErgmKernel};
pub use mst::{ForestEdge, MstAlgorithm, MstEntry, MstKernel, MstRun};
pub use pagerank::{PageRankEntry, PageRankKernel, PageRankParams, PageRankStorage, PageRankWork};
pub use sbm::{SbmEntry, SbmKernel};
pub use structures::*;
pub use subgraph::{CausalEntry, ContextEntry, SubgraphEntry, SubgraphView};

/// Typed implementations declare the concrete view and the working space it needs.
#[derive(Clone, Copy)]
pub enum Implementation {
    Graph(GraphKernel),
    ImplicitPpr(ImplicitPprEntry),
    Mst(MstKernel),
    Sbm(SbmKernel),
    Ergm(ErgmKernel),
    ContextSubgraph(ContextEntry),
    CausalSubgraph(CausalEntry),
    Bfs(BfsKernel),
    MaskedBfs(subgraph::MaskedBfs),
    MaskedRank(subgraph::MaskedRank),
    Wcc(wcc::Kernel),
    PageRank(PageRankKernel),
    Eigenvector(spectral::Kernel<spectral::Iteration, 2>),
    Katz(spectral::Kernel<spectral::Katz, 2>),
    Hits(spectral::Kernel<spectral::Iteration, 3>),
    Traversal(traversal::Kernel),
    Community(community::Kernel),
}

pub use build::{
    DistributedFeatureBuilder, RulePages, TopKInput, TopKLayout, TopKReceipt, TopKRequest,
    jaccard_scratch_bytes, top_k_range, top_k_writer_bytes,
};
pub use rules::{
    EdgeAttrsEntry, EdgeTile, MapEdgesEntry, RULE_IR_VERSION, RuleBlockEntry, RuleBlockKernel,
    RuleBlockPair, RuleInputs, RuleRows, RuleSpan, RuleStreamEntry, RuleWork,
};

pub use doph_sig::{
    DEFAULT_DOPH_SEED, DOPH_BINS, DophSignatureShard, SIG_WORDS, encode_doph_signatures,
    estimate_doph_jaccard_simd,
};
pub use plugin::{
    AnalyticsOp, AnalyticsPlugin, BackendTier, CosineTile, CosineTiles, GraphEntry, GraphKernel,
    ImplicitPprEntry, JaccardTile, KernelOp, KernelPlugin, MinHashTile, OpPrecision, PrepareTile,
    Support, unsupported_analytics_op, unsupported_kernel_op,
};
pub use programmable::{
    BinaryOp, CandidateBlocking, CompiledExpr, EdgeDirectionMode, EdgeFeatureTable, EdgeKernelSpec,
    EvalContext, ImplicitFeatureMap, KernelExpr, MAX_KERNEL_LOCALS, MAX_VM_STACK, NodeFeatureTable,
    NodeSide, PropagateDirection, PropagateReduceOp, PropagateResult, PropagateSpec, UnaryOp,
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
    ShardComputePlugin, ShardKernels, ShardOp, ShardPullMode, ShardPullOutput, SymShardView,
};
pub use topk_heap::{
    NeighborCandidate, TopKHeapWorkspace, is_better_candidate, update_row_topk_heap_inplace,
};
pub use types::{
    BellmanFordResult, BetweennessStats, ColoringResult, CommunityResult, EntityAllReduceHook,
    HitsResult, ImplicitPprResult, ImplicitPprStats, KTrussResult, LinkPredictionMetric,
    MatchingResult, MaxFlowResult, PageRankResult, QualityObjective, ShortestPath, SimilarityMode,
    TriangleResult, TrussEdge, UNREACHABLE_HOP, VectorPrecision, compact_labels_inplace,
    f16_bits_to_f32, f32_to_f16_bits, pack_f16x2_rows,
};

pub use tg_statistics::{
    ErgmFitOpts, ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmMethod,
    ErgmSimulateOpts, ErgmTerm, ErgmTermEstimate, SbmEstimates, SbmMembership, SbmMethod, SbmPair,
    SbmUnavailable, validate_ergm_terms,
};
