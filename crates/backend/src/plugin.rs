//! Pluggable [`AnalyticsPlugin`] and [`KernelPlugin`] traits, operator enums, and capability descriptors.

use serde::{Deserialize, Serialize};
use tg_core::{EntityTileShard, Error, Result, VectorTileShard};
use tg_model::{BackingKind, FeatureView, GraphView};

use crate::doph_sig::DophSignatureShard;
use crate::programmable::{EdgeKernelSpec, NodeFeatureTable, PropagateResult, PropagateSpec};
use crate::topk_heap::TopKHeapWorkspace;
use crate::types::{
    BellmanFordResult, ColoringResult, CommunityResult, HitsResult, ImplicitPprResult,
    KTrussResult, LinkPredictionMetric, MatchingResult, MaxFlowResult, PageRankResult,
    QualityObjective, ShortestPath, TriangleResult,
};
use tg_statistics::{ErgmFitOpts, ErgmFitResult, ErgmGofOpts, ErgmGofResult, ErgmSimulateOpts};

/// Execution tier of a registered plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendTier {
    /// Local multi-core CPU (`cpu`, `cpu_simd`, `cpu_roaring`).
    LocalCpu,
    /// Local physical GPU (`wgpu`, `cuda`).
    LocalGpu,
    /// Dynamically attached host-language or external C plugin.
    ExternalPlugin,
    /// Multi-worker distributed cluster (`graphscope`, `distributed`).
    Distributed,
}

impl BackendTier {
    /// Canonical tier label for JSON introspection.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalCpu => "local_cpu",
            Self::LocalGpu => "local_gpu",
            Self::ExternalPlugin => "external_plugin",
            Self::Distributed => "distributed",
        }
    }
}

/// Capability level declared by a plugin for a specific operator and storage residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// Fully supported for all valid parameters.
    Full,
    /// Supported under a documented constraint (e.g. `"k_samples = Some(K) only"` or `"undirected only"`).
    Partial(&'static str),
    /// Unsupported on this backend, with a concrete actionable reason.
    None(&'static str),
}

impl Support {
    /// True if `Full` or `Partial`.
    #[inline]
    pub fn is_supported(self) -> bool {
        !matches!(self, Self::None(_))
    }

    /// Return the human-readable reason when `None`.
    #[inline]
    pub fn unsupported_reason(self) -> Option<&'static str> {
        match self {
            Self::None(reason) => Some(reason),
            _ => None,
        }
    }
}

/// Mathematical precision & optimality guarantee class of a TideGraph operator.
///
/// Explicitly distinguishes polynomial-time exact algorithms from numerical fixed-point iterations,
/// parameter-controlled sampling/quantization modes, bounded-ratio NP-hard approximations,
/// local-search heuristics, and composite/MCMC statistical estimators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpPrecision {
    /// Exact combinatorial or algebraic solution (floating-point weights subject only to IEEE-754 rounding).
    Exact,
    /// Fixed-point / spectral power iteration converging to user-specified residual `tol` (`iterations` & `residual_l1` reported).
    IterativeConvergent,
    /// Exact by default (`k_samples = None` or `precision = F32`), switching to unbiased statistical sampling
    /// or `f16` quantization only when explicitly requested by caller parameters.
    ExactOrSampled,
    /// Polynomial-time bounded-factor approximation to an NP-hard optimization problem (e.g. KMB $2(1 - 1/|L|)$ `steiner_tree`).
    ApproximationBound,
    /// Greedy or multi-level local-move heuristic without global NP-hard optimality guarantee
    /// (e.g. `greedy_coloring`, `leiden`, `louvain`, `lpa`, `build_minhash`).
    Heuristic,
    /// Statistical likelihood / Markov chain estimator (`ergm_fit` MPLE / Case-Control MPLE / TNT MCMLE & `ergm_simulate`).
    StatisticalEstimator,
}

impl OpPrecision {
    /// Canonical snake_case precision category label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::IterativeConvergent => "iterative_convergent",
            Self::ExactOrSampled => "exact_or_sampled",
            Self::ApproximationBound => "approximation_bound",
            Self::Heuristic => "heuristic",
            Self::StatisticalEstimator => "statistical_estimator",
        }
    }

    /// True if default parameters produce a non-heuristic exact or tolerance-convergent solution.
    pub fn is_exact_by_default(self) -> bool {
        matches!(
            self,
            Self::Exact | Self::IterativeConvergent | Self::ExactOrSampled
        )
    }
}

/// Complete enumeration of TideGraph's graph analysis operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AnalyticsOp {
    DegreeCentrality,
    EigenvectorCentrality,
    KatzCentrality,
    PageRank,
    Ppr,
    ImplicitPpr,
    Hits,
    BetweennessCentrality,
    ClosenessCentrality,
    HarmonicCentrality,
    Bfs,
    Sssp,
    BellmanFord,
    Astar,
    KShortestPaths,
    Wcc,
    Scc,
    Toposort,
    FindCycle,
    Mst,
    SteinerTree,
    ArticulationPoints,
    Bridges,
    MaxFlow,
    MaxWeightMatching,
    GreedyColoring,
    Leiden,
    Louvain,
    Lpa,
    KCore,
    KTruss,
    Triangles,
    ClusteringCoefficient,
    LinkPrediction,
    Propagate,
    ErgmFit,
    ErgmSimulate,
    ErgmGof,
    SbmFit,
    ContextSubgraph,
    CausalSubgraph,
}

impl AnalyticsOp {
    /// Canonical list of all analytics operators in stable declaration order.
    pub const ALL: [Self; 41] = [
        Self::DegreeCentrality,
        Self::EigenvectorCentrality,
        Self::KatzCentrality,
        Self::PageRank,
        Self::Ppr,
        Self::ImplicitPpr,
        Self::Hits,
        Self::BetweennessCentrality,
        Self::ClosenessCentrality,
        Self::HarmonicCentrality,
        Self::Bfs,
        Self::Sssp,
        Self::BellmanFord,
        Self::Astar,
        Self::KShortestPaths,
        Self::Wcc,
        Self::Scc,
        Self::Toposort,
        Self::FindCycle,
        Self::Mst,
        Self::SteinerTree,
        Self::ArticulationPoints,
        Self::Bridges,
        Self::MaxFlow,
        Self::MaxWeightMatching,
        Self::GreedyColoring,
        Self::Leiden,
        Self::Louvain,
        Self::Lpa,
        Self::KCore,
        Self::KTruss,
        Self::Triangles,
        Self::ClusteringCoefficient,
        Self::LinkPrediction,
        Self::Propagate,
        Self::ErgmFit,
        Self::ErgmSimulate,
        Self::ErgmGof,
        Self::SbmFit,
        Self::ContextSubgraph,
        Self::CausalSubgraph,
    ];

    /// Snake-case method identifier used in diagnostics and capability JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DegreeCentrality => "degree_centrality",
            Self::EigenvectorCentrality => "eigenvector_centrality",
            Self::KatzCentrality => "katz_centrality",
            Self::PageRank => "pagerank",
            Self::Ppr => "ppr",
            Self::ImplicitPpr => "implicit_ppr",
            Self::Hits => "hits",
            Self::BetweennessCentrality => "betweenness_centrality",
            Self::ClosenessCentrality => "closeness_centrality",
            Self::HarmonicCentrality => "harmonic_centrality",
            Self::Bfs => "bfs",
            Self::Sssp => "sssp",
            Self::BellmanFord => "bellman_ford",
            Self::Astar => "astar",
            Self::KShortestPaths => "k_shortest_paths",
            Self::Wcc => "wcc",
            Self::Scc => "scc",
            Self::Toposort => "toposort",
            Self::FindCycle => "find_cycle",
            Self::Mst => "mst",
            Self::SteinerTree => "steiner_tree",
            Self::ArticulationPoints => "articulation_points",
            Self::Bridges => "bridges",
            Self::MaxFlow => "max_flow",
            Self::MaxWeightMatching => "max_weight_matching",
            Self::GreedyColoring => "greedy_coloring",
            Self::Leiden => "leiden",
            Self::Louvain => "louvain",
            Self::Lpa => "lpa",
            Self::KCore => "k_core",
            Self::KTruss => "k_truss",
            Self::Triangles => "triangles",
            Self::ClusteringCoefficient => "clustering_coefficient",
            Self::LinkPrediction => "link_prediction",
            Self::Propagate => "propagate",
            Self::ErgmFit => "ergm_fit",
            Self::ErgmSimulate => "ergm_simulate",
            Self::ErgmGof => "ergm_gof",
            Self::SbmFit => "sbm_fit",
            Self::ContextSubgraph => "context_subgraph",
            Self::CausalSubgraph => "causal_subgraph",
        }
    }

    /// Mathematical precision / approximation class of this analytics operator.
    pub fn precision(self) -> OpPrecision {
        match self {
            Self::DegreeCentrality
            | Self::Bfs
            | Self::Sssp
            | Self::BellmanFord
            | Self::Astar
            | Self::KShortestPaths
            | Self::Wcc
            | Self::Scc
            | Self::Toposort
            | Self::FindCycle
            | Self::Mst
            | Self::ArticulationPoints
            | Self::Bridges
            | Self::MaxFlow
            | Self::MaxWeightMatching
            | Self::KCore
            | Self::KTruss
            | Self::Triangles
            | Self::ClusteringCoefficient
            | Self::LinkPrediction => OpPrecision::Exact,
            Self::EigenvectorCentrality
            | Self::KatzCentrality
            | Self::PageRank
            | Self::Ppr
            | Self::ImplicitPpr
            | Self::Hits
            | Self::Propagate => OpPrecision::IterativeConvergent,
            Self::BetweennessCentrality | Self::ClosenessCentrality | Self::HarmonicCentrality => {
                OpPrecision::ExactOrSampled
            }
            Self::SteinerTree => OpPrecision::ApproximationBound,
            Self::ContextSubgraph
            | Self::CausalSubgraph
            | Self::GreedyColoring
            | Self::Leiden
            | Self::Louvain
            | Self::Lpa => OpPrecision::Heuristic,
            Self::ErgmFit | Self::ErgmSimulate | Self::ErgmGof | Self::SbmFit => {
                OpPrecision::StatisticalEstimator
            }
        }
    }

    /// Concise factual note describing the exactness or approximation bound of this operator.
    pub fn precision_note(self) -> &'static str {
        match self {
            Self::SteinerTree => {
                "2(1 - 1/|L|) polynomial approximation (Kou-Markowsky-Berman metric-closure MST + leaf pruning; general Steiner Tree is NP-hard)"
            }
            Self::GreedyColoring => {
                "Welsh-Powell greedy upper-bound proper coloring (valid conflict-free coloring; minimum chromatic number is NP-hard)"
            }
            Self::Leiden => {
                "Multi-level local-move + connected-refinement heuristic for NP-hard Modularity / CPM maximization"
            }
            Self::Louvain => {
                "Multi-level greedy modularity aggregation heuristic for NP-hard Modularity maximization"
            }
            Self::Lpa => "Iterative neighborhood majority-vote label propagation heuristic",
            Self::BetweennessCentrality | Self::ClosenessCentrality | Self::HarmonicCentrality => {
                "Exact when k_samples is None/0; K-pivot unbiased Monte Carlo approximation (O(1/sqrt(K)) error) when k_samples = Some(K)"
            }
            Self::Astar => {
                "Exact shortest path when heuristic h(u) is admissible (built-in default h(u)=0 is exact Dijkstra)"
            }
            Self::ContextSubgraph => {
                "Bounded local push with degree damping and optional anchor bridges"
            }
            Self::CausalSubgraph => {
                "Bounded temporal expansion with an earliest-arrival label per vertex"
            }
            Self::SbmFit => {
                "Analytic Bernoulli MLE given fixed memberships on a fully observed simple undirected graph"
            }
            Self::ErgmFit => {
                "Composite pseudolikelihood (exact_mple / Raftery offset-corrected sampled_mple) or Tie-No-Tie MCMC maximum likelihood (mcmc_mle)"
            }
            Self::ErgmSimulate => {
                "Tie-No-Tie (TNT) Metropolis-Hastings Markov chain sampler converging to ERGM distribution as burn_in increases"
            }
            Self::ErgmGof => {
                "Multi-chain Tie-No-Tie (TNT) Monte Carlo Goodness-of-Fit test across degree, edgewise shared partners (ESP), and geodesic distance distributions"
            }
            _ => match self.precision() {
                OpPrecision::Exact => "Exact polynomial-time combinatorial/algebraic algorithm",
                OpPrecision::IterativeConvergent => {
                    "Fixed-point power/semiring iteration converging to user tolerance `tol` (check `iterations` & `residual_l1`)"
                }
                _ => "See operator documentation",
            },
        }
    }
}

/// Complete enumeration of TideGraph's tiled similarity graph construction kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KernelOp {
    /// Lossless exact weighted/unweighted Jaccard via PPJoin rarity prefix filtering (`build_jaccard`).
    Jaccard,
    /// Approximate Jaccard via 64-byte DOPH 4-bit MinHash signatures (`build_minhash`).
    MinHash,
    /// Tiled dense L2-normalized Cosine KNN (`build_cosine_knn`).
    CosineKnn,
    /// Programmable feature-driven edge construction kernel (`build_from_kernel`).
    CustomEdgeKernel,
    /// Bounded rule construction into a caller-owned source block.
    StreamEdgeKernel,
    /// Compare two bounded pages of scalar rule columns.
    StreamRuleBlocks,
    /// Refine existing CSR entries with a rule.
    MapEdges,
}

impl KernelOp {
    /// Canonical list of all graph construction kernel operators.
    pub const ALL: [Self; 7] = [
        Self::Jaccard,
        Self::MinHash,
        Self::CosineKnn,
        Self::CustomEdgeKernel,
        Self::StreamEdgeKernel,
        Self::StreamRuleBlocks,
        Self::MapEdges,
    ];

    /// Snake-case method identifier used in diagnostics and capability JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Jaccard => "build_jaccard",
            Self::MinHash => "build_minhash",
            Self::CosineKnn => "build_cosine_knn",
            Self::CustomEdgeKernel => "build_edges",
            Self::StreamEdgeKernel => "build_edges_stream",
            Self::StreamRuleBlocks => "build_edge_blocks",
            Self::MapEdges => "map_edges",
        }
    }

    /// Mathematical precision / approximation class of this graph construction kernel.
    pub fn precision(self) -> OpPrecision {
        match self {
            Self::Jaccard | Self::MapEdges => OpPrecision::Exact,
            Self::MinHash => OpPrecision::Heuristic,
            Self::CosineKnn
            | Self::CustomEdgeKernel
            | Self::StreamEdgeKernel
            | Self::StreamRuleBlocks => OpPrecision::ExactOrSampled,
        }
    }

    /// Concise factual note describing exactness vs sketch/quantization/blocking approximations.
    pub fn precision_note(self) -> &'static str {
        match self {
            Self::Jaccard => {
                "Lossless exact weighted/unweighted Jaccard Top-K via PPJoin prefix filtering"
            }
            Self::MinHash => "Randomized 64-byte DOPH 4-bit MinHash sketch approximation",
            Self::CosineKnn => {
                "Exact brute-force L2-normalized Top-K in F32 (default); quantized mixed-precision approximation in F16"
            }
            Self::MapEdges => "Evaluates the existing adjacency exactly",
            Self::CustomEdgeKernel | Self::StreamEdgeKernel | Self::StreamRuleBlocks => {
                "Exact over all pairs under CandidateBlocking::AllPairs; candidate-pruned under HashBucket or SortedWindow"
            }
        }
    }
}

/// Construct a typed [`Error::BackendUnsupported`] for an unimplemented [`AnalyticsOp`].
pub fn unsupported_analytics_op(backend: &str, op: AnalyticsOp, reason: &str) -> Error {
    Error::BackendUnsupported {
        backend: backend.to_string(),
        algorithm: op.as_str().to_string(),
        reason: reason.to_string(),
    }
}

/// Construct a typed [`Error::BackendUnsupported`] for an unimplemented [`KernelOp`].
pub fn unsupported_kernel_op(backend: &str, op: KernelOp, reason: &str) -> Error {
    Error::BackendUnsupported {
        backend: backend.to_string(),
        algorithm: op.as_str().to_string(),
        reason: reason.to_string(),
    }
}

/// Pluggable graph analytics backend contract.
///
/// Every operator defaults to returning [`Error::BackendUnsupported`]. A backend overrides only the
/// operators it genuinely implements, guaranteeing zero silent CPU fallback.
pub trait AnalyticsPlugin: Send + Sync + 'static {
    /// Optional construction capability on the same registration. A job
    /// retains this instance if the name is replaced while it is running.
    fn distributed_builder(
        self: std::sync::Arc<Self>,
    ) -> Option<std::sync::Arc<dyn crate::DistributedFeatureBuilder>> {
        None
    }

    /// Immutable for the lifetime of this plugin. Routes bind a typed entry once.
    fn implementations(&self) -> &[crate::Implementation] {
        &[]
    }

    /// Unique lowercase plugin identifier (e.g. `"cpu"`, `"wgpu"`, `"cuda"`, `"graphscope"`, `"distributed"`).
    fn name(&self) -> &str;

    /// Execution tier (`LocalCpu`, `LocalGpu`, `ExternalPlugin`, `Distributed`).
    fn tier(&self) -> BackendTier;

    /// Probe whether hardware drivers or remote cluster sessions are ready at runtime.
    fn check_available(&self) -> std::result::Result<(), String>;

    /// Single source of truth declaring support for `op` under `backing`.
    fn supports(&self, op: AnalyticsOp, backing: BackingKind) -> Support;

    /// Check only the physical input this operator would consume. This probe
    /// must not allocate or initialize a device for cold graphs.
    fn has_cached_input(&self, _op: AnalyticsOp, _cache: &tg_model::BackendCache) -> bool {
        false
    }

    fn degree_centrality(&self, g: &GraphView<'_>, weighted: bool) -> Result<Vec<f32>> {
        let _ = (g, weighted);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::DegreeCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let _ = (g, max_iters, tol);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::EigenvectorCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let _ = (g, alpha, beta, max_iters, tol);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::KatzCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        let _ = (g, alpha, max_iters, tol_l1);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::PageRank,
            "operator is not implemented on this backend",
        ))
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        let _ = (g, seeds, alpha, max_iters, tol_l1);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Ppr,
            "operator is not implemented on this backend",
        ))
    }

    fn implicit_ppr(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        let _ = (features, seeds, alpha, max_iters, tol_l1);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ImplicitPpr,
            "operator is not implemented on this backend",
        ))
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        let _ = (g, max_iters, tol);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Hits,
            "operator is not implemented on this backend",
        ))
    }

    fn betweenness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
        normalized: bool,
    ) -> Result<Vec<f32>> {
        let _ = (g, k_samples, normalized);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::BetweennessCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn closeness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
    ) -> Result<Vec<f32>> {
        let _ = (g, k_samples);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ClosenessCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn harmonic_centrality(&self, g: &GraphView<'_>, k_samples: Option<usize>) -> Result<Vec<f32>> {
        let _ = (g, k_samples);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::HarmonicCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        let _ = (g, source);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Bfs,
            "operator is not implemented on this backend",
        ))
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, delta: f32) -> Result<Vec<f32>> {
        let _ = (g, source, delta);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Sssp,
            "operator is not implemented on this backend",
        ))
    }

    fn astar(
        &self,
        g: &GraphView<'_>,
        source: u32,
        target: u32,
        heuristic: &mut dyn FnMut(u32) -> f32,
    ) -> Result<Option<(f32, Vec<u32>)>> {
        let _ = (g, source, target, heuristic);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Astar,
            "point-to-point A* is a sequential priority-queue search; use sssp for parallel shortest paths",
        ))
    }

    fn wcc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Wcc,
            "operator is not implemented on this backend",
        ))
    }

    fn scc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Scc,
            "Tarjan SCC is CPU-exact; use wcc for parallel weak connectivity",
        ))
    }

    fn toposort(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Toposort,
            "operator is not implemented on this backend",
        ))
    }

    fn articulation_points(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ArticulationPoints,
            "DFS biconnected articulation points run on CPU",
        ))
    }

    fn bridges(&self, g: &GraphView<'_>) -> Result<Vec<(u32, u32)>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Bridges,
            "DFS bridge detection runs on CPU",
        ))
    }

    fn leiden(
        &self,
        g: &GraphView<'_>,
        resolution: f32,
        objective: QualityObjective,
    ) -> Result<CommunityResult> {
        let _ = (g, resolution, objective);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Leiden,
            "multi-level Leiden refinement runs on CPU",
        ))
    }

    fn louvain(&self, g: &GraphView<'_>, resolution: f32) -> Result<CommunityResult> {
        let _ = (g, resolution);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Louvain,
            "operator is not implemented on this backend",
        ))
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> Result<CommunityResult> {
        let _ = (g, max_iters);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Lpa,
            "operator is not implemented on this backend",
        ))
    }

    fn k_core(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::KCore,
            "degree-bucket peeling runs on CPU",
        ))
    }

    fn triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Triangles,
            "operator is not implemented on this backend",
        ))
    }

    fn clustering_coefficient(&self, g: &GraphView<'_>) -> Result<tg_core::ResultBuffer<f32>> {
        Ok(self.triangles(g)?.local_clustering)
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        let _ = (g, spec);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Propagate,
            "programmable message passing is not implemented on this backend",
        ))
    }

    fn bellman_ford(&self, g: &GraphView<'_>, source: u32) -> Result<BellmanFordResult> {
        let _ = (g, source);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::BellmanFord,
            "Bellman-Ford negative-weight shortest paths run on CPU",
        ))
    }

    fn k_shortest_paths(
        &self,
        g: &GraphView<'_>,
        source: u32,
        target: u32,
        k: usize,
    ) -> Result<Vec<ShortestPath>> {
        let _ = (g, source, target, k);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::KShortestPaths,
            "Yen's K-shortest loopless paths run on CPU",
        ))
    }

    fn find_cycle(&self, g: &GraphView<'_>, source: Option<u32>) -> Result<Option<Vec<u32>>> {
        let _ = (g, source);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::FindCycle,
            "iterative DFS cycle extraction runs on CPU",
        ))
    }

    fn max_flow(&self, g: &GraphView<'_>, source: u32, sink: u32) -> Result<MaxFlowResult> {
        let _ = (g, source, sink);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::MaxFlow,
            "Dinic blocking-flow maximum s-t flow runs on CPU",
        ))
    }

    fn k_truss(&self, g: &GraphView<'_>) -> Result<KTrussResult> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::KTruss,
            "triangle-support K-Truss edge peeling runs on CPU",
        ))
    }

    fn greedy_coloring(&self, g: &GraphView<'_>) -> Result<ColoringResult> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::GreedyColoring,
            "Welsh-Powell greedy vertex coloring runs on CPU",
        ))
    }

    fn link_prediction(
        &self,
        g: &GraphView<'_>,
        pairs: &[(u32, u32)],
        metric: LinkPredictionMetric,
    ) -> Result<Vec<f32>> {
        let _ = (g, pairs, metric);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::LinkPrediction,
            "sorted-CSR pairwise link prediction runs on CPU",
        ))
    }

    fn max_weight_matching(
        &self,
        g: &GraphView<'_>,
        max_cardinality: bool,
    ) -> Result<MatchingResult> {
        let _ = (g, max_cardinality);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::MaxWeightMatching,
            "Edmonds Blossom maximum-weight matching runs on CPU",
        ))
    }

    fn steiner_tree(&self, g: &GraphView<'_>, terminals: &[u32]) -> Result<Vec<(u32, u32, f32)>> {
        let _ = (g, terminals);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::SteinerTree,
            "KMB terminal-closure 2-approximation Steiner tree runs on CPU",
        ))
    }

    fn ergm_fit(&self, g: &GraphView<'_>, opts: &ErgmFitOpts) -> Result<ErgmFitResult> {
        let _ = (g, opts);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ErgmFit,
            "Exponential Random Graph Model (ERGM) inference runs on multi-core CPU",
        ))
    }

    fn ergm_simulate(
        &self,
        g: &GraphView<'_>,
        opts: &ErgmSimulateOpts,
    ) -> Result<tg_core::CsrGraph> {
        let _ = (g, opts);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ErgmSimulate,
            "Exponential Random Graph Model (ERGM) TNT simulation runs on CPU",
        ))
    }

    fn ergm_gof(&self, g: &GraphView<'_>, opts: &ErgmGofOpts) -> Result<ErgmGofResult> {
        let _ = (g, opts);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ErgmGof,
            "Exponential Random Graph Model (ERGM) Goodness-of-Fit runs on multi-core CPU",
        ))
    }
}

/// Pluggable similarity & embedding tile construction kernel contract.
pub trait KernelPlugin: Send + Sync + 'static {
    /// Unique lowercase plugin identifier (e.g. `"cpu_simd"`, `"cpu_roaring"`, `"wgpu"`, `"cuda"`).
    fn name(&self) -> &str;

    /// Execution tier (`LocalCpu`, `LocalGpu`, `ExternalPlugin`, `Distributed`).
    fn tier(&self) -> BackendTier;

    /// Probe whether hardware drivers are ready at runtime.
    fn check_available(&self) -> std::result::Result<(), String>;

    /// Declare support for a tiled construction kernel.
    fn supports_kernel(&self, op: KernelOp) -> Support;

    /// Maximum Top-K neighbors per vertex supported by this kernel (`usize::MAX` for CPU).
    fn max_top_k(&self) -> usize {
        usize::MAX
    }

    fn jaccard_tile(
        &self,
        anchor_shard: &EntityTileShard,
        incoming_shard: &EntityTileShard,
        idf_weights: &[f32],
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let _ = (
            anchor_shard,
            incoming_shard,
            idf_weights,
            threshold_tau,
            workspace,
        );
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::Jaccard,
            "exact rarity-prefix filtered Jaccard (build_jaccard) is a CPU/Distributed algorithm; use build_minhash or build_cosine_knn for GPU execution",
        ))
    }

    fn minhash_tile(
        &self,
        anchor_sigs: &DophSignatureShard,
        incoming_sigs: &DophSignatureShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let _ = (anchor_sigs, incoming_sigs, threshold_tau, workspace);
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::MinHash,
            "DOPH MinHash tile kernel is not implemented on this backend",
        ))
    }

    fn cosine_knn_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let _ = (anchor_vecs, incoming_vecs, threshold_tau, workspace);
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::CosineKnn,
            "Cosine KNN tile kernel is not implemented on this backend",
        ))
    }

    /// Half-precision (`f16` storage, `f32` accumulation) Cosine KNN tile kernel.
    ///
    /// GPU backends override this with packed `f16x2` (`unpack2x16float` / CUDA half2) shaders;
    /// CPU backends quantize inputs through IEEE-754 binary16 and accumulate via SIMD `f32` GEMM.
    fn cosine_knn_f16_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let quantize_shard = |sh: &VectorTileShard| -> VectorTileShard {
            let qdata: Vec<f32> = sh
                .normalized_data
                .iter()
                .map(|&v| crate::types::f16_bits_to_f32(crate::types::f32_to_f16_bits(v)))
                .collect();
            VectorTileShard {
                start_node_id: sh.start_node_id,
                num_nodes: sh.num_nodes,
                dim: sh.dim,
                normalized_data: qdata,
                is_zero_vec: sh.is_zero_vec.clone(),
            }
        };
        let qa = quantize_shard(anchor_vecs);
        let qb = quantize_shard(incoming_vecs);
        self.cosine_knn_tile(&qa, &qb, threshold_tau, workspace)
    }

    /// Preparation is called once before the first anchor block. The returned
    /// callable may borrow node columns and owns its compiled device program.
    fn prepare_edge_tile<'a>(
        &'a self,
        _nodes: &'a NodeFeatureTable,
        _spec: &'a EdgeKernelSpec,
    ) -> Result<crate::EdgeTile<'a>> {
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::CustomEdgeKernel,
            "no tiled rule executor",
        ))
    }

    /// Non-tiled candidate strategies and unbounded construction must be
    /// explicitly implemented. Return only owned source rows with global
    /// target IDs. Symmetry and output columns belong to the coordinator.
    fn build_edge_candidates(
        &self,
        _nodes: &NodeFeatureTable,
        _spec: &EdgeKernelSpec,
        _anchors: std::ops::Range<usize>,
    ) -> Result<tg_core::CsrGraph> {
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::CustomEdgeKernel,
            "requires bounded Top-K and all-pairs candidates",
        ))
    }

    /// A stream implementation must bound its temporary storage, finish one
    /// source block at a time and never allocate the complete adjacency.
    fn rule_stream_entry(&self) -> Option<crate::RuleStreamEntry> {
        None
    }

    /// Bounded scalar pages with a separate on-disk candidate index.
    fn rule_block_entry(&self) -> Option<crate::RuleBlockEntry> {
        None
    }

    /// A scoring kernel need not support expressions on the final adjacency.
    fn edge_attrs_entry(&self) -> Option<crate::EdgeAttrsEntry> {
        None
    }

    fn map_edges_entry(&self) -> Option<crate::MapEdgesEntry> {
        None
    }
}
