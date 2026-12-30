//! Analytics operator enumeration (`AnalyticsOp`) and backend trait (`AnalyticsPlugin`).

use serde::{Deserialize, Serialize};
use tg_core::{Error, Result};
use tg_model::{BackingKind, FeatureView, GraphView};

use crate::programmable::{PropagateResult, PropagateSpec};
use crate::types::{
    BellmanFordResult, ColoringResult, CommunityResult, EntityAllReduceHook, HitsResult,
    ImplicitPprResult, ImplicitPprStats, KTrussResult, LinkPredictionMetric, MatchingResult,
    MaxFlowResult, PageRankResult, QualityObjective, ShortestPath, TriangleResult,
};
use tg_statistics::{ErgmFitOpts, ErgmFitResult, ErgmGofOpts, ErgmGofResult, ErgmSimulateOpts};

use super::support::{BackendTier, OpPrecision, Support};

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

/// Construct a typed [`Error::BackendUnsupported`] for an unimplemented [`AnalyticsOp`].
pub fn unsupported_analytics_op(backend: &str, op: AnalyticsOp, reason: &str) -> Error {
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

    /// Whole-column capabilities and any parameter restrictions. Native entries bind by type.
    fn supports(&self, op: AnalyticsOp, backing: BackingKind) -> Support;

    /// Check only the physical input this operator would consume. This probe
    /// must not allocate or initialize a device for cold graphs.
    fn has_cached_input(&self, _op: AnalyticsOp, _cache: &tg_model::BackendCache) -> bool {
        false
    }

    fn degree_centrality(
        &self,
        g: &GraphView<'_>,
        weighted: bool,
    ) -> Result<tg_core::ResultBuffer<f32>> {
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

    #[allow(clippy::too_many_arguments)]
    fn implicit_ppr_with_stats(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        cancel: &tg_core::CancellationToken,
        hook: Option<EntityAllReduceHook<'_>>,
    ) -> Result<(ImplicitPprResult, ImplicitPprStats)> {
        cancel.check()?;
        if hook.is_some() {
            return Err(unsupported_analytics_op(
                self.name(),
                AnalyticsOp::ImplicitPpr,
                "custom all_reduce_hook is not supported on this backend",
            ));
        }
        let result = self.implicit_ppr(features, seeds, alpha, max_iters, tol_l1)?;
        cancel.check()?;
        Ok((result, ImplicitPprStats::default()))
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
    ) -> Result<tg_core::ResultBuffer<f32>> {
        let _ = (g, k_samples, normalized);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::BetweennessCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn betweenness_centrality_with_stats(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
        normalized: bool,
        cancel: &tg_core::CancellationToken,
    ) -> Result<(tg_core::ResultBuffer<f32>, crate::BetweennessStats)> {
        cancel.check()?;
        let scores = self.betweenness_centrality(g, k_samples, normalized)?;
        cancel.check()?;
        let n = g.num_nodes();
        let pivots_evaluated = match k_samples {
            None => n,
            Some(k) => k.min(n),
        };
        Ok((
            scores,
            crate::BetweennessStats {
                pivots_evaluated,
                slots_initialized: usize::from(n > 0),
                max_live_slots: usize::from(n > 0),
            },
        ))
    }

    fn closeness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
    ) -> Result<tg_core::ResultBuffer<f32>> {
        let _ = (g, k_samples);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ClosenessCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn harmonic_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
    ) -> Result<tg_core::ResultBuffer<f32>> {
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
    ) -> Result<Option<(f32, tg_core::ResultBuffer<u32>)>> {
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

    fn k_core(&self, g: &GraphView<'_>) -> Result<tg_core::ResultBuffer<u32>> {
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
    ) -> Result<tg_core::ResultBuffer<f32>> {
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
