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

/// Local kernels receive only the input they can consume. Csr explicitly
/// permits a budget-checked materialization when no chunk entry exists.
#[derive(Clone, Copy)]
pub enum GraphEntry<C, R, D> {
    Csr(C),
    Resident(R),
    Chunks(D),
}

impl<C, R, D> GraphEntry<C, R, D> {
    fn backing(&self) -> BackingKind {
        match self {
            Self::Csr(_) | Self::Resident(_) => BackingKind::InMemory,
            Self::Chunks(_) => BackingKind::DiskScanned,
        }
    }
}

// Declare each whole-result signature once. The enum and the default plugin
// methods use the same argument types, including borrowed inputs and callbacks.
macro_rules! graph_operations {
    ($apply:ident) => {
        $apply! {
            DegreeCentrality => degree_centrality(weighted: bool) -> tg_core::ResultBuffer<f32>;
            EigenvectorCentrality => eigenvector_centrality(max_iters: u32, tol: f32) -> PageRankResult;
            KatzCentrality => katz_centrality(alpha: f32, beta: f32, max_iters: u32, tol: f32) -> PageRankResult;
            PageRank => pagerank(alpha: f32, max_iters: u32, tol_l1: f32) -> PageRankResult;
            Ppr => ppr(seeds: &[u32], alpha: f32, max_iters: u32, tol_l1: f32) -> PageRankResult;
            Hits => hits(max_iters: u32, tol: f32) -> HitsResult;
            BetweennessCentrality => registered_betweenness(k_samples: Option<usize>, normalized: bool, ws: &tg_core::Workspace) -> (tg_core::ResultBuffer<f32>, crate::BetweennessStats);
            ClosenessCentrality => closeness_centrality(k_samples: Option<usize>) -> tg_core::ResultBuffer<f32>;
            HarmonicCentrality => harmonic_centrality(k_samples: Option<usize>) -> tg_core::ResultBuffer<f32>;
            Bfs => bfs(source: u32) -> Vec<u32>;
            Sssp => sssp(source: u32, delta: f32) -> Vec<f32>;
            Astar => astar(source: u32, target: u32, heuristic: &mut dyn FnMut(u32) -> f32) -> Option<(f32, tg_core::ResultBuffer<u32>)>;
            Wcc => wcc() -> Vec<u32>;
            Scc => scc() -> Vec<u32>;
            Toposort => toposort() -> Vec<u32>;
            ArticulationPoints => articulation_points() -> Vec<u32>;
            Bridges => bridges() -> Vec<(u32, u32)>;
            Leiden => leiden(resolution: f32, objective: QualityObjective) -> CommunityResult;
            Louvain => louvain(resolution: f32) -> CommunityResult;
            Lpa => lpa(max_iters: u32) -> CommunityResult;
            KCore => k_core() -> tg_core::ResultBuffer<u32>;
            Triangles => triangles() -> TriangleResult;
            Propagate => propagate(spec: &PropagateSpec) -> PropagateResult;
            BellmanFord => bellman_ford(source: u32) -> BellmanFordResult;
            KShortestPaths => k_shortest_paths(source: u32, target: u32, k: usize) -> Vec<ShortestPath>;
            FindCycle => find_cycle(source: Option<u32>) -> Option<Vec<u32>>;
            MaxFlow => max_flow(source: u32, sink: u32) -> MaxFlowResult;
            KTruss => k_truss() -> KTrussResult;
            GreedyColoring => greedy_coloring() -> ColoringResult;
            LinkPrediction => link_prediction(pairs: &[(u32, u32)], metric: LinkPredictionMetric) -> tg_core::ResultBuffer<f32>;
            MaxWeightMatching => max_weight_matching(max_cardinality: bool) -> MatchingResult;
            SteinerTree => steiner_tree(terminals: &[u32]) -> Vec<(u32, u32, f32)>;
        }
    };
}

macro_rules! graph_kernels {
    ($($op:ident => $method:ident($($arg:ident: $ty:ty),*) -> $out:ty;)+) => {
        #[derive(Clone, Copy)]
        pub enum GraphKernel {
            $($op(GraphEntry<
                fn(&tg_core::CsrGraph, $($ty),*) -> Result<$out>,
                fn(&tg_model::Fragment, &tg_model::BackendCache, $($ty),*) -> Result<$out>,
                fn(&tg_core::DiskGraphCatalog, $($ty),*) -> Result<$out>,
            >),)+
        }
        impl GraphKernel {
            pub fn operation(&self) -> AnalyticsOp {
                match self { $(Self::$op(_) => AnalyticsOp::$op,)+ }
            }
            pub fn backing(&self) -> BackingKind {
                match self { $(Self::$op(entry) => entry.backing(),)+ }
            }
            fn permits_materialization(&self) -> bool {
                match self { $(Self::$op(entry) => matches!(entry, GraphEntry::Csr(_)),)+ }
            }
        }
    };
}
graph_operations!(graph_kernels);

impl GraphKernel {
    fn select(
        entries: &[crate::Implementation],
        op: AnalyticsOp,
        backing: BackingKind,
    ) -> Option<Self> {
        let mut convert = None;
        for entry in entries {
            if let crate::Implementation::Graph(k) = entry
                && k.operation() == op
            {
                if k.backing() == backing {
                    return Some(*k);
                }
                if k.permits_materialization() {
                    convert = Some(*k);
                }
            }
        }
        convert
    }
}

macro_rules! graph_methods {
    ($($op:ident => $method:ident($($arg:ident: $ty:ty),*) -> $out:ty;)+) => {
        $(fn $method(&self, g: &GraphView<'_>, $($arg: $ty),*) -> Result<$out> {
            let op = AnalyticsOp::$op;
            match (GraphKernel::select(self.implementations(), op, g.backing_kind()), g.storage) {
                (Some(GraphKernel::$op(GraphEntry::Resident(run))), tg_model::GraphStorageView::InMemory(f)) =>
                    run(f, g.cache, $($arg),*),
                (Some(GraphKernel::$op(GraphEntry::Chunks(run))), tg_model::GraphStorageView::DiskScanned(c)) =>
                    run(c, $($arg),*),
                (Some(GraphKernel::$op(GraphEntry::Csr(run))), _) =>
                    g.with_csr(self.name(), op.as_str(), |csr| run(csr, $($arg),*)),
                _ => Err(unsupported_analytics_op(self.name(), op, "no kernel for this graph layout")),
            }
        })+
    };
}

type ImplicitRun<T> = fn(
    &T,
    &tg_core::Workspace,
    &[u32],
    f32,
    u32,
    f32,
    Option<EntityAllReduceHook<'_>>,
) -> Result<(ImplicitPprResult, ImplicitPprStats)>;

#[derive(Clone, Copy)]
pub enum ImplicitPprEntry {
    Resident(ImplicitRun<tg_core::BipartiteFeatureSet>),
    Chunks(ImplicitRun<tg_core::DiskFeatureCatalog>),
}

impl ImplicitPprEntry {
    pub fn backing(&self) -> BackingKind {
        match self {
            Self::Resident(_) => BackingKind::InMemory,
            Self::Chunks(_) => BackingKind::DiskScanned,
        }
    }
    fn select(entries: &[crate::Implementation], backing: BackingKind) -> Option<Self> {
        entries.iter().find_map(|entry| match entry {
            crate::Implementation::ImplicitPpr(k) if k.backing() == backing => Some(*k),
            _ => None,
        })
    }
}

// Delegating plugins may call an owner directly, without the runtime planner.
// Resolve the same solver and method as the planned path.
fn registered_ergm(
    plugin: &(impl AnalyticsPlugin + ?Sized),
    op: AnalyticsOp,
    method: Option<crate::ErgmMethod>,
) -> Result<crate::ErgmEntry> {
    crate::ergm::ergm_kernel(plugin.implementations(), op, method)
        .map_err(|reason| unsupported_analytics_op(plugin.name(), op, reason))?
        .map(|kernel| kernel.entry)
        .ok_or_else(|| unsupported_analytics_op(plugin.name(), op, "no registered ERGM solver"))
}

/// Pluggable graph analytics backend contract.
///
/// Local implementations provide typed entries. Stateful clients may implement
/// whole calls directly and declare their support for those calls.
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
    fn supports(&self, op: AnalyticsOp, backing: BackingKind) -> Support {
        let entries = self.implementations();
        if op == AnalyticsOp::ImplicitPpr {
            return if ImplicitPprEntry::select(entries, backing).is_some() {
                Support::Full
            } else {
                Support::None("no implicit PPR kernel for this feature layout")
            };
        }
        // Local clustering is the local column of the triangle result.
        let key = if op == AnalyticsOp::ClusteringCoefficient {
            AnalyticsOp::Triangles
        } else {
            op
        };
        if let Some(kernel) = GraphKernel::select(entries, key, backing) {
            if kernel.backing() != backing {
                return Support::Partial(
                    "requires host budget for full CSR and respects an explicit TIDEGRAPH_MAX_MATERIALIZE_BYTES",
                );
            }
            if op == AnalyticsOp::Propagate && backing == BackingKind::DiskScanned {
                return Support::Partial(
                    "undirected propagation on directed inputs requires a budgeted CSR",
                );
            }
            return Support::Full;
        }
        if entries
            .iter()
            .any(|k| !matches!(k, crate::Implementation::Graph(_)) && k.provides(op))
        {
            return match (backing, op) {
                (BackingKind::DiskScanned, AnalyticsOp::Mst) => Support::Partial(
                    "Boruvka scans chunks, Kruskal requires a budgeted resident CSR",
                ),
                (
                    BackingKind::DiskScanned,
                    AnalyticsOp::Scc
                    | AnalyticsOp::ErgmFit
                    | AnalyticsOp::ErgmSimulate
                    | AnalyticsOp::ErgmGof,
                ) => Support::Partial(
                    "requires host budget for full CSR and respects an explicit TIDEGRAPH_MAX_MATERIALIZE_BYTES",
                ),
                _ => Support::Full,
            };
        }
        Support::None("no registered kernel for this input")
    }

    graph_operations!(graph_methods);

    /// Check only the physical input this operator would consume. This probe
    /// must not allocate or initialize a device for cold graphs.
    fn has_cached_input(&self, _op: AnalyticsOp, _cache: &tg_model::BackendCache) -> bool {
        false
    }

    fn implicit_ppr(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        if ImplicitPprEntry::select(self.implementations(), features.backing_kind()).is_none() {
            return Err(unsupported_analytics_op(
                self.name(),
                AnalyticsOp::ImplicitPpr,
                "no kernel for this feature layout",
            ));
        }
        Ok(self
            .implicit_ppr_with_stats(
                features,
                seeds,
                alpha,
                max_iters,
                tol_l1,
                &tg_core::CancellationToken::default(),
                None,
            )?
            .0)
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
        if let Some(entry) =
            ImplicitPprEntry::select(self.implementations(), features.backing_kind())
        {
            let ws = features.workspace_with_cancellation(cancel.clone());
            return match (entry, features) {
                (ImplicitPprEntry::Resident(run), FeatureView::InMemory(b)) => {
                    run(b, &ws, seeds, alpha, max_iters, tol_l1, hook)
                }
                (ImplicitPprEntry::Chunks(run), FeatureView::DiskSharded(c)) => {
                    run(c, &ws, seeds, alpha, max_iters, tol_l1, hook)
                }
                _ => Err(unsupported_analytics_op(
                    self.name(),
                    AnalyticsOp::ImplicitPpr,
                    "incompatible feature layout",
                )),
            };
        }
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

    fn betweenness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
        normalized: bool,
    ) -> Result<tg_core::ResultBuffer<f32>> {
        Ok(self
            .registered_betweenness(g, k_samples, normalized, &g.workspace())?
            .0)
    }

    fn betweenness_centrality_with_stats(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
        normalized: bool,
        cancel: &tg_core::CancellationToken,
    ) -> Result<(tg_core::ResultBuffer<f32>, crate::BetweennessStats)> {
        cancel.check()?;
        if GraphKernel::select(
            self.implementations(),
            AnalyticsOp::BetweennessCentrality,
            g.backing_kind(),
        )
        .is_some()
        {
            return self.registered_betweenness(
                g,
                k_samples,
                normalized,
                &g.workspace_with_cancellation(cancel.clone()),
            );
        }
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

    fn clustering_coefficient(&self, g: &GraphView<'_>) -> Result<tg_core::ResultBuffer<f32>> {
        Ok(self.triangles(g)?.local_clustering)
    }

    fn ergm_fit(&self, g: &GraphView<'_>, opts: &ErgmFitOpts) -> Result<ErgmFitResult> {
        let op = AnalyticsOp::ErgmFit;
        let crate::ErgmEntry::FitCsr(solve) = registered_ergm(self, op, Some(opts.method))? else {
            return Err(Error::Internal("invalid ERGM fit registration".into()));
        };
        g.with_csr_workspace(self.name(), op.as_str(), |csr, ws| solve(csr, ws, opts))
    }

    fn ergm_simulate(
        &self,
        g: &GraphView<'_>,
        opts: &ErgmSimulateOpts,
    ) -> Result<tg_core::CsrGraph> {
        let op = AnalyticsOp::ErgmSimulate;
        let crate::ErgmEntry::SimulateCsr(solve) = registered_ergm(self, op, None)? else {
            return Err(Error::Internal("invalid ERGM simulate registration".into()));
        };
        g.with_csr_workspace(self.name(), op.as_str(), |csr, ws| solve(csr, ws, opts))
    }

    fn ergm_gof(&self, g: &GraphView<'_>, opts: &ErgmGofOpts) -> Result<ErgmGofResult> {
        let op = AnalyticsOp::ErgmGof;
        let crate::ErgmEntry::GofCsr(solve) = registered_ergm(self, op, None)? else {
            return Err(Error::Internal("invalid ERGM gof registration".into()));
        };
        g.with_csr_workspace(self.name(), op.as_str(), |csr, ws| solve(csr, ws, opts))
    }
}
