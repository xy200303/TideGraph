//! Typed analytics entry points. Resolve once before entering any compute loop.

use std::sync::Arc;

use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BellmanFordResult, ColoringResult, CommunityResult, Engine,
    KTrussResult, LinkPredictionMetric, MatchingResult, MaxFlowResult, PageRankResult,
    PropagateResult, PropagateSpec, QualityObjective, ShortestPath, TriangleResult, resolve_engine,
};
use tg_core::Result;
use tg_model::GraphView;

use super::Graph;
use crate::builtin::global_registry;

impl Graph {
    pub(super) fn analytics(
        &self,
        engine: Engine,
        op: AnalyticsOp,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, GraphView<'_>)> {
        let view = self.view()?;
        let plugin = global_registry().resolve_analytics(
            &engine,
            op,
            view.backing_kind(),
            view.num_edges(),
            Some(view.cache),
        )?;
        Ok((plugin, view))
    }

    /// Normalized out-degree centrality ($\frac{d(u)}{N-1}$).
    pub fn degree_centrality(&self) -> Result<Vec<f32>> {
        self.degree_centrality_on(false, resolve_engine(None)?)
    }

    /// Normalized degree or weighted strength centrality with explicit [`Engine`].
    pub fn degree_centrality_on(&self, weighted: bool, engine: Engine) -> Result<Vec<f32>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::DegreeCentrality)?;
        plugin.degree_centrality(&view, weighted)
    }

    /// PageRank stationary centrality (`alpha = 0.85`).
    pub fn pagerank(&self, alpha: f32, max_iters: u32, tol_l1: f32) -> Result<PageRankResult> {
        self.pagerank_on(alpha, max_iters, tol_l1, resolve_engine(None)?)
    }

    /// PageRank with explicit [`Engine`].
    pub fn pagerank_on(
        &self,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Engine,
    ) -> Result<PageRankResult> {
        self.rank_column(
            engine,
            None,
            tg_backend::PageRankParams {
                alpha,
                max_iters,
                tol_l1,
            },
        )
    }

    /// Explicit-graph Personalized PageRank over `seeds`.
    pub fn ppr(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        self.ppr_on(seeds, alpha, max_iters, tol_l1, resolve_engine(None)?)
    }

    /// Explicit-graph Personalized PageRank with explicit [`Engine`].
    pub fn ppr_on(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Engine,
    ) -> Result<PageRankResult> {
        self.rank_column(
            engine,
            Some(seeds),
            tg_backend::PageRankParams {
                alpha,
                max_iters,
                tol_l1,
            },
        )
    }

    /// Brandes Betweenness Centrality (`k_samples = None` runs exact Brandes; `Some(K)` runs parallel $K$-pivot sampling).
    pub fn betweenness_centrality(
        &self,
        k_samples: Option<usize>,
        normalized: bool,
    ) -> Result<Vec<f32>> {
        self.betweenness_centrality_on(k_samples, normalized, resolve_engine(None)?)
    }

    /// Betweenness Centrality with explicit [`Engine`].
    pub fn betweenness_centrality_on(
        &self,
        k_samples: Option<usize>,
        normalized: bool,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::BetweennessCentrality)?;
        plugin.betweenness_centrality(&view, k_samples, normalized)
    }

    /// Wasserman-Faust disconnected-safe Closeness Centrality (`k_samples = None` exact all-pairs;
    /// `Some(K)` unbiased $K$-pivot sampling approximation with $O(1/\sqrt{K})$ error).
    pub fn closeness_centrality(&self, k_samples: Option<usize>) -> Result<Vec<f32>> {
        self.closeness_centrality_on(k_samples, resolve_engine(None)?)
    }

    /// Closeness Centrality with explicit [`Engine`].
    pub fn closeness_centrality_on(
        &self,
        k_samples: Option<usize>,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::ClosenessCentrality)?;
        plugin.closeness_centrality(&view, k_samples)
    }

    /// Harmonic Centrality ($\frac{1}{N-1} \sum_{v \neq u} \frac{1}{d(u, v)}$; `k_samples = None`
    /// exact all-pairs, `Some(K)` $K$-pivot sampling approximation).
    pub fn harmonic_centrality(&self, k_samples: Option<usize>) -> Result<Vec<f32>> {
        self.harmonic_centrality_on(k_samples, resolve_engine(None)?)
    }

    /// Harmonic Centrality with explicit [`Engine`].
    pub fn harmonic_centrality_on(
        &self,
        k_samples: Option<usize>,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::HarmonicCentrality)?;
        plugin.harmonic_centrality(&view, k_samples)
    }

    /// Point-to-point shortest path via native CSR binary-heap `A*` (`heuristic = 0.0`).
    pub fn astar(&self, source: u32, target: u32) -> Result<Option<(f32, Vec<u32>)>> {
        self.astar_with_heuristic_on(source, target, |_| 0.0, resolve_engine(None)?)
    }

    /// Point-to-point `A*` with custom admissible heuristic and explicit [`Engine`].
    pub fn astar_with_heuristic_on<H>(
        &self,
        source: u32,
        target: u32,
        mut heuristic: H,
        engine: Engine,
    ) -> Result<Option<(f32, Vec<u32>)>>
    where
        H: FnMut(u32) -> f32,
    {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::Astar)?;
        plugin.astar(&view, source, target, &mut heuristic)
    }

    /// Cut-vertices (articulation points) whose removal disconnects a component.
    pub fn articulation_points(&self) -> Result<Vec<u32>> {
        self.articulation_points_on(resolve_engine(None)?)
    }

    /// Articulation points with explicit [`Engine`].
    pub fn articulation_points_on(&self, engine: Engine) -> Result<Vec<u32>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::ArticulationPoints)?;
        plugin.articulation_points(&view)
    }

    /// Bridge edges `(u, v)` whose removal disconnects a component.
    pub fn bridges(&self) -> Result<Vec<(u32, u32)>> {
        self.bridges_on(resolve_engine(None)?)
    }

    /// Bridge edges with explicit [`Engine`].
    pub fn bridges_on(&self, engine: Engine) -> Result<Vec<(u32, u32)>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::Bridges)?;
        plugin.bridges(&view)
    }

    /// Multi-level Leiden community clustering with Modularity ($Q$) (`[Heuristic]`: modularity/CPM
    /// maximization is NP-hard; uses local moving + connectivity-guaranteed refinement).
    pub fn leiden(&self, resolution: f32) -> Result<CommunityResult> {
        self.leiden_on(
            resolution,
            QualityObjective::Modularity,
            resolve_engine(None)?,
        )
    }

    /// Multi-level Leiden clustering with explicit [`QualityObjective`] (`Modularity` or `Cpm`) and [`Engine`].
    pub fn leiden_on(
        &self,
        resolution: f32,
        objective: QualityObjective,
        engine: Engine,
    ) -> Result<CommunityResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::Leiden)?;
        plugin.leiden(&view, resolution, objective)
    }

    /// Multi-level Louvain modularity community clustering (`[Heuristic]` local modularity aggregation).
    pub fn louvain(&self, resolution: f32) -> Result<CommunityResult> {
        self.louvain_on(resolution, resolve_engine(None)?)
    }

    /// Louvain clustering with explicit [`Engine`].
    pub fn louvain_on(&self, resolution: f32, engine: Engine) -> Result<CommunityResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::Louvain)?;
        plugin.louvain(&view, resolution)
    }

    /// Parallel weighted Label Propagation (`lpa`, `[Heuristic]` iterative neighbor-weight voting).
    pub fn lpa(&self, max_iters: u32) -> Result<CommunityResult> {
        self.lpa_on(max_iters, resolve_engine(None)?)
    }

    /// Label Propagation with explicit [`Engine`].
    pub fn lpa_on(&self, max_iters: u32, engine: Engine) -> Result<CommunityResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::Lpa)?;
        plugin.lpa(&view, max_iters)
    }

    /// Batagelj-Zaversnik $O(N + |E|)$ K-Core decomposition.
    pub fn k_core(&self) -> Result<Vec<u32>> {
        self.k_core_on(resolve_engine(None)?)
    }

    /// K-Core decomposition with explicit [`Engine`].
    pub fn k_core_on(&self, engine: Engine) -> Result<Vec<u32>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::KCore)?;
        plugin.k_core(&view)
    }

    /// Degree-Ordered DAG Wedge Intersection triangle counting & local/global clustering coefficients.
    pub fn triangles(&self) -> Result<TriangleResult> {
        self.triangles_on(resolve_engine(None)?)
    }

    /// Triangle counting & clustering coefficients with explicit [`Engine`].
    pub fn triangles_on(&self, engine: Engine) -> Result<TriangleResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::Triangles)?;
        plugin.triangles(&view)
    }

    /// Per-vertex local clustering coefficients (`length == num_nodes`).
    pub fn clustering_coefficient(&self) -> Result<tg_core::ResultBuffer<f32>> {
        self.clustering_coefficient_on(resolve_engine(None)?)
    }

    /// Per-vertex local clustering coefficients with explicit [`Engine`].
    pub fn clustering_coefficient_on(&self, engine: Engine) -> Result<tg_core::ResultBuffer<f32>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::ClusteringCoefficient)?;
        plugin.clustering_coefficient(&view)
    }

    /// Synchronous programmable message passing / generalized semiring (`propagate`) on current [`Engine`].
    pub fn propagate(&self, spec: &PropagateSpec) -> Result<PropagateResult> {
        self.propagate_on(spec, resolve_engine(None)?)
    }

    /// Synchronous programmable message passing / generalized semiring with explicit [`Engine`].
    pub fn propagate_on(&self, spec: &PropagateSpec, engine: Engine) -> Result<PropagateResult> {
        spec.graph_inputs(self.num_nodes(), self.has_timestamps(), self.is_directed())?;
        let (plugin, view) = self.analytics(engine, AnalyticsOp::Propagate)?;
        plugin.propagate(&view, spec)
    }

    /// Single-source negative-weight shortest paths + reachable negative-cycle detection (`bellman_ford`).
    pub fn bellman_ford(&self, source: u32) -> Result<BellmanFordResult> {
        self.bellman_ford_on(source, resolve_engine(None)?)
    }

    /// Bellman-Ford shortest paths with explicit [`Engine`].
    pub fn bellman_ford_on(&self, source: u32, engine: Engine) -> Result<BellmanFordResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::BellmanFord)?;
        plugin.bellman_ford(&view, source)
    }

    /// Yen's Top-$K$ loopless simple shortest paths from `source` to `target`.
    pub fn k_shortest_paths(
        &self,
        source: u32,
        target: u32,
        k: usize,
    ) -> Result<Vec<ShortestPath>> {
        self.k_shortest_paths_on(source, target, k, resolve_engine(None)?)
    }

    /// Yen's Top-$K$ loopless simple shortest paths with explicit [`Engine`].
    pub fn k_shortest_paths_on(
        &self,
        source: u32,
        target: u32,
        k: usize,
        engine: Engine,
    ) -> Result<Vec<ShortestPath>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::KShortestPaths)?;
        plugin.k_shortest_paths(&view, source, target, k)
    }

    /// Iterative cycle witness extraction (`None` if acyclic; `Some(vertices)` if a cycle exists).
    pub fn find_cycle(&self, source: Option<u32>) -> Result<Option<Vec<u32>>> {
        self.find_cycle_on(source, resolve_engine(None)?)
    }

    /// Cycle witness extraction with explicit [`Engine`].
    pub fn find_cycle_on(&self, source: Option<u32>, engine: Engine) -> Result<Option<Vec<u32>>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::FindCycle)?;
        plugin.find_cycle(&view, source)
    }

    /// Dinic maximum `s-t` flow and minimum `s-t` cut partition using edge weights as capacities.
    pub fn max_flow(&self, source: u32, sink: u32) -> Result<MaxFlowResult> {
        self.max_flow_on(source, sink, resolve_engine(None)?)
    }

    /// Dinic maximum `s-t` flow and minimum `s-t` cut with explicit [`Engine`].
    pub fn max_flow_on(&self, source: u32, sink: u32, engine: Engine) -> Result<MaxFlowResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::MaxFlow)?;
        plugin.max_flow(&view, source, sink)
    }

    /// Wang-Cheng $O(|E|^{1.5})$ triangle-support edge peeling (`k_truss`).
    pub fn k_truss(&self) -> Result<KTrussResult> {
        self.k_truss_on(resolve_engine(None)?)
    }

    /// K-Truss edge decomposition with explicit [`Engine`].
    pub fn k_truss_on(&self, engine: Engine) -> Result<KTrussResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::KTruss)?;
        plugin.k_truss(&view)
    }

    /// Welsh-Powell degree-descending greedy proper vertex coloring (`[Heuristic Upper Bound]`:
    /// minimum chromatic number $\chi(G)$ is NP-hard; guarantees conflict-free coloring with `num_colors >= χ(G)`).
    pub fn greedy_coloring(&self) -> Result<ColoringResult> {
        self.greedy_coloring_on(resolve_engine(None)?)
    }

    /// Greedy vertex coloring with explicit [`Engine`].
    pub fn greedy_coloring_on(&self, engine: Engine) -> Result<ColoringResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::GreedyColoring)?;
        plugin.greedy_coloring(&view)
    }

    /// Parallel topological link prediction scores over `(u, v)` candidate pairs.
    pub fn link_prediction(
        &self,
        pairs: &[(u32, u32)],
        metric: LinkPredictionMetric,
    ) -> Result<Vec<f32>> {
        self.link_prediction_on(pairs, metric, resolve_engine(None)?)
    }

    /// Link prediction scores with explicit [`Engine`].
    pub fn link_prediction_on(
        &self,
        pairs: &[(u32, u32)],
        metric: LinkPredictionMetric,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::LinkPrediction)?;
        plugin.link_prediction(&view, pairs, metric)
    }

    /// General-graph Edmonds Blossom maximum-weight matching.
    pub fn max_weight_matching(&self, max_cardinality: bool) -> Result<MatchingResult> {
        self.max_weight_matching_on(max_cardinality, resolve_engine(None)?)
    }

    /// Edmonds Blossom maximum-weight matching with explicit [`Engine`].
    pub fn max_weight_matching_on(
        &self,
        max_cardinality: bool,
        engine: Engine,
    ) -> Result<MatchingResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::MaxWeightMatching)?;
        plugin.max_weight_matching(&view, max_cardinality)
    }

    /// Kou-Markowsky-Berman $2(1 - 1/|L|)$-approximation Steiner Tree over `terminals`
    /// (general graph Steiner Tree is NP-hard; returns a bounded-ratio approximate tree).
    pub fn steiner_tree(&self, terminals: &[u32]) -> Result<Vec<(u32, u32, f32)>> {
        self.steiner_tree_on(terminals, resolve_engine(None)?)
    }

    /// Kou-Markowsky-Berman $2(1 - 1/|L|)$-approximation Steiner Tree with explicit [`Engine`].
    pub fn steiner_tree_on(
        &self,
        terminals: &[u32],
        engine: Engine,
    ) -> Result<Vec<(u32, u32, f32)>> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::SteinerTree)?;
        plugin.steiner_tree(&view, terminals)
    }
}
