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
use super::state::GraphBacking;
use crate::builtin::global_registry;
use tg_core::{
    bfs_catalog_roaring, bfs_csr_roaring, bfs_delta_roaring, decode_roaring_bitmap,
    ppr_catalog_roaring, ppr_csr_roaring, ppr_delta_roaring,
};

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

impl Graph {
    /// Breadth-First Search hop distances (`0..num_nodes`, `u32::MAX` if unreachable or masked out)
    /// restricted strictly to vertices in portable `RoaringBitmap` bytes (`roaring_bytes`).
    pub fn bfs_roaring(&self, source: u32, roaring_bytes: &[u8]) -> Result<Vec<u32>> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return bfs_csr_roaring(&snap.csr, source, &bm);
                }
                if !state.delta.is_empty() {
                    return bfs_delta_roaring(&state.base_fragment.csr, &state.delta, source, &bm);
                }
                bfs_csr_roaring(&state.base_fragment.csr, source, &bm)
            }
            GraphBacking::DiskScanned { catalog } => bfs_catalog_roaring(catalog, source, &bm),
        }
    }

    /// Zero-copy PageRank restricted strictly to vertices in portable `RoaringBitmap` bytes
    /// (`roaring_bytes`), preserving `0..num_nodes` indexing (`0.0` outside the bitmap).
    pub fn pagerank_roaring(
        &self,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        roaring_bytes: &[u8],
    ) -> Result<PageRankResult> {
        self.ppr_roaring(&[], alpha, max_iters, tol_l1, roaring_bytes)
    }

    /// Zero-copy Personalized PageRank from `seeds` restricted strictly to vertices in portable
    /// `RoaringBitmap` bytes (`roaring_bytes`), preserving `0..num_nodes` indexing (`0.0` outside).
    pub fn ppr_roaring(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        roaring_bytes: &[u8],
    ) -> Result<PageRankResult> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        let budget = self.resource_budget();
        let output = budget.reserve_output::<f32>(self.num_nodes())?;
        let (scores, iterations, l1_residual, _converged) = match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    ppr_csr_roaring(&snap.csr, seeds, alpha, max_iters, tol_l1, &bm)?
                } else if !state.delta.is_empty() {
                    ppr_delta_roaring(
                        &state.base_fragment.csr,
                        &state.delta,
                        seeds,
                        alpha,
                        max_iters,
                        tol_l1,
                        &bm,
                    )?
                } else {
                    ppr_csr_roaring(
                        &state.base_fragment.csr,
                        seeds,
                        alpha,
                        max_iters,
                        tol_l1,
                        &bm,
                    )?
                }
            }
            GraphBacking::DiskScanned { catalog } => {
                ppr_catalog_roaring(catalog, seeds, alpha, max_iters, tol_l1, &bm)?
            }
        };
        Ok(PageRankResult {
            scores: output.into_buffer(scores)?,
            iterations,
            residual_l1: l1_residual,
        })
    }

    /// Leiden community detection restricted to vertices in portable `RoaringBitmap` bytes
    /// (`roaring_bytes`), mapping community IDs back to `0..num_nodes` (`u32::MAX` outside mask).
    pub fn leiden_roaring(&self, resolution: f32, roaring_bytes: &[u8]) -> Result<CommunityResult> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        let n = self.num_nodes();
        let limit = n.min(u32::MAX as usize) as u32;
        let allowed: Vec<u32> = bm.iter().take_while(|&u| u < limit).collect();
        if allowed.is_empty() {
            return Ok(CommunityResult {
                labels: vec![u32::MAX; n],
                num_communities: 0,
                modularity: 0.0,
            });
        }
        let sub = self.filter_nodes_roaring(roaring_bytes)?;
        let sub_res = sub.leiden(resolution)?;
        let mut full_labels = vec![u32::MAX; n];
        for (sub_idx, &orig_u) in allowed.iter().enumerate() {
            full_labels[orig_u as usize] = sub_res.labels[sub_idx];
        }
        Ok(CommunityResult {
            labels: full_labels,
            num_communities: sub_res.num_communities,
            modularity: sub_res.modularity,
        })
    }
}
