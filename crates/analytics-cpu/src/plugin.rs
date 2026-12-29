//! `LocalCpuAnalyticsPlugin` backend registration and operator dispatch.

use crate::{
    bfs,
    centrality::{
        self, compute_betweenness_centrality_cpu_with_stats,
        compute_betweenness_centrality_ooc_stream, compute_closeness_or_harmonic_ooc_stream,
    },
    community, compute_articulation_points_and_bridges_cpu, compute_astar_cpu,
    compute_bellman_ford_cpu, compute_bellman_ford_ooc_stream, compute_closeness_or_harmonic_cpu,
    compute_degree_centrality_cpu_rayon, compute_degree_centrality_ooc_stream,
    compute_find_cycle_cpu, compute_greedy_coloring_cpu,
    compute_implicit_ppr_disk_sharded_with_stats, compute_implicit_ppr_with_stats,
    compute_k_shortest_paths_cpu, compute_k_truss_cpu, compute_leiden_with_objective_cpu_rayon,
    compute_link_prediction_cpu_rayon, compute_louvain_cpu_rayon, compute_max_flow_cpu,
    compute_max_weight_matching_cpu, compute_propagate_cpu_rayon, compute_propagate_ooc_stream,
    compute_steiner_tree_cpu, mst, pagerank, spectral, statistics, traversal, wcc,
};
use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendTier, BellmanFordResult, BetweennessStats, ColoringResult,
    CommunityResult, EntityAllReduceHook, ErgmFitOpts, ErgmFitResult, ErgmGofOpts, ErgmGofResult,
    ErgmSimulateOpts, ImplicitPprResult, ImplicitPprStats, KTrussResult, LinkPredictionMetric,
    MatchingResult, MaxFlowResult, PropagateResult, PropagateSpec, QualityObjective, ShortestPath,
    Support,
};
use tg_core::{CancellationToken, CsrGraph, Result, ResultBuffer};
use tg_model::{BackingKind, FeatureView, GraphView};
use tg_statistics_cpu::{compute_ergm_fit_cpu, compute_ergm_gof_cpu, compute_ergm_simulate_cpu};

/// Built-in zero-GPU-dependency multi-core CPU analytics plugin (`"cpu"`).
#[derive(Debug, Default)]
pub struct LocalCpuAnalyticsPlugin;

impl AnalyticsPlugin for LocalCpuAnalyticsPlugin {
    fn implementations(&self) -> &[tg_backend::Implementation] {
        use tg_backend::{Implementation, SubgraphEntry};
        static IMPLEMENTATIONS: &[tg_backend::Implementation] = &[
            Implementation::ContextSubgraph(SubgraphEntry::Csr(tg_core::context_subgraph_csr)),
            Implementation::ContextSubgraph(SubgraphEntry::Delta(tg_core::context_subgraph_delta)),
            Implementation::ContextSubgraph(SubgraphEntry::Chunks(
                tg_core::context_subgraph_catalog,
            )),
            Implementation::CausalSubgraph(SubgraphEntry::Csr(tg_core::causal_subgraph_csr)),
            Implementation::CausalSubgraph(SubgraphEntry::Delta(tg_core::causal_subgraph_delta)),
            Implementation::CausalSubgraph(SubgraphEntry::Chunks(tg_core::causal_subgraph_catalog)),
            statistics::SBM_CSR,
            statistics::SBM_CHUNKS,
            statistics::ERGM_MPLE_CSR,
            statistics::ERGM_MCMCMLE_CSR,
            statistics::ERGM_SIMULATE_CSR,
            statistics::ERGM_GOF_CSR,
            mst::BORUVKA,
            mst::BORUVKA_CHUNKS,
            mst::KRUSKAL,
            bfs::RESIDENT,
            bfs::CHUNKS,
            wcc::RESIDENT,
            wcc::CHUNKS,
            wcc::PREFETCH,
            wcc::PAGED,
            pagerank::PULL,
            pagerank::RESIDENT,
            pagerank::CHUNKS,
            pagerank::PAGED_SCORES,
            pagerank::PAGED,
            spectral::EIGENVECTOR_PULL,
            spectral::EIGENVECTOR_STREAM,
            spectral::KATZ_PULL,
            spectral::KATZ_STREAM,
            spectral::HITS_PULL,
            spectral::HITS_STREAM,
            traversal::DIJKSTRA,
            traversal::DELTA,
            traversal::DISK_DIJKSTRA,
            traversal::TOPO,
            traversal::DISK_TOPO,
            traversal::TARJAN,
            traversal::UNDIRECTED,
            community::KCORE_CSR,
            community::KCORE_STREAM,
            community::LPA_CSR,
            community::LPA_STREAM,
            community::TRIANGLES_CSR,
            community::TRIANGLES_STREAM,
        ];
        IMPLEMENTATIONS
    }

    fn name(&self) -> &str {
        "cpu"
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalCpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        Ok(())
    }

    fn supports(&self, op: AnalyticsOp, backing: BackingKind) -> Support {
        if backing == BackingKind::InMemory {
            return Support::Full;
        }
        use AnalyticsOp::*;
        match op {
            Mst => {
                Support::Partial("Boruvka scans chunks, Kruskal requires a budgeted resident CSR")
            }
            DegreeCentrality
            | EigenvectorCentrality
            | KatzCentrality
            | PageRank
            | Ppr
            | ImplicitPpr
            | Hits
            | BetweennessCentrality
            | ClosenessCentrality
            | HarmonicCentrality
            | Bfs
            | Sssp
            | BellmanFord
            | Wcc
            | ContextSubgraph
            | CausalSubgraph
            | SbmFit
            | Toposort
            | Lpa
            | KCore
            | Triangles
            | ClusteringCoefficient => Support::Full,
            Propagate => Support::Partial(
                "undirected propagation on directed inputs requires a budgeted CSR",
            ),
            Astar | KShortestPaths | Scc | FindCycle | SteinerTree | ArticulationPoints
            | Bridges | MaxFlow | MaxWeightMatching | GreedyColoring | Leiden | Louvain
            | KTruss | LinkPrediction | ErgmFit | ErgmSimulate | ErgmGof => Support::Partial(
                "requires host budget for full CSR and respects an explicit TIDEGRAPH_MAX_MATERIALIZE_BYTES",
            ),
        }
    }

    fn degree_centrality(&self, g: &GraphView<'_>, weighted: bool) -> Result<Vec<f32>> {
        g.dispatch(
            |frag| Ok(compute_degree_centrality_cpu_rayon(&frag.csr, weighted)),
            |catalog| {
                if weighted {
                    centrality::compute_weighted_degree_centrality_ooc_stream(catalog)
                } else {
                    compute_degree_centrality_ooc_stream(catalog)
                }
            },
        )
    }

    fn implicit_ppr(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        Ok(self
            .implicit_ppr_with_stats(
                features,
                seeds,
                alpha,
                max_iters,
                tol_l1,
                &CancellationToken::default(),
                None,
            )?
            .0)
    }

    fn implicit_ppr_with_stats(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        cancel: &CancellationToken,
        hook: Option<EntityAllReduceHook<'_>>,
    ) -> Result<(ImplicitPprResult, ImplicitPprStats)> {
        let ws = features.workspace_with_cancellation(cancel.clone());
        match features {
            FeatureView::InMemory(b) => {
                compute_implicit_ppr_with_stats(b, &ws, seeds, alpha, max_iters, tol_l1, hook)
            }
            FeatureView::DiskSharded(catalog) => compute_implicit_ppr_disk_sharded_with_stats(
                catalog, &ws, seeds, alpha, max_iters, tol_l1, hook,
            ),
        }
    }

    fn betweenness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
        normalized: bool,
    ) -> Result<ResultBuffer<f32>> {
        Ok(self
            .betweenness_centrality_with_stats(
                g,
                k_samples,
                normalized,
                &CancellationToken::default(),
            )?
            .0)
    }

    fn betweenness_centrality_with_stats(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
        normalized: bool,
        cancel: &CancellationToken,
    ) -> Result<(ResultBuffer<f32>, BetweennessStats)> {
        let ws = g.workspace_with_cancellation(cancel.clone());
        g.dispatch(
            |frag| {
                compute_betweenness_centrality_cpu_with_stats(&frag.csr, &ws, k_samples, normalized)
            },
            |catalog| {
                let scores =
                    compute_betweenness_centrality_ooc_stream(catalog, &ws, k_samples, normalized)?;
                let n = catalog.num_nodes;
                let pivots_evaluated = match k_samples {
                    None => n,
                    Some(k) => centrality::select_pivot_samples(n, Some(k)).len(),
                };
                Ok((
                    scores,
                    BetweennessStats {
                        pivots_evaluated,
                        slots_initialized: usize::from(n > 0),
                        max_live_slots: usize::from(n > 0),
                    },
                ))
            },
        )
    }

    fn closeness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
    ) -> Result<Vec<f32>> {
        let ws = g.workspace();
        g.dispatch(
            |frag| compute_closeness_or_harmonic_cpu(&frag.csr, k_samples, false),
            |catalog| compute_closeness_or_harmonic_ooc_stream(catalog, &ws, k_samples, false),
        )
    }

    fn harmonic_centrality(&self, g: &GraphView<'_>, k_samples: Option<usize>) -> Result<Vec<f32>> {
        let ws = g.workspace();
        g.dispatch(
            |frag| compute_closeness_or_harmonic_cpu(&frag.csr, k_samples, true),
            |catalog| compute_closeness_or_harmonic_ooc_stream(catalog, &ws, k_samples, true),
        )
    }

    fn astar(
        &self,
        g: &GraphView<'_>,
        source: u32,
        target: u32,
        heuristic: &mut dyn FnMut(u32) -> f32,
    ) -> Result<Option<(f32, Vec<u32>)>> {
        g.with_csr_workspace("cpu", AnalyticsOp::Astar.as_str(), |csr, ws| {
            compute_astar_cpu(csr, ws, source, target, heuristic)
        })
    }

    fn articulation_points(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        g.with_csr(
            "cpu",
            AnalyticsOp::ArticulationPoints.as_str(),
            compute_articulation_points_and_bridges_cpu,
        )
        .map(|pair| pair.0)
    }

    fn bridges(&self, g: &GraphView<'_>) -> Result<Vec<(u32, u32)>> {
        g.with_csr(
            "cpu",
            AnalyticsOp::Bridges.as_str(),
            compute_articulation_points_and_bridges_cpu,
        )
        .map(|pair| pair.1)
    }

    fn leiden(
        &self,
        g: &GraphView<'_>,
        resolution: f32,
        objective: QualityObjective,
    ) -> Result<CommunityResult> {
        g.with_csr_workspace("cpu", AnalyticsOp::Leiden.as_str(), |csr, ws| {
            compute_leiden_with_objective_cpu_rayon(csr, ws, resolution, 10, objective)
        })
    }

    fn louvain(&self, g: &GraphView<'_>, resolution: f32) -> Result<CommunityResult> {
        g.with_csr_workspace("cpu", AnalyticsOp::Louvain.as_str(), |csr, ws| {
            compute_louvain_cpu_rayon(csr, ws, resolution, 10)
        })
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        g.dispatch(
            |frag| compute_propagate_cpu_rayon(&frag.csr, spec),
            |catalog| compute_propagate_ooc_stream(catalog, spec),
        )
    }

    fn bellman_ford(&self, g: &GraphView<'_>, source: u32) -> Result<BellmanFordResult> {
        g.dispatch(
            |frag| compute_bellman_ford_cpu(&frag.csr, source),
            |catalog| compute_bellman_ford_ooc_stream(catalog, source),
        )
    }

    fn k_shortest_paths(
        &self,
        g: &GraphView<'_>,
        source: u32,
        target: u32,
        k: usize,
    ) -> Result<Vec<ShortestPath>> {
        g.with_csr("cpu", AnalyticsOp::KShortestPaths.as_str(), |csr| {
            compute_k_shortest_paths_cpu(csr, source, target, k)
        })
    }

    fn find_cycle(&self, g: &GraphView<'_>, source: Option<u32>) -> Result<Option<Vec<u32>>> {
        g.with_csr("cpu", AnalyticsOp::FindCycle.as_str(), |csr| {
            compute_find_cycle_cpu(csr, source)
        })
    }

    fn max_flow(&self, g: &GraphView<'_>, source: u32, sink: u32) -> Result<MaxFlowResult> {
        g.with_csr("cpu", AnalyticsOp::MaxFlow.as_str(), |csr| {
            compute_max_flow_cpu(csr, source, sink)
        })
    }

    fn k_truss(&self, g: &GraphView<'_>) -> Result<KTrussResult> {
        g.with_csr("cpu", AnalyticsOp::KTruss.as_str(), compute_k_truss_cpu)
    }

    fn greedy_coloring(&self, g: &GraphView<'_>) -> Result<ColoringResult> {
        g.with_csr(
            "cpu",
            AnalyticsOp::GreedyColoring.as_str(),
            compute_greedy_coloring_cpu,
        )
    }

    fn link_prediction(
        &self,
        g: &GraphView<'_>,
        pairs: &[(u32, u32)],
        metric: LinkPredictionMetric,
    ) -> Result<Vec<f32>> {
        g.with_csr("cpu", AnalyticsOp::LinkPrediction.as_str(), |csr| {
            compute_link_prediction_cpu_rayon(csr, pairs, metric)
        })
    }

    fn max_weight_matching(
        &self,
        g: &GraphView<'_>,
        max_cardinality: bool,
    ) -> Result<MatchingResult> {
        g.with_csr("cpu", AnalyticsOp::MaxWeightMatching.as_str(), |csr| {
            compute_max_weight_matching_cpu(csr, max_cardinality)
        })
    }

    fn steiner_tree(&self, g: &GraphView<'_>, terminals: &[u32]) -> Result<Vec<(u32, u32, f32)>> {
        g.with_csr("cpu", AnalyticsOp::SteinerTree.as_str(), |csr| {
            compute_steiner_tree_cpu(csr, terminals)
        })
    }

    fn ergm_fit(&self, g: &GraphView<'_>, opts: &ErgmFitOpts) -> Result<ErgmFitResult> {
        g.with_csr_workspace("cpu", AnalyticsOp::ErgmFit.as_str(), |csr, ws| {
            compute_ergm_fit_cpu(csr, ws, opts)
        })
    }

    fn ergm_simulate(&self, g: &GraphView<'_>, opts: &ErgmSimulateOpts) -> Result<CsrGraph> {
        g.with_csr_workspace("cpu", AnalyticsOp::ErgmSimulate.as_str(), |csr, ws| {
            compute_ergm_simulate_cpu(csr, ws, opts)
        })
    }

    fn ergm_gof(&self, g: &GraphView<'_>, opts: &ErgmGofOpts) -> Result<ErgmGofResult> {
        g.with_csr_workspace("cpu", AnalyticsOp::ErgmGof.as_str(), |csr, ws| {
            compute_ergm_gof_cpu(csr, ws, opts)
        })
    }
}
