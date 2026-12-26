//! `tg-analytics-cpu`: Pure multi-core native CSR CPU implementation of all 37 graph analytics
//! operators across `InMemory` and `DiskScanned` graphs, exposed via [`LocalCpuAnalyticsPlugin`].

pub mod advanced;
pub mod centrality;
pub mod community;
pub mod ergm;
pub mod implicit_bi;
pub mod propagate;
pub mod traversal;

use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendTier, BellmanFordResult, ColoringResult, CommunityResult,
    ErgmFitOpts, ErgmFitResult, ErgmGofOpts, ErgmGofResult, ErgmSimulateOpts, HitsResult,
    ImplicitPprResult, KTrussResult, LinkPredictionMetric, MatchingResult, MaxFlowResult,
    PageRankResult, PropagateResult, PropagateSpec, QualityObjective, ShortestPath, Support,
    TriangleResult,
};
use tg_core::{CsrGraph, Result};
use tg_model::{BackingKind, FeatureView, GraphStorageView, GraphView};

pub use advanced::{
    compute_bellman_ford_cpu, compute_bellman_ford_ooc_stream, compute_find_cycle_cpu,
    compute_greedy_coloring_cpu, compute_k_shortest_paths_cpu, compute_k_truss_cpu,
    compute_link_prediction_cpu_rayon, compute_max_flow_cpu, compute_max_weight_matching_cpu,
    compute_steiner_tree_cpu,
};
pub use centrality::{
    compute_betweenness_centrality_cpu, compute_closeness_or_harmonic_cpu,
    compute_degree_centrality_cpu_rayon, compute_degree_centrality_ooc_stream,
    compute_eigenvector_centrality_cpu_rayon, compute_eigenvector_centrality_ooc_stream,
    compute_hits_cpu_rayon, compute_hits_ooc_stream, compute_katz_centrality_cpu_rayon,
    compute_katz_centrality_ooc_stream, compute_pagerank_cpu_rayon, compute_pagerank_ooc_stream,
    compute_ppr_cpu_rayon, compute_ppr_ooc_stream,
};
pub use community::{
    compute_k_core_cpu, compute_k_core_ooc_stream, compute_leiden_cpu_rayon,
    compute_leiden_with_objective_cpu_rayon, compute_louvain_cpu_rayon, compute_lpa_cpu_rayon,
    compute_lpa_ooc_stream, compute_triangles_cpu_rayon,
};
pub use ergm::{compute_ergm_fit_cpu, compute_ergm_gof_cpu, compute_ergm_simulate_cpu};
pub use implicit_bi::{
    EntityAllReduceHook, compute_implicit_ppr, compute_implicit_ppr_disk_sharded,
};
pub use propagate::{compute_propagate_cpu_rayon, compute_propagate_ooc_stream, state_l1_diff};
pub use traversal::{
    compute_articulation_points_and_bridges_cpu, compute_astar_cpu, compute_bfs_cpu_rayon,
    compute_bfs_ooc_on_demand, compute_mst_cpu, compute_scc_cpu_tarjan, compute_sssp_cpu_rayon,
    compute_sssp_ooc_on_demand, compute_toposort_cpu, compute_toposort_ooc_stream,
    compute_wcc_cpu_rayon, compute_wcc_ooc_stream,
};

/// Built-in zero-GPU-dependency multi-core CPU analytics plugin (`"cpu"`).
#[derive(Debug, Default)]
pub struct LocalCpuAnalyticsPlugin;

impl AnalyticsPlugin for LocalCpuAnalyticsPlugin {
    fn name(&self) -> &str {
        "cpu"
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalCpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        Ok(())
    }

    fn supports(&self, _op: AnalyticsOp, _backing: BackingKind) -> Support {
        Support::Full
    }

    fn degree_centrality(&self, g: &GraphView<'_>, weighted: bool) -> Result<Vec<f32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                Ok(compute_degree_centrality_cpu_rayon(&frag.csr, weighted))
            }
            GraphStorageView::DiskScanned(catalog) => {
                if weighted {
                    let mem = catalog.materialize_in_memory()?;
                    Ok(compute_degree_centrality_cpu_rayon(&mem, true))
                } else {
                    compute_degree_centrality_ooc_stream(catalog)
                }
            }
        }
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_eigenvector_centrality_cpu_rayon(&frag.csr, max_iters, tol)
            }
            GraphStorageView::DiskScanned(catalog) => {
                compute_eigenvector_centrality_ooc_stream(catalog, max_iters, tol)
            }
        }
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_katz_centrality_cpu_rayon(&frag.csr, alpha, beta, max_iters, tol)
            }
            GraphStorageView::DiskScanned(catalog) => {
                compute_katz_centrality_ooc_stream(catalog, alpha, beta, max_iters, tol)
            }
        }
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_pagerank_cpu_rayon(&frag.csr, alpha, max_iters, tol_l1)
            }
            GraphStorageView::DiskScanned(catalog) => {
                compute_pagerank_ooc_stream(catalog, alpha, max_iters, tol_l1)
            }
        }
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_ppr_cpu_rayon(&frag.csr, seeds, alpha, max_iters, tol_l1)
            }
            GraphStorageView::DiskScanned(catalog) => {
                compute_ppr_ooc_stream(catalog, seeds, alpha, max_iters, tol_l1)
            }
        }
    }

    fn implicit_ppr(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        match features {
            FeatureView::InMemory(b) => {
                compute_implicit_ppr(b, seeds, alpha, max_iters, tol_l1, None)
            }
            FeatureView::DiskSharded(catalog) => {
                compute_implicit_ppr_disk_sharded(catalog, seeds, alpha, max_iters, tol_l1, None)
            }
        }
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_hits_cpu_rayon(&frag.csr, max_iters, tol),
            GraphStorageView::DiskScanned(catalog) => {
                compute_hits_ooc_stream(catalog, max_iters, tol)
            }
        }
    }

    fn betweenness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
        normalized: bool,
    ) -> Result<Vec<f32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_betweenness_centrality_cpu(&frag.csr, k_samples, normalized)
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_betweenness_centrality_cpu(&mem, k_samples, normalized)
            }
        }
    }

    fn closeness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
    ) -> Result<Vec<f32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_closeness_or_harmonic_cpu(&frag.csr, k_samples, false)
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_closeness_or_harmonic_cpu(&mem, k_samples, false)
            }
        }
    }

    fn harmonic_centrality(&self, g: &GraphView<'_>, k_samples: Option<usize>) -> Result<Vec<f32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_closeness_or_harmonic_cpu(&frag.csr, k_samples, true)
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_closeness_or_harmonic_cpu(&mem, k_samples, true)
            }
        }
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_bfs_cpu_rayon(&frag.csr, source),
            GraphStorageView::DiskScanned(catalog) => compute_bfs_ooc_on_demand(catalog, source),
        }
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, delta: f32) -> Result<Vec<f32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_sssp_cpu_rayon(&frag.csr, source, delta),
            GraphStorageView::DiskScanned(catalog) => compute_sssp_ooc_on_demand(catalog, source),
        }
    }

    fn astar(
        &self,
        g: &GraphView<'_>,
        source: u32,
        target: u32,
        heuristic: &mut dyn FnMut(u32) -> f32,
    ) -> Result<Option<(f32, Vec<u32>)>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_astar_cpu(&frag.csr, source, target, heuristic)
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_astar_cpu(&mem, source, target, heuristic)
            }
        }
    }

    fn wcc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => Ok(compute_wcc_cpu_rayon(&frag.csr)),
            GraphStorageView::DiskScanned(catalog) => compute_wcc_ooc_stream(catalog),
        }
    }

    fn scc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => Ok(compute_scc_cpu_tarjan(&frag.csr)),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                Ok(compute_scc_cpu_tarjan(&mem))
            }
        }
    }

    fn toposort(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_toposort_cpu(&frag.csr),
            GraphStorageView::DiskScanned(catalog) => compute_toposort_ooc_stream(catalog),
        }
    }

    fn mst(&self, g: &GraphView<'_>) -> Result<Vec<(u32, u32, f32)>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => Ok(compute_mst_cpu(&frag.csr)),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                Ok(compute_mst_cpu(&mem))
            }
        }
    }

    fn articulation_points(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let (aps, _) = match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_articulation_points_and_bridges_cpu(&frag.csr)?
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_articulation_points_and_bridges_cpu(&mem)?
            }
        };
        Ok(aps)
    }

    fn bridges(&self, g: &GraphView<'_>) -> Result<Vec<(u32, u32)>> {
        let (_, br) = match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_articulation_points_and_bridges_cpu(&frag.csr)?
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_articulation_points_and_bridges_cpu(&mem)?
            }
        };
        Ok(br)
    }

    fn leiden(
        &self,
        g: &GraphView<'_>,
        resolution: f32,
        objective: QualityObjective,
    ) -> Result<CommunityResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_leiden_with_objective_cpu_rayon(&frag.csr, resolution, 10, objective)
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_leiden_with_objective_cpu_rayon(&mem, resolution, 10, objective)
            }
        }
    }

    fn louvain(&self, g: &GraphView<'_>, resolution: f32) -> Result<CommunityResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_louvain_cpu_rayon(&frag.csr, resolution, 10)
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_louvain_cpu_rayon(&mem, resolution, 10)
            }
        }
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> Result<CommunityResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_lpa_cpu_rayon(&frag.csr, max_iters),
            GraphStorageView::DiskScanned(catalog) => compute_lpa_ooc_stream(catalog, max_iters),
        }
    }

    fn k_core(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_k_core_cpu(&frag.csr),
            GraphStorageView::DiskScanned(catalog) => compute_k_core_ooc_stream(catalog),
        }
    }

    fn triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_triangles_cpu_rayon(&frag.csr),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_triangles_cpu_rayon(&mem)
            }
        }
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_propagate_cpu_rayon(&frag.csr, spec),
            GraphStorageView::DiskScanned(catalog) => compute_propagate_ooc_stream(catalog, spec),
        }
    }

    fn bellman_ford(&self, g: &GraphView<'_>, source: u32) -> Result<BellmanFordResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_bellman_ford_cpu(&frag.csr, source),
            GraphStorageView::DiskScanned(catalog) => {
                compute_bellman_ford_ooc_stream(catalog, source)
            }
        }
    }

    fn k_shortest_paths(
        &self,
        g: &GraphView<'_>,
        source: u32,
        target: u32,
        k: usize,
    ) -> Result<Vec<ShortestPath>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_k_shortest_paths_cpu(&frag.csr, source, target, k)
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_k_shortest_paths_cpu(&mem, source, target, k)
            }
        }
    }

    fn find_cycle(&self, g: &GraphView<'_>, source: Option<u32>) -> Result<Option<Vec<u32>>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_find_cycle_cpu(&frag.csr, source),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_find_cycle_cpu(&mem, source)
            }
        }
    }

    fn max_flow(&self, g: &GraphView<'_>, source: u32, sink: u32) -> Result<MaxFlowResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_max_flow_cpu(&frag.csr, source, sink),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_max_flow_cpu(&mem, source, sink)
            }
        }
    }

    fn k_truss(&self, g: &GraphView<'_>) -> Result<KTrussResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_k_truss_cpu(&frag.csr),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_k_truss_cpu(&mem)
            }
        }
    }

    fn greedy_coloring(&self, g: &GraphView<'_>) -> Result<ColoringResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_greedy_coloring_cpu(&frag.csr),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_greedy_coloring_cpu(&mem)
            }
        }
    }

    fn link_prediction(
        &self,
        g: &GraphView<'_>,
        pairs: &[(u32, u32)],
        metric: LinkPredictionMetric,
    ) -> Result<Vec<f32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_link_prediction_cpu_rayon(&frag.csr, pairs, metric)
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_link_prediction_cpu_rayon(&mem, pairs, metric)
            }
        }
    }

    fn max_weight_matching(
        &self,
        g: &GraphView<'_>,
        max_cardinality: bool,
    ) -> Result<MatchingResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                compute_max_weight_matching_cpu(&frag.csr, max_cardinality)
            }
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_max_weight_matching_cpu(&mem, max_cardinality)
            }
        }
    }

    fn steiner_tree(&self, g: &GraphView<'_>, terminals: &[u32]) -> Result<Vec<(u32, u32, f32)>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_steiner_tree_cpu(&frag.csr, terminals),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_steiner_tree_cpu(&mem, terminals)
            }
        }
    }

    fn ergm_fit(&self, g: &GraphView<'_>, opts: &ErgmFitOpts) -> Result<ErgmFitResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_ergm_fit_cpu(&frag.csr, opts),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_ergm_fit_cpu(&mem, opts)
            }
        }
    }

    fn ergm_simulate(&self, g: &GraphView<'_>, opts: &ErgmSimulateOpts) -> Result<CsrGraph> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_ergm_simulate_cpu(&frag.csr, opts),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_ergm_simulate_cpu(&mem, opts)
            }
        }
    }

    fn ergm_gof(&self, g: &GraphView<'_>, opts: &ErgmGofOpts) -> Result<ErgmGofResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => compute_ergm_gof_cpu(&frag.csr, opts),
            GraphStorageView::DiskScanned(catalog) => {
                let mem = catalog.materialize_in_memory()?;
                compute_ergm_gof_cpu(&mem, opts)
            }
        }
    }
}
