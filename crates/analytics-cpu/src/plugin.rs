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
    AnalyticsPlugin, BackendTier,
    GraphEntry::{Chunks, Csr, Resident},
    GraphKernel as G,
    Implementation::Graph,
    ImplicitPprEntry,
};

/// Built-in zero-GPU-dependency multi-core CPU analytics plugin (`"cpu"`).
#[derive(Debug, Default)]
pub struct LocalCpuAnalyticsPlugin;

impl AnalyticsPlugin for LocalCpuAnalyticsPlugin {
    fn implementations(&self) -> &[tg_backend::Implementation] {
        use tg_backend::{Implementation, SubgraphEntry};
        static IMPLEMENTATIONS: &[tg_backend::Implementation] = &[
            Implementation::MaskedBfs(crate::masked::bfs_cpu_roaring),
            Implementation::MaskedRank(crate::masked::rank_cpu_roaring),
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
            Implementation::ImplicitPpr(ImplicitPprEntry::Resident(
                compute_implicit_ppr_with_stats,
            )),
            Implementation::ImplicitPpr(ImplicitPprEntry::Chunks(
                compute_implicit_ppr_disk_sharded_with_stats,
            )),
            Graph(G::DegreeCentrality(Resident(|f, _, weighted| {
                compute_degree_centrality_cpu_rayon(&f.csr, weighted)
            }))),
            Graph(G::DegreeCentrality(Chunks(|catalog, weighted| {
                if weighted {
                    centrality::compute_weighted_degree_centrality_ooc_stream(catalog)
                } else {
                    compute_degree_centrality_ooc_stream(catalog)
                }
            }))),
            Graph(G::BetweennessCentrality(Resident(|f, _, k, norm, ws| {
                compute_betweenness_centrality_cpu_with_stats(&f.csr, ws, k, norm)
            }))),
            Graph(G::BetweennessCentrality(Chunks(|c, k, norm, ws| {
                compute_betweenness_centrality_ooc_stream(c, ws, k, norm)
            }))),
            Graph(G::ClosenessCentrality(Resident(|f, _, k| {
                compute_closeness_or_harmonic_cpu(&f.csr, k, false)
            }))),
            Graph(G::ClosenessCentrality(Chunks(|c, k| {
                compute_closeness_or_harmonic_ooc_stream(c, &c.workspace(), k, false)
            }))),
            Graph(G::HarmonicCentrality(Resident(|f, _, k| {
                compute_closeness_or_harmonic_cpu(&f.csr, k, true)
            }))),
            Graph(G::HarmonicCentrality(Chunks(|c, k| {
                compute_closeness_or_harmonic_ooc_stream(c, &c.workspace(), k, true)
            }))),
            Graph(G::Astar(Csr(|csr, source, target, heuristic| {
                compute_astar_cpu(csr, &csr.workspace(), source, target, heuristic)
            }))),
            Graph(G::ArticulationPoints(Csr(|csr| {
                compute_articulation_points_and_bridges_cpu(csr).map(|pair| pair.0)
            }))),
            Graph(G::Bridges(Csr(|csr| {
                compute_articulation_points_and_bridges_cpu(csr).map(|pair| pair.1)
            }))),
            Graph(G::Leiden(Csr(|csr, resolution, objective| {
                compute_leiden_with_objective_cpu_rayon(
                    csr,
                    &csr.workspace(),
                    resolution,
                    10,
                    objective,
                )
            }))),
            Graph(G::Louvain(Csr(|csr, resolution| {
                compute_louvain_cpu_rayon(csr, &csr.workspace(), resolution, 10)
            }))),
            Graph(G::Propagate(Resident(|f, _, spec| {
                compute_propagate_cpu_rayon(&f.csr, spec)
            }))),
            Graph(G::Propagate(Chunks(compute_propagate_ooc_stream))),
            Graph(G::BellmanFord(Resident(|f, _, source| {
                compute_bellman_ford_cpu(&f.csr, source)
            }))),
            Graph(G::BellmanFord(Chunks(compute_bellman_ford_ooc_stream))),
            Graph(G::KShortestPaths(Csr(compute_k_shortest_paths_cpu))),
            Graph(G::FindCycle(Csr(compute_find_cycle_cpu))),
            Graph(G::MaxFlow(Csr(compute_max_flow_cpu))),
            Graph(G::KTruss(Csr(compute_k_truss_cpu))),
            Graph(G::GreedyColoring(Csr(compute_greedy_coloring_cpu))),
            Graph(G::LinkPrediction(Csr(compute_link_prediction_cpu_rayon))),
            Graph(G::MaxWeightMatching(Csr(compute_max_weight_matching_cpu))),
            Graph(G::SteinerTree(Csr(compute_steiner_tree_cpu))),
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
}
