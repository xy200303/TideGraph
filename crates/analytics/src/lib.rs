//! `tg-analytics`: Complete 7-centrality suite, Beamer BFS, Delta-SSSP, A*, WCC, SCC,
//! DAG toposort, MST, articulation points/bridges, Leiden (Modularity & CPM), Louvain, LPA,
//! K-Core, DAG triangle counting, persistent VRAM `GpuCsrHandle` shaders, and dynamic C plugins.

pub mod centrality;
pub mod community;
#[cfg(feature = "gpu")]
pub mod gpu_analytics;
pub mod implicit_bi;
pub mod plugins;
pub mod traversal;

pub use centrality::{
    HitsResult, PageRankResult, compute_betweenness_centrality_cpu,
    compute_closeness_or_harmonic_cpu, compute_degree_centrality_cpu_rayon,
    compute_degree_centrality_ooc_stream, compute_eigenvector_centrality_cpu_rayon,
    compute_eigenvector_centrality_ooc_stream, compute_hits_cpu_rayon, compute_hits_ooc_stream,
    compute_katz_centrality_cpu_rayon, compute_katz_centrality_ooc_stream,
    compute_pagerank_cpu_rayon, compute_pagerank_ooc_stream, compute_ppr_cpu_rayon,
    compute_ppr_ooc_stream,
};
pub use community::{
    CommunityResult, QualityObjective, TriangleResult, compute_k_core_cpu,
    compute_k_core_ooc_stream, compute_leiden_cpu_rayon, compute_leiden_with_objective_cpu_rayon,
    compute_louvain_cpu_rayon, compute_lpa_cpu_rayon, compute_lpa_ooc_stream,
    compute_triangles_cpu_rayon,
};
#[cfg(feature = "gpu")]
pub use gpu_analytics::{GpuCsrHandle, ensure_gpu_device_available};
pub use implicit_bi::{
    EntityAllReduceHook, ImplicitPprResult, compute_implicit_ppr, compute_implicit_ppr_disk_sharded,
};
pub use plugins::{
    AnalyticsBackend, PluginAvailability, compute_leiden, compute_pagerank,
    compute_pagerank_plugin_cugraph, compute_pagerank_plugin_graphblas,
    compute_pagerank_plugin_hipgraph, probe_external_plugins,
};
pub use traversal::{
    UNREACHABLE_HOP, compute_articulation_points_and_bridges_cpu, compute_astar_cpu_rustworkx,
    compute_bfs_cpu_rayon, compute_bfs_ooc_on_demand, compute_mst_cpu, compute_scc_cpu_tarjan,
    compute_sssp_cpu_rayon, compute_sssp_ooc_on_demand, compute_toposort_cpu,
    compute_toposort_ooc_stream, compute_wcc_cpu_rayon, compute_wcc_ooc_stream,
};
