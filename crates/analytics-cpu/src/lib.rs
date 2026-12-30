//! `tg-analytics-cpu`: Pure multi-core native CSR CPU implementation of graph analytics
//! operators across `InMemory` and `DiskScanned` graphs, exposed via [`LocalCpuAnalyticsPlugin`].

mod bfs;
pub mod centrality;
pub mod combinatorial;
pub mod community;
pub mod implicit_bi;
mod masked;
pub mod matching;
mod pagerank;
mod plugin;
mod projection;
pub mod propagate;
mod rows;
mod spectral;
mod statistics;
pub mod traversal;
mod wcc;

pub use combinatorial::{coloring, flow, link_prediction, mst, steiner, truss};

pub use centrality::{
    compute_betweenness_centrality_cpu, compute_betweenness_centrality_cpu_with_stats,
    compute_closeness_or_harmonic_cpu, compute_degree_centrality_cpu_rayon,
    compute_degree_centrality_ooc_stream,
};
pub use coloring::compute_greedy_coloring_cpu;
pub use community::{
    compute_leiden_cpu_rayon, compute_leiden_with_objective_cpu_rayon, compute_louvain_cpu_rayon,
    k_core_cpu, k_core_ooc_stream, lpa_cpu_rayon, lpa_ooc_stream, triangles_cpu_rayon,
};
pub use flow::compute_max_flow_cpu;
pub use implicit_bi::{
    EntityAllReduceHook, ImplicitPprStats, compute_implicit_ppr, compute_implicit_ppr_disk_sharded,
    compute_implicit_ppr_disk_sharded_with_stats, compute_implicit_ppr_with_stats,
};
pub use link_prediction::compute_link_prediction_cpu_rayon;
pub use matching::compute_max_weight_matching_cpu;
pub use plugin::LocalCpuAnalyticsPlugin;
pub use propagate::{compute_propagate_cpu_rayon, compute_propagate_ooc_stream, state_l1_diff};
pub use steiner::compute_steiner_tree_cpu;
pub use traversal::{
    compute_articulation_points_and_bridges_cpu, compute_astar_cpu, compute_bellman_ford_cpu,
    compute_bellman_ford_ooc_stream, compute_find_cycle_cpu, compute_k_shortest_paths_cpu,
};
pub use truss::compute_k_truss_cpu;
