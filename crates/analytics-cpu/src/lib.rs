//! `tg-analytics-cpu`: Pure multi-core native CSR CPU implementation of graph analytics
//! operators across `InMemory` and `DiskScanned` graphs, exposed via [`LocalCpuAnalyticsPlugin`].

mod bfs;
pub mod centrality;
pub mod coloring;
pub mod community;
pub mod cycle;
pub mod disk;
pub mod flow;
pub mod implicit_bi;
pub mod link_prediction;
pub mod matching;
pub mod mst;
mod pagerank;
pub mod paths;
mod plugin;
mod projection;
pub mod propagate;
mod rows;
mod spectral;
mod statistics;
pub mod steiner;
pub mod traversal;
pub mod truss;
mod wcc;

pub use centrality::{
    compute_betweenness_centrality_cpu, compute_closeness_or_harmonic_cpu,
    compute_degree_centrality_cpu_rayon, compute_degree_centrality_ooc_stream,
};
pub use coloring::compute_greedy_coloring_cpu;
pub use community::{
    compute_k_core_cpu, compute_k_core_ooc_stream, compute_leiden_cpu_rayon,
    compute_leiden_with_objective_cpu_rayon, compute_louvain_cpu_rayon, compute_lpa_cpu_rayon,
    compute_lpa_ooc_stream, compute_triangles_cpu_rayon,
};
pub use cycle::compute_find_cycle_cpu;
pub use disk::compute_bellman_ford_ooc_stream;
pub use flow::compute_max_flow_cpu;
pub use implicit_bi::{
    EntityAllReduceHook, compute_implicit_ppr, compute_implicit_ppr_disk_sharded,
};
pub use link_prediction::compute_link_prediction_cpu_rayon;
pub use matching::compute_max_weight_matching_cpu;
pub use paths::{compute_bellman_ford_cpu, compute_k_shortest_paths_cpu};
pub use plugin::LocalCpuAnalyticsPlugin;
pub use propagate::{compute_propagate_cpu_rayon, compute_propagate_ooc_stream, state_l1_diff};
pub use steiner::compute_steiner_tree_cpu;
pub use traversal::{compute_articulation_points_and_bridges_cpu, compute_astar_cpu};
pub use truss::compute_k_truss_cpu;
