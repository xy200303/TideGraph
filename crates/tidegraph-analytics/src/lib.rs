//! `tidegraph-analytics`: Projection-free bipartite propagation, parallel CSR analytics,
//! and runtime dynamic C-ABI plugin dispatcher (`libcugraph_c`, `libhipgraph_c`, `libgraphblas`).

pub mod explicit_csr;
pub mod implicit_bi;
pub mod plugins;

pub use explicit_csr::{
    compute_leiden_cpu_rayon, compute_pagerank_cpu_rayon, compute_wcc_cpu_rayon, CommunityResult,
    PageRankResult,
};
pub use implicit_bi::{compute_implicit_ppr, EntityAllReduceHook, ImplicitPprResult};
pub use plugins::{
    compute_leiden, compute_pagerank, compute_pagerank_plugin_cugraph,
    compute_pagerank_plugin_graphblas, compute_pagerank_plugin_hipgraph, probe_external_plugins,
    AnalyticsBackend, PluginAvailability,
};
