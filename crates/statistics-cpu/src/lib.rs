//! Statistical solvers over borrowed graphs, independent of backend selection.
mod ergm;
pub use ergm::{
    compute_ergm_fit_cpu, compute_ergm_gof_cpu, compute_ergm_mcmc_mle_cpu, compute_ergm_mple_cpu,
    compute_ergm_simulate_cpu,
};
mod sbm;
pub use sbm::{sbm_analytic_cpu, sbm_analytic_ooc_stream, sbm_workspace_bytes};
