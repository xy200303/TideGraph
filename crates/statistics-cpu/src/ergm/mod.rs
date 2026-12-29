//! CPU estimation, simulation and goodness of fit for binary simple ERGM projections.
//! A positive negative-sampling ratio applies to MPLE, including MCMC-MLE initialization.
//! Fitting never changes the input graph or selects an estimator based on graph size.

mod design;
mod dyads;
mod entry;
mod gof;
mod irls;
mod linear;
mod mcmle;
mod mple;
mod observation;
mod rng;
mod simulation;
mod state;
mod terms;
#[cfg(test)]
mod tests;

pub use entry::{compute_ergm_fit_cpu, compute_ergm_mcmc_mle_cpu, compute_ergm_mple_cpu};
pub use gof::compute_ergm_gof_cpu;
pub use simulation::compute_ergm_simulate_cpu;
