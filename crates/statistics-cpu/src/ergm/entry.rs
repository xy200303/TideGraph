use super::mcmle::fit_mcmc_mle_internal;
use super::mple::fit_mple_internal;
use super::observation::SimpleErgmGraph;
use super::terms::prepare_terms;
use tg_core::{CsrGraph, Error, Result};
use tg_statistics::{ErgmFitOpts, ErgmFitResult, ErgmMethod};

/// Fit an Exponential Random Graph Model (`ERGM`) over `graph` using `ExactMple`,
/// Raftery offset-corrected `SampledMple`, or multi-chain `TNT McmcMle`.
pub fn compute_ergm_fit_cpu(graph: &CsrGraph, opts: &ErgmFitOpts) -> Result<ErgmFitResult> {
    if !opts.tol.is_finite() || opts.tol <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "ergm tol ({}) must be finite and > 0.0",
            opts.tol
        )));
    }
    if !opts.l2_penalty.is_finite() || opts.l2_penalty < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "ergm l2_penalty ({}) must be finite and >= 0.0",
            opts.l2_penalty
        )));
    }

    let (prepared, needs_gwesp) = prepare_terms(
        &opts.terms,
        graph.num_nodes,
        graph.directed,
        graph.node_types.as_deref(),
    )?;
    let simple = SimpleErgmGraph::from_csr(graph, needs_gwesp);
    let obs_stats = simple.observed_stats(&prepared);

    match opts.method {
        ErgmMethod::Mple => Ok(fit_mple_internal(
            &simple,
            &opts.terms,
            &prepared,
            &obs_stats,
            opts,
        )),
        ErgmMethod::McmcMle => Ok(fit_mcmc_mle_internal(
            &simple,
            &opts.terms,
            &prepared,
            &obs_stats,
            opts,
        )),
    }
}
