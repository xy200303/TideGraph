use super::mcmle::fit_mcmc_mle_internal;
use super::mple::fit_mple_internal;
use super::observation::SimpleErgmGraph;
use super::terms::prepare_terms;
use tg_core::{CsrGraph, Error, Result, Workspace};
use tg_statistics::{ErgmFitOpts, ErgmFitResult, ErgmMethod};

/// Fit an Exponential Random Graph Model (`ERGM`) via Exact MPLE or Case-Control Sampled MPLE.
pub fn compute_ergm_mple_cpu(
    graph: &CsrGraph,
    ws: &Workspace,
    opts: &ErgmFitOpts,
) -> Result<ErgmFitResult> {
    if opts.method != ErgmMethod::Mple {
        return Err(Error::InvalidArgument(
            "ergm_mple_cpu requires method == ErgmMethod::Mple".into(),
        ));
    }
    ws.check_cancelled()?;
    opts.validate_shape(graph.num_nodes, graph.directed)?;
    let (prepared, needs_gwesp) = prepare_terms(
        ws,
        &opts.terms,
        graph.num_nodes,
        graph.directed,
        graph.node_types.as_deref(),
    )?;
    let simple = SimpleErgmGraph::from_csr(graph, ws, needs_gwesp)?;
    let obs_stats = simple.observed_stats(ws, &prepared)?;
    fit_mple_internal(ws, &simple, &opts.terms, &prepared, &obs_stats, opts)
}

/// Fit an Exponential Random Graph Model (`ERGM`) via multi-chain Tie-No-Tie (`TNT`) MCMC-MLE.
pub fn compute_ergm_mcmc_mle_cpu(
    graph: &CsrGraph,
    ws: &Workspace,
    opts: &ErgmFitOpts,
) -> Result<ErgmFitResult> {
    if opts.method != ErgmMethod::McmcMle {
        return Err(Error::InvalidArgument(
            "ergm_mcmc_mle_cpu requires method == ErgmMethod::McmcMle".into(),
        ));
    }
    ws.check_cancelled()?;
    opts.validate_shape(graph.num_nodes, graph.directed)?;
    let (prepared, needs_gwesp) = prepare_terms(
        ws,
        &opts.terms,
        graph.num_nodes,
        graph.directed,
        graph.node_types.as_deref(),
    )?;
    let simple = SimpleErgmGraph::from_csr(graph, ws, needs_gwesp)?;
    let obs_stats = simple.observed_stats(ws, &prepared)?;
    fit_mcmc_mle_internal(ws, &simple, &opts.terms, &prepared, &obs_stats, opts)
}

/// Fit an Exponential Random Graph Model (`ERGM`) over `graph` using the method in `opts`.
pub fn compute_ergm_fit_cpu(
    graph: &CsrGraph,
    ws: &Workspace,
    opts: &ErgmFitOpts,
) -> Result<ErgmFitResult> {
    match opts.method {
        ErgmMethod::Mple => compute_ergm_mple_cpu(graph, ws, opts),
        ErgmMethod::McmcMle => compute_ergm_mcmc_mle_cpu(graph, ws, opts),
    }
}
