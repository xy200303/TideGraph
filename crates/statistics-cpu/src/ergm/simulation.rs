use super::linear::sigmoid_stable;
use super::observation::SimpleErgmGraph;
use super::rng::FastRng;
use super::state::DynamicErgmGraph;
use super::terms::{PreparedTerm, prepare_terms};
use rayon::prelude::*;
use tg_core::{CsrGraph, Error, Result};
use tg_statistics::{ErgmSimulateOpts, ErgmTerm};

pub(super) struct TntSampleConfig {
    pub(super) burn_in: usize,
    pub(super) total_samples: usize,
    pub(super) interval: usize,
    pub(super) num_chains: usize,
    pub(super) seed: u64,
    pub(super) phase_salt: u64,
}

/// Sample $S$ sufficient-statistic vectors $g(Y^{(s)})$ grouped by parallel TNT chain.
pub(super) fn sample_tnt_chain_batches(
    g_obs: &SimpleErgmGraph,
    terms: &[PreparedTerm],
    theta: &[f64],
    cfg: TntSampleConfig,
) -> Vec<Vec<Vec<f64>>> {
    let TntSampleConfig {
        burn_in,
        total_samples,
        interval,
        num_chains,
        seed,
        phase_salt,
    } = cfg;
    let p = theta.len();
    let chains = num_chains.clamp(1, 32);
    let per_chain = total_samples.max(chains).div_ceil(chains);
    let eff_interval = interval.max(1);
    let obs_density = (g_obs.pos_edges.len() as f64) / (g_obs.total_dyads().max(1) as f64);

    (0..chains)
        .into_par_iter()
        .map(|cid| {
            let mut rng =
                FastRng::from_seed(seed, phase_salt.wrapping_mul(131).wrapping_add(cid as u64));
            // Half the chains start from observed topology, half from an independent Bernoulli draw
            // to ensure multi-modal / degeneracy exploration across the state space
            let mut dyn_g = if cid % 2 == 0 {
                DynamicErgmGraph::from_simple(g_obs)
            } else {
                DynamicErgmGraph::from_bernoulli(
                    g_obs.num_nodes,
                    g_obs.directed,
                    obs_density,
                    &mut rng,
                )
            };
            let mut cur_stats = dyn_g.compute_full_stats(terms);
            let mut scratch_x = vec![0.0_f64; p];
            dyn_g.run_tnt_steps(
                terms,
                theta,
                burn_in,
                &mut cur_stats,
                &mut scratch_x,
                &mut rng,
            );

            let mut draws = Vec::with_capacity(per_chain);
            for _ in 0..per_chain {
                dyn_g.run_tnt_steps(
                    terms,
                    theta,
                    eff_interval,
                    &mut cur_stats,
                    &mut scratch_x,
                    &mut rng,
                );
                draws.push(cur_stats.clone());
            }
            draws
        })
        .collect()
}

/// Sample $S$ sufficient-statistic vectors $g(Y^{(s)})$ across `num_chains` parallel TNT chains.
pub(super) fn sample_tnt_multi_chain(
    g_obs: &SimpleErgmGraph,
    terms: &[PreparedTerm],
    theta: &[f64],
    cfg: TntSampleConfig,
) -> Vec<Vec<f64>> {
    let chain_batches = sample_tnt_chain_batches(g_obs, terms, theta, cfg);
    let total_cap: usize = chain_batches.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total_cap);
    for batch in chain_batches {
        out.extend(batch);
    }
    out
}
/// Simulate a new binary simple [`CsrGraph`] from an Exponential Random Graph Model
/// $P_\theta(Y = y) \propto \exp(\theta^\top g(y))$ via detailed-balance Tie-No-Tie (`TNT`) MCMC,
/// preserving `graph.num_nodes`, `graph.directed`, `graph.node_names`, and `graph.node_types`.
pub fn compute_ergm_simulate_cpu(graph: &CsrGraph, opts: &ErgmSimulateOpts) -> Result<CsrGraph> {
    if opts.theta.len() != opts.terms.len() {
        return Err(Error::InvalidArgument(format!(
            "ergm_simulate theta length ({}) must match terms length ({})",
            opts.theta.len(),
            opts.terms.len()
        )));
    }
    if opts.theta.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(
            "ergm_simulate theta must not contain NaN or Inf".into(),
        ));
    }

    let (prepared, _) = prepare_terms(
        &opts.terms,
        graph.num_nodes,
        graph.directed,
        graph.node_types.as_deref(),
    )?;
    let mut rng = FastRng::from_seed(opts.seed, 0x51A0_0001);

    let mut dyn_g = if opts.start_from_observed {
        let simple = SimpleErgmGraph::from_csr(graph, false);
        DynamicErgmGraph::from_simple(&simple)
    } else {
        let init_density = opts
            .terms
            .iter()
            .position(|t| matches!(t, ErgmTerm::Edges))
            .map(|idx| sigmoid_stable(opts.theta[idx]).clamp(0.001, 0.5))
            .unwrap_or_else(|| {
                let d_total = if graph.directed {
                    graph.num_nodes * (graph.num_nodes - 1)
                } else {
                    graph.num_nodes * (graph.num_nodes - 1) / 2
                };
                ((graph.num_edges() as f64) / (d_total.max(1) as f64)).clamp(0.01, 0.5)
            });
        DynamicErgmGraph::from_bernoulli(graph.num_nodes, graph.directed, init_density, &mut rng)
    };

    let mut cur_stats = dyn_g.compute_full_stats(&prepared);
    let mut scratch_x = vec![0.0_f64; prepared.len()];
    dyn_g.run_tnt_steps(
        &prepared,
        &opts.theta,
        opts.burn_in,
        &mut cur_stats,
        &mut scratch_x,
        &mut rng,
    );

    dyn_g.to_csr(graph.node_names.clone(), graph.node_types.clone())
}
