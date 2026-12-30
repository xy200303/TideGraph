use super::linear::sigmoid_stable;
use super::observation::SimpleErgmGraph;
use super::rng::FastRng;
use super::state::DynamicErgmGraph;
use super::terms::{PreparedTerm, prepare_terms};
use rayon::prelude::*;
use tg_core::{CsrGraph, Error, Result, Workspace, WorkspaceBuffer};
use tg_statistics::{ErgmSimulateOpts, ErgmTerm};

pub(super) struct TntSampleConfig {
    pub(super) burn_in: usize,
    pub(super) total_samples: usize,
    pub(super) interval: usize,
    pub(super) num_chains: usize,
    pub(super) seed: u64,
    pub(super) phase_salt: u64,
}

/// Flat row-major `[chains * per_chain, p]` MCMC draw table owned by [`Workspace`].
pub(super) struct ChainDrawBatches {
    pub(super) values: WorkspaceBuffer<f64>,
    pub(super) chains: usize,
    pub(super) per_chain: usize,
    pub(super) p: usize,
}

impl ChainDrawBatches {
    #[inline]
    pub(super) fn total_draws(&self) -> usize {
        self.chains * self.per_chain
    }

    #[inline]
    pub(super) fn chain_slice(&self, cid: usize) -> &[f64] {
        let chain_stride = self.per_chain * self.p;
        let start = cid * chain_stride;
        &self.values[start..start + chain_stride]
    }

    #[inline]
    pub(super) fn rows(&self) -> impl ExactSizeIterator<Item = &[f64]> {
        self.values.chunks_exact(self.p)
    }
}

/// Sample $S$ sufficient-statistic vectors $g(Y^{(s)})$ grouped by parallel TNT chain.
///
/// If memory headroom is tight enough that launching all `chains` simultaneously would exceed
/// the workspace ceiling, wave concurrency steps down while keeping the exact chain count,
/// per-chain PRNG streams, thinning interval, and draw count unchanged.
pub(super) fn sample_tnt_chain_batches(
    ws: &Workspace,
    g_obs: &SimpleErgmGraph,
    terms: &[PreparedTerm],
    theta: &[f64],
    cfg: TntSampleConfig,
) -> Result<ChainDrawBatches> {
    ws.check_cancelled()?;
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

    let total_draws = chains
        .checked_mul(per_chain)
        .ok_or_else(|| Error::InvalidArgument("ERGM MCMC draw count overflow".into()))?;
    let total_elems = total_draws
        .checked_mul(p)
        .ok_or_else(|| Error::InvalidArgument("ERGM MCMC draw matrix overflow".into()))?;
    let mut values = ws.alloc_filled::<f64>(total_elems, 0.0)?;
    let chain_stride = per_chain * p;

    let mut completed = ws.alloc_filled(chains, false)?;
    let mut wave_width = chains;
    while completed.iter().any(|&done| !done) {
        ws.check_cancelled()?;
        let mut pending = ws.collect(
            values
                .as_mut_slice()
                .chunks_exact_mut(chain_stride)
                .enumerate()
                .filter(|&(cid, _)| !completed[cid]),
        )?;
        let batch_len = wave_width.min(pending.len());
        if batch_len == 0 {
            break;
        }

        let mut results = ws.parallel(pending[..batch_len].par_iter_mut().map(
            |(cid_ref, chain_out)| {
                let cid = *cid_ref;
                let chain_out: &mut [f64] = chain_out;
                let run = (|| -> Result<()> {
                    ws.check_cancelled()?;
                    let mut rng = FastRng::from_seed(
                        seed,
                        phase_salt.wrapping_mul(131).wrapping_add(cid as u64),
                    );
                    let mut dyn_g = if cid % 2 == 0 {
                        DynamicErgmGraph::from_simple(ws, g_obs)?
                    } else {
                        DynamicErgmGraph::from_bernoulli(
                            ws,
                            g_obs.num_nodes,
                            g_obs.directed,
                            obs_density,
                            &mut rng,
                        )?
                    };
                    let mut cur_stats = dyn_g.compute_full_stats(ws, terms)?;
                    let mut scratch_x = ws.alloc_filled(p, 0.0_f64)?;
                    dyn_g.run_tnt_steps(
                        ws,
                        terms,
                        theta,
                        burn_in,
                        &mut cur_stats,
                        &mut scratch_x,
                        &mut rng,
                    )?;
                    dyn_g.shrink_excess_at_boundary()?;

                    for draw_idx in 0..per_chain {
                        dyn_g.run_tnt_steps(
                            ws,
                            terms,
                            theta,
                            eff_interval,
                            &mut cur_stats,
                            &mut scratch_x,
                            &mut rng,
                        )?;
                        if (draw_idx & 15) == 15 {
                            dyn_g.shrink_excess_at_boundary()?;
                        }
                        let dst = &mut chain_out[draw_idx * p..(draw_idx + 1) * p];
                        dst.copy_from_slice(&cur_stats);
                    }
                    Ok(())
                })();
                (cid, run)
            },
        ))?;

        let mut budget_err: Option<Error> = None;
        for (cid, res) in results.drain() {
            match res {
                Ok(()) => completed[cid] = true,
                Err(err @ Error::BudgetExceeded { .. }) => {
                    if budget_err.is_none() {
                        budget_err = Some(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        if let Some(err) = budget_err {
            if batch_len <= 1 {
                return Err(err);
            }
            wave_width = (batch_len / 2).max(1);
        }
    }

    Ok(ChainDrawBatches {
        values,
        chains,
        per_chain,
        p,
    })
}

/// Simulate a new binary simple [`CsrGraph`] from an Exponential Random Graph Model
/// $P_\theta(Y = y) \propto \exp(\theta^\top g(y))$ via detailed-balance Tie-No-Tie (`TNT`) MCMC,
/// preserving `graph.num_nodes`, `graph.directed`, `graph.node_names`, and `graph.node_types`.
pub fn compute_ergm_simulate_cpu(
    graph: &CsrGraph,
    ws: &Workspace,
    opts: &ErgmSimulateOpts,
) -> Result<CsrGraph> {
    ws.check_cancelled()?;
    opts.validate_shape(graph.num_nodes, graph.directed)?;

    let (prepared, _) = prepare_terms(
        ws,
        &opts.terms,
        graph.num_nodes,
        graph.directed,
        graph.node_types.as_deref(),
    )?;
    let mut rng = FastRng::from_seed(opts.seed, 0x51A0_0001);

    let mut dyn_g = if opts.start_from_observed {
        let simple = SimpleErgmGraph::from_csr(graph, ws, false)?;
        DynamicErgmGraph::from_simple(ws, &simple)?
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
        DynamicErgmGraph::from_bernoulli(
            ws,
            graph.num_nodes,
            graph.directed,
            init_density,
            &mut rng,
        )?
    };

    let mut cur_stats = dyn_g.compute_full_stats(ws, &prepared)?;
    let mut scratch_x = ws.alloc_filled(prepared.len(), 0.0_f64)?;
    dyn_g.run_tnt_steps(
        ws,
        &prepared,
        &opts.theta,
        opts.burn_in,
        &mut cur_stats,
        &mut scratch_x,
        &mut rng,
    )?;

    ws.unit_csr_from_rows(graph, &dyn_g.out_nbrs)
}
