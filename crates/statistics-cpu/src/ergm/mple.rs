use super::design::Design;
use super::irls::{IrlsConfig, fit_irls};
use super::linear::{invert_matrix_f64, sigmoid_stable, softplus_stable, two_sided_normal_p};
use super::observation::SimpleErgmGraph;
use super::rng::FastRng;
use super::terms::PreparedTerm;
use rayon::prelude::*;
use tg_core::{Error, Result, Workspace};
use tg_statistics::{ErgmFitOpts, ErgmFitResult, ErgmTerm, ErgmTermEstimate};

pub(super) const CACHE_DYAD_MATRIX_MAX_ROWS: usize = 2_000_000;

pub(super) fn fit_mple_internal(
    ws: &Workspace,
    g: &SimpleErgmGraph,
    raw_terms: &[ErgmTerm],
    terms: &[PreparedTerm],
    obs_stats: &[f64],
    opts: &ErgmFitOpts,
) -> Result<ErgmFitResult> {
    fit_mple_with_cache(
        ws,
        g,
        raw_terms,
        terms,
        obs_stats,
        opts,
        CACHE_DYAD_MATRIX_MAX_ROWS,
    )
}

pub(super) fn fit_mple_with_cache(
    ws: &Workspace,
    g: &SimpleErgmGraph,
    raw_terms: &[ErgmTerm],
    terms: &[PreparedTerm],
    obs_stats: &[f64],
    opts: &ErgmFitOpts,
    cache_rows: usize,
) -> Result<ErgmFitResult> {
    ws.check_cancelled()?;
    let p = terms.len();
    let total_dyads = g.total_dyads();
    let num_pos = g.pos_edges.len();
    let num_non_edges = (total_dyads as usize).saturating_sub(num_pos);

    let eff_ratio = opts.neg_sample_ratio;
    let desired_neg = eff_ratio.saturating_mul(num_pos.max(16));
    let use_full = eff_ratio == 0 || desired_neg >= num_non_edges;
    let actual_neg = if use_full { num_non_edges } else { desired_neg };

    let design = Design::prepare(g, ws, terms, use_full, actual_neg, opts.seed, cache_rows)?;
    let actual_neg_count = design.len().saturating_sub(num_pos as u64);

    let neg_ht_weight = if use_full || actual_neg_count == 0 || num_non_edges == 0 {
        1.0
    } else {
        num_non_edges as f64 / actual_neg_count as f64
    };

    let sandwich_cov = |h_inv: &[f64], meat: &[f64]| -> Result<tg_core::WorkspaceBuffer<f64>> {
        let mut hj = ws.alloc_filled(p * p, 0.0_f64)?;
        for r in 0..p {
            for c in 0..p {
                let mut s = 0.0_f64;
                for k in 0..p {
                    s += h_inv[r * p + k] * meat[k * p + c];
                }
                hj[r * p + c] = s;
            }
        }
        let mut out = ws.alloc_filled(p * p, 0.0_f64)?;
        for r in 0..p {
            for c in 0..p {
                let mut s = 0.0_f64;
                for k in 0..p {
                    s += hj[r * p + k] * h_inv[c * p + k];
                }
                out[r * p + c] = s;
            }
        }
        Ok(out)
    };

    let sol = fit_irls(
        ws,
        &design,
        None,
        IrlsConfig {
            p,
            neg_weight: neg_ht_weight,
            l2_penalty: opts.l2_penalty,
            max_iters: opts.max_iters,
            tol: opts.tol,
        },
    )?;
    let sandwich = !use_full && opts.bootstrap_reps < 2;
    let (log_pl, mut meat) = design.try_fold(
        ws,
        || {
            Ok((
                0.0_f64,
                ws.alloc_filled(if sandwich { p * p } else { 0 }, 0f64)?,
            ))
        },
        |(log, j), d, row| {
            let eta: f64 = sol.theta.iter().zip(row).map(|(t, x)| t * x).sum();
            let weight = if d.is_edge { 1.0 } else { neg_ht_weight };
            let y = if d.is_edge { 1.0 } else { 0.0 };
            *log += weight * (y * eta - softplus_stable(eta));
            if sandwich {
                let s2 = (weight * (y - sigmoid_stable(eta))).powi(2);
                for r in 0..p {
                    for c in r..p {
                        j[r * p + c] += s2 * row[r] * row[c];
                    }
                }
            }
        },
        |(a, mut ma), (b, mb)| {
            for (x, y) in ma.iter_mut().zip(mb.iter().copied()) {
                *x += y;
            }
            (a + b, ma)
        },
    )?;

    let mut cov = if opts.bootstrap_reps >= 2 {
        let reps = opts.bootstrap_reps;
        let boot_len = reps
            .checked_mul(p)
            .ok_or_else(|| Error::InvalidArgument("ERGM bootstrap matrix overflow".into()))?;
        let mut boot_thetas = ws.alloc_filled::<f64>(boot_len, 0.0)?;
        let mut wave_width = reps;
        let mut completed = ws.alloc_filled(reps, false)?;
        while completed.iter().any(|&done| !done) {
            ws.check_cancelled()?;
            let mut pending = ws.collect(
                boot_thetas
                    .as_mut_slice()
                    .chunks_exact_mut(p)
                    .enumerate()
                    .filter(|&(rep, _)| !completed[rep]),
            )?;
            let batch_len = wave_width.min(pending.len());
            if batch_len == 0 {
                break;
            }
            let mut results =
                ws.parallel(pending[..batch_len].par_iter_mut().map(|(rep, dst)| {
                    let rep_id = *rep;
                    let dst: &mut [f64] = dst;
                    let run = (|| -> Result<()> {
                        ws.check_cancelled()?;
                        let mut rng = FastRng::from_seed(opts.seed, 0xB007_0000 + rep_id as u64);
                        let mut vw = ws.with_capacity::<f64>(g.num_nodes)?;
                        for _ in 0..g.num_nodes {
                            vw.push(rng.next_exp1())?;
                        }
                        let b_sol = fit_irls(
                            ws,
                            &design,
                            Some(&vw),
                            IrlsConfig {
                                p,
                                neg_weight: neg_ht_weight,
                                l2_penalty: opts.l2_penalty.max(1e-6),
                                max_iters: opts.max_iters.min(30),
                                tol: opts.tol.max(1e-6),
                            },
                        )?;
                        dst.copy_from_slice(&b_sol.theta);
                        Ok(())
                    })();
                    (rep_id, run)
                }))?;

            let mut budget_err: Option<Error> = None;
            for (rep_id, res) in results.drain() {
                match res {
                    Ok(()) => completed[rep_id] = true,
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

        let mut mean_th = ws.alloc_filled(p, 0.0_f64)?;
        for bth in boot_thetas.chunks_exact(p) {
            for k in 0..p {
                mean_th[k] += bth[k];
            }
        }
        for v in &mut mean_th {
            *v /= reps as f64;
        }
        let mut bcov = ws.alloc_filled(p * p, 0.0_f64)?;
        let denom = (reps - 1) as f64;
        for bth in boot_thetas.chunks_exact(p) {
            for r in 0..p {
                for c in 0..p {
                    bcov[r * p + c] += (bth[r] - mean_th[r]) * (bth[c] - mean_th[c]) / denom;
                }
            }
        }
        bcov
    } else {
        let h_inv = invert_matrix_f64(ws, &sol.hess, p, opts.l2_penalty.max(1e-10))?;
        if sandwich {
            for r in 0..p {
                for c in 0..r {
                    meat[r * p + c] = meat[c * p + r];
                }
            }
            sandwich_cov(&h_inv, &meat)?
        } else {
            h_inv
        }
    };

    for k in 0..p {
        if cov[k * p + k] < 0.0 {
            cov[k * p + k] = 0.0;
        }
    }

    let estimates = ws.collect((0..p).map(|k| {
        let se = cov[k * p + k].max(0.0).sqrt();
        let th = sol.theta[k];
        let z = if se > 1e-15 { th / se } else { 0.0 };
        ErgmTermEstimate {
            name: raw_terms[k].label(),
            theta: th,
            std_error: se,
            z_score: z,
            p_value: two_sided_normal_p(z),
            observed_stat: obs_stats[k],
            mcmc_t_ratio: None,
            mcmc_lag1_autocorr: None,
            mcmc_ess: None,
        }
    }))?;

    let p_f = p as f64;
    let aic = -2.0 * log_pl + 2.0 * p_f;
    let bic = -2.0 * log_pl + p_f * (total_dyads.max(1) as f64).ln();

    let (method_used, precision_note) = if use_full {
        (
            "exact_mple".to_string(),
            if opts.bootstrap_reps >= 2 {
                format!(
                    "Exact full-dyad Maximum Pseudolikelihood (composite likelihood approximation to intractable 2^D ERGM partition function) with {} vertex-cluster bootstrap SEs",
                    opts.bootstrap_reps
                )
            } else {
                "Exact full-dyad Maximum Pseudolikelihood (composite likelihood approximation to intractable 2^D ERGM partition function; set bootstrap_reps >= 2 or method='mcmc_mle' for dependence-adjusted SEs)".to_string()
            },
        )
    } else {
        (
            "sampled_mple".to_string(),
            format!(
                "Raftery Horvitz-Thompson Case-Control Sampled MPLE ({} observed edges + {} sampled non-edges, IPW={:.4})",
                num_pos, actual_neg_count, neg_ht_weight
            ),
        )
    };

    Ok(ErgmFitResult {
        method_used,
        is_approximate: true,
        precision_note,
        estimates: estimates.into_column(),
        covariance: cov.into_column(),
        log_likelihood: log_pl,
        aic,
        bic,
        num_nodes: g.num_nodes,
        num_edges: num_pos,
        evaluated_dyads: design.len(),
        iterations: sol.iterations,
        converged: sol.converged,
        degeneracy_warning: false,
    })
}
