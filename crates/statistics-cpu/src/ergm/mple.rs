use super::design::Design;
use super::irls::{IrlsConfig, fit_irls};
use super::linear::{invert_matrix_f64, sigmoid_stable, softplus_stable, two_sided_normal_p};
use super::observation::SimpleErgmGraph;
use super::rng::FastRng;
use super::terms::PreparedTerm;
use rayon::prelude::*;
use tg_statistics::{ErgmFitOpts, ErgmFitResult, ErgmTerm, ErgmTermEstimate};

const CACHE_DYAD_MATRIX_MAX_ROWS: usize = 2_000_000;
pub(super) fn fit_mple_internal(
    g: &SimpleErgmGraph,
    raw_terms: &[ErgmTerm],
    terms: &[PreparedTerm],
    obs_stats: &[f64],
    opts: &ErgmFitOpts,
) -> ErgmFitResult {
    fit_mple_with_cache(
        g,
        raw_terms,
        terms,
        obs_stats,
        opts,
        CACHE_DYAD_MATRIX_MAX_ROWS,
    )
}

fn fit_mple_with_cache(
    g: &SimpleErgmGraph,
    raw_terms: &[ErgmTerm],
    terms: &[PreparedTerm],
    obs_stats: &[f64],
    opts: &ErgmFitOpts,
    cache_rows: usize,
) -> ErgmFitResult {
    let p = terms.len();
    let total_dyads = g.total_dyads();
    let num_pos = g.pos_edges.len();
    let num_non_edges = (total_dyads as usize).saturating_sub(num_pos);

    let eff_ratio = opts.neg_sample_ratio;
    let desired_neg = eff_ratio.saturating_mul(num_pos.max(16));
    let use_full = eff_ratio == 0 || desired_neg >= num_non_edges;
    let actual_neg = if use_full { num_non_edges } else { desired_neg };

    let design = Design::prepare(g, terms, use_full, actual_neg, opts.seed, cache_rows);
    let actual_neg_count = design.len().saturating_sub(num_pos as u64);

    let neg_ht_weight = if use_full || actual_neg_count == 0 || num_non_edges == 0 {
        1.0
    } else {
        num_non_edges as f64 / actual_neg_count as f64
    };

    let sandwich_cov = |h_inv: &[f64], meat: &[f64]| -> Vec<f64> {
        let mut hj = vec![0.0_f64; p * p];
        for r in 0..p {
            for c in 0..p {
                let mut s = 0.0_f64;
                for k in 0..p {
                    s += h_inv[r * p + k] * meat[k * p + c];
                }
                hj[r * p + c] = s;
            }
        }
        let mut out = vec![0.0_f64; p * p];
        for r in 0..p {
            for c in 0..p {
                let mut s = 0.0_f64;
                for k in 0..p {
                    s += hj[r * p + k] * h_inv[c * p + k];
                }
                out[r * p + c] = s;
            }
        }
        out
    };

    let sol = fit_irls(
        &design,
        None,
        IrlsConfig {
            p,
            neg_weight: neg_ht_weight,
            l2_penalty: opts.l2_penalty,
            max_iters: opts.max_iters,
            tol: opts.tol,
        },
    );
    let sandwich = !use_full && opts.bootstrap_reps < 2;
    let (log_pl, mut meat) = design.fold(
        || (0.0_f64, vec![0.0_f64; if sandwich { p * p } else { 0 }]),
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
            for (x, y) in ma.iter_mut().zip(mb) {
                *x += y;
            }
            (a + b, ma)
        },
    );

    let mut cov = if opts.bootstrap_reps >= 2 {
        // Parallel Bayesian Vertex-Cluster Bootstrap (captures vertex-shared dyadic dependence)
        let reps = opts.bootstrap_reps;
        let boot_thetas: Vec<Vec<f64>> = (0..reps)
            .into_par_iter()
            .map(|rep| {
                let mut rng = FastRng::from_seed(opts.seed, 0xB007_0000 + rep as u64);
                let vw: Vec<f64> = (0..g.num_nodes).map(|_| rng.next_exp1()).collect();
                fit_irls(
                    &design,
                    Some(&vw),
                    IrlsConfig {
                        p,
                        neg_weight: neg_ht_weight,
                        l2_penalty: opts.l2_penalty.max(1e-6),
                        max_iters: opts.max_iters.min(30),
                        tol: opts.tol.max(1e-6),
                    },
                )
                .theta
            })
            .collect();

        let mut mean_th = vec![0.0_f64; p];
        for bth in &boot_thetas {
            for k in 0..p {
                mean_th[k] += bth[k];
            }
        }
        for v in &mut mean_th {
            *v /= reps as f64;
        }
        let mut bcov = vec![0.0_f64; p * p];
        let denom = (reps - 1) as f64;
        for bth in &boot_thetas {
            for r in 0..p {
                for c in 0..p {
                    bcov[r * p + c] += (bth[r] - mean_th[r]) * (bth[c] - mean_th[c]) / denom;
                }
            }
        }
        bcov
    } else {
        let h_inv = invert_matrix_f64(&sol.hess, p, opts.l2_penalty.max(1e-10));
        if sandwich {
            for r in 0..p {
                for c in 0..r {
                    meat[r * p + c] = meat[c * p + r];
                }
            }
            sandwich_cov(&h_inv, &meat)
        } else {
            h_inv
        }
    };

    for k in 0..p {
        if cov[k * p + k] < 0.0 {
            cov[k * p + k] = 0.0;
        }
    }

    let estimates: Vec<ErgmTermEstimate> = (0..p)
        .map(|k| {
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
        })
        .collect();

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

    ErgmFitResult {
        method_used,
        is_approximate: true,
        precision_note,
        estimates,
        covariance: cov,
        log_likelihood: log_pl,
        aic,
        bic,
        num_nodes: g.num_nodes,
        num_edges: num_pos,
        evaluated_dyads: design.len(),
        iterations: sol.iterations,
        converged: sol.converged,
        degeneracy_warning: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ergm::terms::prepare_terms;
    use tg_core::{CsrGraph, Result};
    use tg_statistics::ErgmMethod;

    #[test]
    fn cached_and_bounded_fits_share_the_objective_and_uncertainty() -> Result<()> {
        for directed in [false, true] {
            let graph = CsrGraph::from_edges(
                Some(12),
                &[
                    (0, 1, 1.),
                    (1, 0, 1.),
                    (0, 2, 1.),
                    (2, 1, 1.),
                    (2, 4, 1.),
                    (6, 8, 1.),
                    (4, 4, 1.),
                ],
                directed,
            )?;
            let raw = vec![
                ErgmTerm::Edges,
                if directed {
                    ErgmTerm::Mutual
                } else {
                    ErgmTerm::TwoStar
                },
            ];
            let (terms, gwesp) = prepare_terms(&raw, 12, directed, None)?;
            let g = SimpleErgmGraph::from_csr(&graph, gwesp);
            let stats = g.observed_stats(&terms);
            let mut opts = ErgmFitOpts::new(raw.clone(), ErgmMethod::Mple);
            opts.l2_penalty = 0.1;
            opts.seed = 77;
            for ratio in [0, 1] {
                opts.neg_sample_ratio = ratio;
                for reps in [0, 4] {
                    opts.bootstrap_reps = reps;
                    let fit = |limit| fit_mple_with_cache(&g, &raw, &terms, &stats, &opts, limit);
                    let cached = fit(2048);
                    let streamed = fit(0);
                    assert_eq!(cached.evaluated_dyads, streamed.evaluated_dyads);
                    assert_eq!(cached.method_used, streamed.method_used);
                    assert!(cached.converged && streamed.converged);
                    assert!((cached.log_likelihood - streamed.log_likelihood).abs() < 1e-7);
                    for (a, b) in cached.estimates.iter().zip(&streamed.estimates) {
                        assert!((a.theta - b.theta).abs() < 1e-7);
                        assert!((a.std_error - b.std_error).abs() < 1e-7);
                    }
                    for (a, b) in cached.covariance.iter().zip(&streamed.covariance) {
                        assert!((a - b).abs() < 1e-7);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn full_design_over_cache_limit_has_no_dyad_or_feature_arrays() -> Result<()> {
        let graph = CsrGraph::from_edges(Some(2_001), &[(1, 2, 1.)], false)?;
        let g = SimpleErgmGraph::from_csr(&graph, false);
        let terms = [PreparedTerm::Edges];
        let design = Design::prepare(&g, &terms, true, 2_000_999, 42, CACHE_DYAD_MATRIX_MAX_ROWS);
        assert!(matches!(design, Design::Full { .. }));
        assert_eq!(design.len(), 2_001_000);
        let counts = design.fold(
            || (0u64, 0u64),
            |(pairs, edges), d, x| {
                *pairs += 1;
                *edges += u64::from(d.is_edge);
                assert_eq!(x, [1.0]);
            },
            |(a, b), (c, d)| (a + c, b + d),
        );
        assert_eq!(counts, (2_001_000, 1));
        Ok(())
    }
}
