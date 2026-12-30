use super::linear::{invert_matrix_f64, softplus_stable, solve_linear_f64, two_sided_normal_p};
use super::mple::fit_mple_internal;
use super::observation::SimpleErgmGraph;
use super::simulation::{ChainDrawBatches, TntSampleConfig, sample_tnt_chain_batches};
use super::terms::PreparedTerm;
use tg_core::{Result, Workspace};
use tg_statistics::{ErgmFitOpts, ErgmFitResult, ErgmTerm, ErgmTermEstimate};

/// Compute pooled within-chain lag-1 sample autocorrelation $\rho_1 \in [-0.99, 0.99]$
/// and effective sample size $\text{ESS} \in [1, S]$ for each of the $p$ ERGM terms.
fn compute_chain_lag1_and_ess(
    ws: &Workspace,
    batches: &ChainDrawBatches,
) -> Result<(tg_core::WorkspaceBuffer<f64>, tg_core::WorkspaceBuffer<f64>)> {
    let p = batches.p;
    let total_draws = batches.total_draws();
    let mut lag1 = ws.alloc_filled(p, 0.0_f64)?;
    let mut ess = ws.alloc_filled(p, total_draws.max(1) as f64)?;
    let s_f = total_draws.max(1) as f64;

    for k in 0..p {
        let mut num_cov = 0.0_f64;
        let mut den_var = 0.0_f64;
        for cid in 0..batches.chains {
            let len = batches.per_chain;
            if len < 3 {
                continue;
            }
            let chain = batches.chain_slice(cid);
            let mean_c = chain.chunks_exact(p).map(|row| row[k]).sum::<f64>() / (len as f64);
            for t in 0..len {
                let d0 = chain[t * p + k] - mean_c;
                den_var += d0 * d0;
                if t >= 1 {
                    num_cov += d0 * (chain[(t - 1) * p + k] - mean_c);
                }
            }
        }
        let rho = if den_var > 1e-15 {
            (num_cov / den_var).clamp(-0.99, 0.99)
        } else {
            0.0
        };
        lag1[k] = rho;
        ess[k] = (s_f * (1.0 - rho) / (1.0 + rho).max(1e-6)).clamp(1.0, s_f);
    }
    Ok((lag1, ess))
}

/// Optimize Geyer-Thompson importance-sampled log-likelihood shift $\Delta\theta$ toward target
/// difference vector `target_diff` ($\in \mathbb{R}^p$), returning `(delta_theta, ess)`.
#[allow(clippy::too_many_arguments)]
fn solve_geyer_thompson_shift(
    ws: &Workspace,
    diffs: &[f64],
    s_cnt: usize,
    target_diff: &[f64],
    p: usize,
    l2_penalty: f64,
    max_iters: u32,
    tol: f64,
) -> Result<(tg_core::WorkspaceBuffer<f64>, f64)> {
    ws.check_cancelled()?;
    let mut dtheta = ws.alloc_filled(p, 0.0_f64)?;
    let mut weights = ws.alloc_filled::<f64>(s_cnt, 1.0_f64 / (s_cnt as f64))?;
    let mut cand_w = ws.alloc_filled::<f64>(s_cnt, 0.0)?;

    let update_weights = |dth: &[f64], w_out: &mut [f64]| -> (f64, f64) {
        let mut max_lp = f64::NEG_INFINITY;
        for (s, d) in diffs.chunks_exact(p).enumerate() {
            let mut dot = 0.0_f64;
            for k in 0..p {
                dot += dth[k] * d[k];
            }
            w_out[s] = dot;
            if dot > max_lp {
                max_lp = dot;
            }
        }
        let mut sum_w = 0.0_f64;
        let mut sum_w2 = 0.0_f64;
        for val in w_out.iter_mut() {
            let w = (*val - max_lp).exp();
            *val = w;
            sum_w += w;
            sum_w2 += w * w;
        }
        let log_mean_exp = max_lp + (sum_w / (s_cnt as f64)).ln();
        for val in w_out.iter_mut() {
            *val /= sum_w;
        }
        let ess = (sum_w * sum_w) / sum_w2.max(1e-30);
        (log_mean_exp, ess)
    };

    let eval_obj = |dth: &[f64], lme: f64| -> f64 {
        let mut lin = 0.0_f64;
        let mut reg = 0.0_f64;
        for k in 0..p {
            lin += dth[k] * target_diff[k];
            reg += 0.5 * l2_penalty * dth[k] * dth[k];
        }
        lin - lme - reg
    };

    let (cur_lme, mut cur_ess) = update_weights(&dtheta, weights.as_mut_slice());
    let mut cur_obj = eval_obj(&dtheta, cur_lme);

    for _ in 0..max_iters.clamp(5, 40) {
        ws.check_cancelled()?;
        let mut mean_d = ws.alloc_filled(p, 0.0_f64)?;
        for (s, d) in diffs.chunks_exact(p).enumerate() {
            let w_s = weights[s];
            for k in 0..p {
                mean_d[k] += w_s * d[k];
            }
        }

        let mut grad = ws.alloc_filled(p, 0.0_f64)?;
        for k in 0..p {
            grad[k] = target_diff[k] - mean_d[k] - l2_penalty * dtheta[k];
        }
        let grad_inf = grad.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if grad_inf <= tol {
            break;
        }

        let mut hess = ws.alloc_filled(p * p, 0.0_f64)?;
        for (s, d) in diffs.chunks_exact(p).enumerate() {
            let w_s = weights[s];
            for r in 0..p {
                let dr = d[r] - mean_d[r];
                for c in r..p {
                    hess[r * p + c] += w_s * dr * (d[c] - mean_d[c]);
                }
            }
        }
        for r in 0..p {
            for c in 0..r {
                hess[r * p + c] = hess[c * p + r];
            }
            hess[r * p + r] += l2_penalty;
        }

        let mut step = solve_linear_f64(ws, &hess, &grad, p, l2_penalty.max(1e-8))?;
        let max_s = step.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if max_s > 2.5 {
            let sc = 2.5 / max_s;
            for v in &mut step {
                *v *= sc;
            }
        }

        let mut alpha = 1.0_f64;
        let mut cand_dth = ws.copy(&dtheta)?;
        let mut accepted = false;
        for _ in 0..10 {
            ws.check_cancelled()?;
            for k in 0..p {
                cand_dth[k] = (dtheta[k] + alpha * step[k]).clamp(-15.0, 15.0);
            }
            let (lme, ess) = update_weights(&cand_dth, cand_w.as_mut_slice());
            let obj = eval_obj(&cand_dth, lme);
            if obj >= cur_obj - 1e-10 {
                let diff_inf = dtheta
                    .iter()
                    .zip(cand_dth.iter())
                    .fold(0.0_f64, |m, (a, b)| m.max((b - a).abs()));
                dtheta.copy_from_slice(&cand_dth);
                weights.as_mut_slice().copy_from_slice(cand_w.as_slice());
                cur_obj = obj;
                cur_ess = ess;
                accepted = true;
                if diff_inf <= tol {
                    return Ok((dtheta, cur_ess));
                }
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    Ok((dtheta, cur_ess))
}

pub(super) fn fit_mcmc_mle_internal(
    ws: &Workspace,
    g: &SimpleErgmGraph,
    raw_terms: &[ErgmTerm],
    terms: &[PreparedTerm],
    obs_stats: &[f64],
    opts: &ErgmFitOpts,
) -> Result<ErgmFitResult> {
    ws.check_cancelled()?;
    let p = terms.len();
    // Phase 0: Warm-start theta from MPLE (with slight ridge guard against complete separation)
    let mut warm_opts = opts.clone();
    warm_opts.bootstrap_reps = 0;
    warm_opts.l2_penalty = opts.l2_penalty.max(1e-5);
    let mple_init = fit_mple_internal(ws, g, raw_terms, terms, obs_stats, &warm_opts)?;
    let mut theta = ws.collect(
        mple_init
            .estimates
            .iter()
            .map(|e| e.theta.clamp(-12.0, 12.0)),
    )?;

    let phases = opts.mcmc_phases.clamp(1, 24);
    let total_dyads = g.total_dyads();
    let eff_burn_in = opts
        .mcmc_burn_in
        .max((total_dyads as usize).min(25_000) * 2);
    let eff_interval = opts.mcmc_interval.max(g.num_nodes);
    let eff_samples = opts.mcmc_samples.max(256);

    let mut converged = false;
    let mut phases_run = 0_u32;

    for phase in 0..phases {
        ws.check_cancelled()?;
        phases_run = phase + 1;
        let mut draw_batches = sample_tnt_chain_batches(
            ws,
            g,
            terms,
            &theta,
            TntSampleConfig {
                burn_in: eff_burn_in,
                total_samples: eff_samples,
                interval: eff_interval,
                num_chains: opts.mcmc_chains,
                seed: opts.seed,
                phase_salt: 100 + phase as u64,
            },
        )?;
        let s_cnt = draw_batches.total_draws();
        // Convert draws to centered `sim - obs` differences in-place without extra allocation.
        let mut mean_diff = ws.alloc_filled(p, 0.0_f64)?;
        for row in draw_batches.values.as_mut_slice().chunks_exact_mut(p) {
            for k in 0..p {
                row[k] -= obs_stats[k];
                mean_diff[k] += row[k] / (s_cnt as f64);
            }
        }

        let min_ess = (0.14 * (s_cnt as f64)).max(16.0);
        let gammas = [1.0_f64, 0.5, 0.25, 0.125, 0.05];
        let mut chosen_shift = ws.alloc_filled(p, 0.0_f64)?;
        let mut used_full_gamma = false;

        for &gamma in &gammas {
            let target = ws.collect(mean_diff.iter().map(|&m| (1.0 - gamma) * m))?;
            let (dth, ess) = solve_geyer_thompson_shift(
                ws,
                draw_batches.values.as_slice(),
                s_cnt,
                &target,
                p,
                opts.l2_penalty,
                opts.max_iters,
                opts.tol,
            )?;
            if ess >= min_ess || gamma <= 0.05 {
                chosen_shift = dth;
                used_full_gamma = (gamma - 1.0).abs() < 1e-9;
                break;
            }
        }
        drop(draw_batches);

        let mut max_delta = 0.0_f64;
        for k in 0..p {
            let next_v = (theta[k] + chosen_shift[k]).clamp(-20.0, 20.0);
            max_delta = max_delta.max((next_v - theta[k]).abs());
            theta[k] = next_v;
        }

        if used_full_gamma && max_delta <= opts.tol.max(5e-4) {
            converged = true;
            break;
        }
    }

    // Final diagnostic & covariance MCMC sample at fitted `theta`
    let final_chain_batches = sample_tnt_chain_batches(
        ws,
        g,
        terms,
        &theta,
        TntSampleConfig {
            burn_in: eff_burn_in,
            total_samples: eff_samples,
            interval: eff_interval,
            num_chains: opts.mcmc_chains,
            seed: opts.seed,
            phase_salt: 999,
        },
    )?;
    let s_cnt = final_chain_batches.total_draws();
    let (chain_lag1, chain_ess) = compute_chain_lag1_and_ess(ws, &final_chain_batches)?;
    let mut sim_mean = ws.alloc_filled(p, 0.0_f64)?;
    for row in final_chain_batches.rows() {
        for k in 0..p {
            sim_mean[k] += row[k] / (s_cnt as f64);
        }
    }
    let mut fisher_cov_g = ws.alloc_filled(p * p, 0.0_f64)?;
    let denom = (s_cnt.saturating_sub(1)).max(1) as f64;
    for row in final_chain_batches.rows() {
        for r in 0..p {
            let dr = row[r] - sim_mean[r];
            for c in r..p {
                fisher_cov_g[r * p + c] += dr * (row[c] - sim_mean[c]) / denom;
            }
        }
    }
    drop(final_chain_batches);

    for r in 0..p {
        for c in 0..r {
            fisher_cov_g[r * p + c] = fisher_cov_g[c * p + r];
        }
        if opts.l2_penalty > 0.0 {
            fisher_cov_g[r * p + r] += opts.l2_penalty;
        }
    }

    let mut param_cov = invert_matrix_f64(ws, &fisher_cov_g, p, opts.l2_penalty.max(1e-8))?;
    for k in 0..p {
        if param_cov[k * p + k] < 0.0 {
            param_cov[k * p + k] = 0.0;
        }
    }

    let mut max_t_ratio = 0.0_f64;
    let estimates = ws.collect((0..p).map(|k| {
        let sd_g = fisher_cov_g[k * p + k].max(0.0).sqrt();
        let t_ratio = if sd_g > 1e-12 {
            (sim_mean[k] - obs_stats[k]) / sd_g
        } else {
            (sim_mean[k] - obs_stats[k]).abs()
        };
        max_t_ratio = max_t_ratio.max(t_ratio.abs());
        let se = param_cov[k * p + k].max(0.0).sqrt();
        let th = theta[k];
        let z = if se > 1e-15 { th / se } else { 0.0 };
        ErgmTermEstimate {
            name: raw_terms[k].label(),
            theta: th,
            std_error: se,
            z_score: z,
            p_value: two_sided_normal_p(z),
            observed_stat: obs_stats[k],
            mcmc_t_ratio: Some(t_ratio),
            mcmc_lag1_autocorr: Some(chain_lag1[k]),
            mcmc_ess: Some(chain_ess[k]),
        }
    }))?;

    if max_t_ratio <= 0.15 {
        converged = true;
    }
    let degeneracy_warning = max_t_ratio > 0.35;

    // 5-point Thermodynamic Path-Sampling (Bridge) Log-Likelihood from baseline reference theta_0
    let mut theta_base = ws.alloc_filled(p, 0.0_f64)?;
    let log_kappa_base =
        if let Some(edge_idx) = raw_terms.iter().position(|t| matches!(t, ErgmTerm::Edges)) {
            let m_obs = g.pos_edges.len() as f64;
            let d_f = (total_dyads.max(1)) as f64;
            let p0 = ((m_obs + 0.5) / (d_f + 1.0)).clamp(1e-6, 1.0 - 1e-6);
            let th0 = (p0 / (1.0 - p0)).ln();
            theta_base[edge_idx] = th0;
            d_f * softplus_stable(th0)
        } else {
            (total_dyads as f64) * std::f64::consts::LN_2
        };

    let bridge_steps = 5_usize;
    let bridge_samples = (eff_samples / 4).max(128);
    let bridge_burn = (eff_burn_in / 3).max(2_000);
    let mut delta_log_kappa = 0.0_f64;
    let diff_theta = ws.collect(theta.iter().zip(theta_base.iter()).map(|(a, b)| a - b))?;

    for b in 0..bridge_steps {
        ws.check_cancelled()?;
        let frac = ((b as f64) + 0.5) / (bridge_steps as f64);
        let th_mid = ws.collect(
            theta_base
                .iter()
                .zip(diff_theta.iter())
                .map(|(b0, d)| b0 + frac * d),
        )?;
        let b_draws = sample_tnt_chain_batches(
            ws,
            g,
            terms,
            &th_mid,
            TntSampleConfig {
                burn_in: bridge_burn,
                total_samples: bridge_samples,
                interval: eff_interval,
                num_chains: opts.mcmc_chains.clamp(1, 4),
                seed: opts.seed,
                phase_salt: 500 + b as u64,
            },
        )?;
        let bs = b_draws.total_draws() as f64;
        let mut mean_b = ws.alloc_filled(p, 0.0_f64)?;
        for row in b_draws.rows() {
            for k in 0..p {
                mean_b[k] += row[k] / bs;
            }
        }
        let mut dot = 0.0_f64;
        for k in 0..p {
            dot += diff_theta[k] * mean_b[k];
        }
        delta_log_kappa += dot / (bridge_steps as f64);
    }

    let log_kappa_hat = log_kappa_base + delta_log_kappa;
    let lin_obs: f64 = theta
        .iter()
        .zip(obs_stats.iter())
        .map(|(th, &st)| th * st)
        .sum();
    let log_lik = lin_obs - log_kappa_hat;
    let p_f = p as f64;
    let aic = -2.0 * log_lik + 2.0 * p_f;
    let bic = -2.0 * log_lik + p_f * (total_dyads.max(1) as f64).ln();

    Ok(ErgmFitResult {
        method_used: "mcmc_mle".to_string(),
        is_approximate: true,
        precision_note: format!(
            "Multi-chain Tie-No-Tie MCMC Maximum Likelihood ({} chains x {} samples/phase, max |t_ratio|={:.3})",
            opts.mcmc_chains.clamp(1, 32),
            s_cnt,
            max_t_ratio
        ),
        estimates: estimates.into_column(),
        covariance: param_cov.into_column(),
        log_likelihood: log_lik,
        aic,
        bic,
        num_nodes: g.num_nodes,
        num_edges: g.pos_edges.len(),
        evaluated_dyads: total_dyads,
        iterations: phases_run,
        converged,
        degeneracy_warning,
    })
}
