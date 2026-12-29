//! Exact 1,024-graph partition-function TNT/MCMLE oracle and directed simulation recovery.
#![allow(unused_imports)]

use std::collections::HashSet;

use super::fixtures::*;
use tidegraph::{
    self as tg, AnalyticsOp, Engine, ErgmFitOpts, ErgmGofOpts, ErgmMethod, ErgmSimulateOpts,
    ErgmTerm, Graph, KernelOp, OpPrecision,
};

#[test]
fn ergm_exact_1024_graph_partition_function_oracle_tnt_mcmc_and_mcmle() {
    // N = 5 undirected vertices -> D = 10 dyads -> 2^10 = 1,024 possible graphs.
    // Enumerate all 1,024 graphs to obtain the EXACT analytical partition function kappa(theta),
    // exact moments E_theta[g(Y)], and exact Maximum Likelihood Estimator theta_MLE!
    let n = 5_usize;
    let node_types: Vec<u16> = vec![0, 0, 1, 1, 1];
    let dyads: Vec<(usize, usize)> = vec![
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 3),
        (2, 4),
        (3, 4),
    ];
    let terms = vec![
        ErgmTerm::Edges,
        ErgmTerm::Gwesp { decay: 0.5 },
        ErgmTerm::NodeMatch {
            name: None,
            values: None,
        },
    ];
    let p = terms.len();

    let mut all_stats: Vec<[f64; 3]> = Vec::with_capacity(1024);
    for mask in 0_u32..1024 {
        let mut adj = vec![vec![false; n]; n];
        for (bit, &(u, v)) in dyads.iter().enumerate() {
            if (mask & (1 << bit)) != 0 {
                adj[u][v] = true;
                adj[v][u] = true;
            }
        }
        let st = oracle_sufficient_stats(n, false, &adj, &terms, &node_types);
        all_stats.push([st[0], st[1], st[2]]);
    }

    let exact_moments = |th: &[f64; 3]| -> (f64, [f64; 3], [[f64; 3]; 3]) {
        let mut max_lp = f64::NEG_INFINITY;
        let mut lps = [0.0_f64; 1024];
        for (m, g) in all_stats.iter().enumerate() {
            let lp = th[0] * g[0] + th[1] * g[1] + th[2] * g[2];
            lps[m] = lp;
            if lp > max_lp {
                max_lp = lp;
            }
        }
        let mut sum_w = 0.0_f64;
        let mut probs = [0.0_f64; 1024];
        for m in 0..1024 {
            let w = (lps[m] - max_lp).exp();
            probs[m] = w;
            sum_w += w;
        }
        let log_kappa = max_lp + sum_w.ln();
        let mut mean = [0.0_f64; 3];
        for m in 0..1024 {
            probs[m] /= sum_w;
            for k in 0..3 {
                mean[k] += probs[m] * all_stats[m][k];
            }
        }
        let mut cov = [[0.0_f64; 3]; 3];
        for m in 0..1024 {
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] +=
                        probs[m] * (all_stats[m][r] - mean[r]) * (all_stats[m][c] - mean[c]);
                }
            }
        }
        (log_kappa, mean, cov)
    };

    // Part A: Verify `ergm_simulate` TNT MCMC stationary expectations match exact 1,024-graph moments!
    let true_theta = [-0.75_f64, 0.42, 0.68];
    let (_, exact_mean, exact_cov) = exact_moments(&true_theta);
    let (seed_g, _) =
        graph_and_adj_from_edges(n, &[(0, 1), (2, 3), (3, 4)], Some(&node_types), false);

    let num_sims = 2_400_usize;
    let mut emp_mean = [0.0_f64; 3];
    for s in 0..num_sims {
        let mut sim_opts = ErgmSimulateOpts::new(terms.clone(), true_theta.to_vec());
        sim_opts.burn_in = 1_200;
        sim_opts.seed = 10_000 + s as u64;
        let sim_g = seed_g.ergm_simulate(&sim_opts).unwrap();
        let csr = sim_g.as_csr().unwrap();
        let mut adj = vec![vec![false; n]; n];
        for u in 0..n {
            for pos in (csr.indptr[u] as usize)..(csr.indptr[u + 1] as usize) {
                adj[u][csr.indices[pos] as usize] = true;
            }
        }
        let st = oracle_sufficient_stats(n, false, &adj, &terms, &node_types);
        for k in 0..p {
            emp_mean[k] += st[k] / (num_sims as f64);
        }
    }
    for k in 0..p {
        let mc_se = (exact_cov[k][k] / (num_sims as f64)).sqrt();
        let z_err = (emp_mean[k] - exact_mean[k]).abs() / mc_se;
        assert!(
            z_err < 2.5,
            "TNT MCMC empirical mean[{}] = {:.4} diverged from exact 1024-graph analytical mean {:.4} (z_err={:.2}, mc_se={:.4})",
            k,
            emp_mean[k],
            exact_mean[k],
            z_err,
            mc_se
        );
    }

    // Part B: Pick a strictly interior observed graph in the convex hull of sufficient statistics
    // (5 of 10 edges, 1 triangle `{2,3,4}`, 3 of 4 within-group edges + 2 of 6 cross-group edges)
    // so a unique finite analytical MLE exists over the 1,024-graph partition function!
    let obs_edges: &[(u32, u32)] = &[(2, 3), (3, 4), (2, 4), (0, 2), (1, 3)];
    let (obs_g, obs_adj) = graph_and_adj_from_edges(n, obs_edges, Some(&node_types), false);
    let obs_vec = oracle_sufficient_stats(n, false, &obs_adj, &terms, &node_types);

    let mut exact_mle = [0.0_f64; 3];
    for _ in 0..60 {
        let (_, mean, cov) = exact_moments(&exact_mle);
        let grad = [
            obs_vec[0] - mean[0],
            obs_vec[1] - mean[1],
            obs_vec[2] - mean[2],
        ];
        // 3x3 solve cov * step = grad
        let mut aug = [[0.0_f64; 4]; 3];
        for r in 0..3 {
            for c in 0..3 {
                aug[r][c] = cov[r][c];
            }
            aug[r][r] += 1e-12;
            aug[r][3] = grad[r];
        }
        for col in 0..3 {
            let mut piv = col;
            for row in (col + 1)..3 {
                if aug[row][col].abs() > aug[piv][col].abs() {
                    piv = row;
                }
            }
            aug.swap(col, piv);
            let d = aug[col][col];
            for k in col..4 {
                aug[col][k] /= d;
            }
            for row in 0..3 {
                if row != col {
                    let f = aug[row][col];
                    for k in col..4 {
                        aug[row][k] -= f * aug[col][k];
                    }
                }
            }
        }
        for r in 0..3 {
            exact_mle[r] += aug[r][3];
        }
    }
    let (exact_lk, _, _) = exact_moments(&exact_mle);
    let exact_log_lik =
        exact_mle[0] * obs_vec[0] + exact_mle[1] * obs_vec[1] + exact_mle[2] * obs_vec[2]
            - exact_lk;

    let mut mcmle_opts = ErgmFitOpts::new(terms, ErgmMethod::McmcMle);
    mcmle_opts.mcmc_phases = 7;
    mcmle_opts.mcmc_burn_in = 3_000;
    mcmle_opts.mcmc_samples = 3_200;
    mcmle_opts.mcmc_interval = 25;
    mcmle_opts.mcmc_chains = 8;
    mcmle_opts.seed = 2026;
    let fit = obs_g.ergm_fit(&mcmle_opts).unwrap();

    assert_eq!(fit.method_used, "mcmc_mle");
    assert!(fit.converged);
    assert!(!fit.degeneracy_warning);
    for (k, est) in fit.estimates.iter().enumerate() {
        let tr = est.mcmc_t_ratio.unwrap();
        assert!(
            tr.abs() < 0.15,
            "MCMLE term {} t-ratio {:.4} exceeded 0.15",
            est.name,
            tr
        );
        assert!(
            (est.theta - exact_mle[k]).abs() < 0.16,
            "MCMLE theta[{}] ({}) = {:.4} diverged from exact 1024-graph MLE {:.4}",
            k,
            est.name,
            est.theta,
            exact_mle[k]
        );
    }
    assert!(
        (fit.log_likelihood - exact_log_lik).abs() < 0.25,
        "Bridge log_likelihood {:.4} diverged from exact {:.4}",
        fit.log_likelihood,
        exact_log_lik
    );

    // Part C: Convex-hull boundary complete separation (all 4 of 4 within-group dyads present ->
    // true unregularized MLE is +infinity): verify finite, non-NaN clamped output & degeneracy guard.
    let (sep_g, _) = graph_and_adj_from_edges(
        n,
        &[(0, 1), (2, 3), (3, 4), (2, 4), (0, 2)],
        Some(&node_types),
        false,
    );
    let sep_fit = sep_g.ergm_fit(&mcmle_opts).unwrap();
    for est in &sep_fit.estimates {
        assert!(est.theta.is_finite() && est.std_error.is_finite() && est.p_value.is_finite());
    }
    assert!(sep_fit.log_likelihood.is_finite());
}

#[test]
fn ergm_directed_simulation_parameter_recovery_and_precision_contract() {
    // 1. Verify OpPrecision taxonomy across all AnalyticsOp & 4 KernelOp variants
    assert_eq!(AnalyticsOp::ALL.len(), 41);
    assert_eq!(
        AnalyticsOp::SbmFit.precision(),
        OpPrecision::StatisticalEstimator
    );
    assert_eq!(
        AnalyticsOp::SteinerTree.precision(),
        OpPrecision::ApproximationBound
    );
    assert!(!AnalyticsOp::SteinerTree.precision().is_exact_by_default());
    assert_eq!(
        AnalyticsOp::GreedyColoring.precision(),
        OpPrecision::Heuristic
    );
    assert_eq!(AnalyticsOp::Leiden.precision(), OpPrecision::Heuristic);
    assert_eq!(AnalyticsOp::Louvain.precision(), OpPrecision::Heuristic);
    assert_eq!(AnalyticsOp::Lpa.precision(), OpPrecision::Heuristic);
    assert_eq!(
        AnalyticsOp::BetweennessCentrality.precision(),
        OpPrecision::ExactOrSampled
    );
    assert_eq!(
        AnalyticsOp::ErgmFit.precision(),
        OpPrecision::StatisticalEstimator
    );
    assert_eq!(
        AnalyticsOp::ErgmSimulate.precision(),
        OpPrecision::StatisticalEstimator
    );
    assert_eq!(
        AnalyticsOp::ErgmGof.precision(),
        OpPrecision::StatisticalEstimator
    );
    assert_eq!(AnalyticsOp::MaxFlow.precision(), OpPrecision::Exact);
    assert_eq!(
        AnalyticsOp::MaxWeightMatching.precision(),
        OpPrecision::Exact
    );
    assert_eq!(KernelOp::Jaccard.precision(), OpPrecision::Exact);
    assert_eq!(KernelOp::MinHash.precision(), OpPrecision::Heuristic);
    assert_eq!(KernelOp::CosineKnn.precision(), OpPrecision::ExactOrSampled);

    // 2. Simulate a 36-node directed network with strong reciprocity & homophily, then recover parameters
    let n = 36_usize;
    let depts: Vec<u16> = (0..n).map(|i| (i % 3) as u16).collect();
    let (template_g, _) = graph_and_adj_from_edges(n, &[(0, 1)], Some(&depts), true);

    let json_sim = r#"{
        "terms": ["edges", "mutual", "gwesp:0.5", "nodematch:dept"],
        "theta": [-2.55, 1.65, 0.35, 1.05],
        "burn_in": 35000,
        "seed": 12345
    }"#;
    let sim_g = template_g
        .ergm_simulate_json(json_sim, Engine::Auto)
        .unwrap();
    assert!(sim_g.is_directed());
    assert_eq!(sim_g.num_nodes(), n);
    assert!(sim_g.num_edges() >= 25 && sim_g.num_edges() <= 500);

    let fit_json = sim_g
        .ergm_fit_json(
            r#"{"terms": ["edges", "mutual", "gwesp:0.5", "nodematch:dept"], "method": "mple", "neg_sample_ratio": 0}"#,
            Engine::Cpu,
        )
        .unwrap();
    let parsed: tg::ErgmFitResult = serde_json::from_str(&fit_json).unwrap();
    assert!(parsed.converged);
    assert!(parsed.estimates[0].theta < -1.2); // sparse negative baseline
    assert!(parsed.estimates[1].theta > 0.6 && parsed.estimates[1].p_value < 0.05); // significant positive reciprocity
    assert!(parsed.estimates[3].theta > 0.4 && parsed.estimates[3].p_value < 0.05); // significant positive homophily

    // 3. Red Line 1: explicit GPU engine on `ergm_fit` / `ergm_gof` must fail fast, never silently falling back to CPU
    let gpu_err = sim_g.ergm_fit_json(r#"{"terms": ["edges"], "method":"mple"}"#, Engine::Gpu);
    assert!(gpu_err.is_err());
    let gpu_gof_err = sim_g.ergm_gof_json(r#"{"terms": ["edges"], "theta": [-1.5]}"#, Engine::Gpu);
    assert!(gpu_gof_err.is_err());
}
