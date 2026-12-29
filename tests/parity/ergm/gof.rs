//! Structural Goodness-of-Fit (`ergm_gof`) well-specified vs misspecified diagnostics.
#![allow(unused_imports)]

use std::collections::HashSet;

use super::fixtures::*;
use tidegraph::{
    self as tg, AnalyticsOp, Engine, ErgmFitOpts, ErgmGofOpts, ErgmMethod, ErgmSimulateOpts,
    ErgmTerm, Graph, KernelOp, OpPrecision,
};

#[test]
fn ergm_goodness_of_fit_validates_well_specified_and_flags_misspecified_models() {
    // Part A: Build a clustered caveman network (4 cliques of size 5 = 40 intra-clique edges + 3 single bridges = 43 edges on N=20)
    let n = 20_usize;
    let mut edges = Vec::new();
    let mut groups = vec![0_u16; n];
    for c in 0..4 {
        let base = c * 5;
        for off in 0..5 {
            groups[base + off] = c as u16;
        }
        for i in 0..5 {
            for j in (i + 1)..5 {
                edges.push(((base + i) as u32, (base + j) as u32));
            }
        }
        if c + 1 < 4 {
            edges.push(((base + 4) as u32, ((c + 1) * 5) as u32));
        }
    }
    let (caveman_g, _) = graph_and_adj_from_edges(n, &edges, Some(&groups), false);

    // Fit a deliberately MISSPECIFIED dyad-independent Erdos-Renyi (`edges`-only) model:
    // Erdos-Renyi cannot reproduce dense triadic ESP clustering of cliques!
    let er_terms = vec![ErgmTerm::Edges];
    let mut er_fit_opts = ErgmFitOpts::new(er_terms.clone(), ErgmMethod::Mple);
    er_fit_opts.neg_sample_ratio = 0;
    let er_fit = caveman_g.ergm_fit(&er_fit_opts).unwrap();

    let mut er_gof_opts = ErgmGofOpts::new(er_terms, vec![er_fit.estimates[0].theta]);
    er_gof_opts.nsim = 64;
    er_gof_opts.burn_in = 6_000;
    er_gof_opts.interval = 200;
    er_gof_opts.mcmc_chains = 4;
    er_gof_opts.seed = 2026;
    let er_gof = caveman_g.ergm_gof(&er_gof_opts).unwrap();

    assert_eq!(er_gof.nsim, 64);
    assert_eq!(er_gof.num_nodes, n);
    assert_eq!(er_gof.num_edges, 43);
    assert!(er_gof.is_approximate);

    // Exact conservation invariants on observed histogram totals:
    let deg_obs_sum: f64 = er_gof
        .bins
        .iter()
        .filter(|b| b.category == "degree")
        .map(|b| b.observed)
        .sum();
    let esp_obs_sum: f64 = er_gof
        .bins
        .iter()
        .filter(|b| b.category == "esp")
        .map(|b| b.observed)
        .sum();
    let dist_obs_sum: f64 = er_gof
        .bins
        .iter()
        .filter(|b| b.category == "distance")
        .map(|b| b.observed)
        .sum();
    assert!((deg_obs_sum - (n as f64)).abs() < 1e-9);
    assert!((esp_obs_sum - 43.0).abs() < 1e-9);
    assert!((dist_obs_sum - ((n * (n - 1) / 2) as f64)).abs() < 1e-9);

    // Erdos-Renyi MUST fail ESP Goodness-of-Fit on a caveman clique graph (`min_p_value < 0.05`)
    let min_esp_p = er_gof
        .bins
        .iter()
        .filter(|b| b.category == "esp")
        .map(|b| b.p_value)
        .fold(1.0_f64, f64::min);
    assert!(
        min_esp_p < 0.05 && er_gof.min_p_value < 0.05,
        "Expected Erdos-Renyi GOF to flag ESP misspecification on caveman cliques, got min_esp_p={min_esp_p}"
    );

    // Part B: Generate a graph from a true curved ERGM (`edges + gwesp:0.5 + nodematch`), fit MCMC-MLE
    // (checking lag-1 autocorrelation & ESS diagnostics), and verify GOF passes!
    let true_terms = vec![
        ErgmTerm::Edges,
        ErgmTerm::Gwesp { decay: 0.5 },
        ErgmTerm::NodeMatch {
            name: Some("group".into()),
            values: None,
        },
    ];
    let true_theta = vec![-2.10, 0.45, 1.00];
    let mut sim_opts = ErgmSimulateOpts::new(true_terms.clone(), true_theta);
    sim_opts.burn_in = 25_000;
    sim_opts.seed = 31415;
    let well_g = caveman_g.ergm_simulate(&sim_opts).unwrap();

    let mut mcmle_opts = ErgmFitOpts::new(true_terms.clone(), ErgmMethod::McmcMle);
    mcmle_opts.mcmc_phases = 5;
    mcmle_opts.mcmc_burn_in = 6_000;
    mcmle_opts.mcmc_samples = 1_024;
    mcmle_opts.mcmc_interval = 48;
    mcmle_opts.mcmc_chains = 4;
    mcmle_opts.seed = 777;
    let well_fit = well_g.ergm_fit(&mcmle_opts).unwrap();
    for est in &well_fit.estimates {
        let lag1 = est.mcmc_lag1_autocorr.expect("mcmc_lag1_autocorr present");
        let ess = est.mcmc_ess.expect("mcmc_ess present");
        assert!((-1.0..=1.0).contains(&lag1));
        assert!(ess >= 1.0);
    }

    let fitted_theta: Vec<f64> = well_fit.estimates.iter().map(|e| e.theta).collect();
    let mut well_gof_opts = ErgmGofOpts::new(true_terms, fitted_theta);
    well_gof_opts.nsim = 64;
    well_gof_opts.burn_in = 8_000;
    well_gof_opts.interval = 200;
    well_gof_opts.mcmc_chains = 4;
    well_gof_opts.seed = 888;
    let well_gof = well_g.ergm_gof(&well_gof_opts).unwrap();
    assert!(
        well_gof.pass_rate_05 >= 0.80,
        "Well-specified curved ERGM GOF pass_rate_05 ({:.3}) should be >= 0.80",
        well_gof.pass_rate_05
    );
    assert!(
        well_gof.max_model_abs_t_ratio < 0.30,
        "Well-specified MCMC-MLE GOF max_model_abs_t_ratio ({:.3}) should be < 0.30",
        well_gof.max_model_abs_t_ratio
    );
}
