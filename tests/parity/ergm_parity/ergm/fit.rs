//! Exact 15-term MPLE brute-force parity and Raftery case-control convergence tests.
#![allow(unused_imports)]

use std::collections::HashSet;

use super::fixtures::*;
use tidegraph::{
    self as tg, AnalyticsOp, Engine, ErgmFitOpts, ErgmGofOpts, ErgmMethod, ErgmSimulateOpts,
    ErgmTerm, Graph, KernelOp, OpPrecision,
};

#[test]
fn ergm_all_15_terms_observed_stats_and_exact_mple_match_bruteforce_oracle() {
    // 1. Undirected 16-node Florentine Renaissance Families Marriage Network (Padgett & Ansell 1993)
    // Wealth (thousands of lira) & faction/priorates category for each family:
    let n_flo = 16_usize;
    let flo_edges: &[(u32, u32)] = &[
        (0, 8),
        (1, 5),
        (1, 6),
        (1, 8),
        (2, 4),
        (2, 8),
        (3, 6),
        (3, 10),
        (3, 14),
        (4, 10),
        (4, 13),
        (6, 7),
        (6, 15),
        (8, 12),
        (8, 13),
        (8, 15),
        (9, 13),
        (10, 14),
        (12, 14),
        (12, 15),
    ];
    let flo_factions: Vec<u16> = vec![0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0];
    let flo_wealth: Vec<f64> = vec![
        0.10, 0.36, 0.55, 0.44, 0.20, 0.32, 0.08, 0.42, 1.03, 0.48, 0.49, 0.03, 0.27, 0.10, 1.46,
        0.48,
    ];
    let (g_flo, adj_flo) = graph_and_adj_from_edges(n_flo, flo_edges, Some(&flo_factions), false);

    let undir_terms = vec![
        ErgmTerm::Edges,
        ErgmTerm::TwoStar,
        ErgmTerm::Triangles,
        ErgmTerm::Gwdegree { decay: 0.45 },
        ErgmTerm::Gwesp { decay: 0.55 },
        ErgmTerm::NodeMatch {
            name: Some("faction".into()),
            values: None,
        },
        ErgmTerm::NodeCov {
            name: Some("wealth".into()),
            values: flo_wealth.clone(),
        },
        ErgmTerm::AbsDiff {
            name: Some("wealth".into()),
            values: flo_wealth.clone(),
        },
    ];

    // Check all 8 undirected observed statistics + check well-conditioned 5-term MPLE against brute-force oracle
    let mut all_undir_opts = ErgmFitOpts::new(undir_terms.clone(), ErgmMethod::Mple);
    all_undir_opts.neg_sample_ratio = 0;
    all_undir_opts.l2_penalty = 1e-4;
    let res_all_undir = g_flo.ergm_fit(&all_undir_opts).unwrap();
    let oracle_obs_undir =
        oracle_sufficient_stats(n_flo, false, &adj_flo, &undir_terms, &flo_factions);
    for (idx, est) in res_all_undir.estimates.iter().enumerate() {
        assert!(
            (est.observed_stat - oracle_obs_undir[idx]).abs() < 1e-11,
            "undirected observed_stat mismatch on {}: got {}, expected {}",
            est.name,
            est.observed_stat,
            oracle_obs_undir[idx]
        );
    }

    // Standard non-collinear curved ERGM specification on Florentine Families:
    let flo_fit_terms = vec![
        ErgmTerm::Edges,
        ErgmTerm::Gwdegree { decay: 0.45 },
        ErgmTerm::Gwesp { decay: 0.55 },
        ErgmTerm::NodeMatch {
            name: Some("faction".into()),
            values: None,
        },
        ErgmTerm::AbsDiff {
            name: Some("wealth".into()),
            values: flo_wealth,
        },
    ];
    let mut flo_opts = ErgmFitOpts::new(flo_fit_terms.clone(), ErgmMethod::Mple);
    flo_opts.neg_sample_ratio = 0;
    flo_opts.tol = 1e-11;
    let flo_res = g_flo.ergm_fit(&flo_opts).unwrap();
    assert_eq!(flo_res.method_used, "exact_mple");
    assert!(flo_res.is_approximate);
    assert!(flo_res.converged);
    assert_eq!(flo_res.evaluated_dyads, 120);

    let (or_theta, or_se, or_lpl) =
        oracle_exact_mple(n_flo, false, &adj_flo, &flo_fit_terms, &flo_factions);
    assert!(
        (flo_res.log_likelihood - or_lpl).abs() < 1e-9,
        "Florentine MPLE log_pl mismatch: {} vs {}",
        flo_res.log_likelihood,
        or_lpl
    );
    for k in 0..flo_fit_terms.len() {
        assert!(
            (flo_res.estimates[k].theta - or_theta[k]).abs() < 1e-8,
            "Florentine MPLE theta[{}] ({}) mismatch: {} vs {}",
            k,
            flo_res.estimates[k].name,
            flo_res.estimates[k].theta,
            or_theta[k]
        );
        assert!(
            (flo_res.estimates[k].std_error - or_se[k]).abs() < 1e-8,
            "Florentine MPLE SE[{}] ({}) mismatch: {} vs {}",
            k,
            flo_res.estimates[k].name,
            flo_res.estimates[k].std_error,
            or_se[k]
        );
    }

    // 2. Directed 12-node network testing EVERY directed term (`Mutual`, `OutStar2`, `InStar2`,
    //    `TwoPath`, `Triangles`/`ttriad`, `CyclicTriads`/`ctriad`, `Gwdegree`, `Gwesp`, `NodeOutCov`, `NodeInCov`)
    let n_dir = 12_usize;
    let dir_edges: &[(u32, u32)] = &[
        (0, 1),
        (1, 0),
        (1, 2),
        (0, 2),
        (2, 0),
        (2, 3),
        (3, 4),
        (4, 2),
        (3, 5),
        (5, 3),
        (5, 6),
        (3, 6),
        (6, 7),
        (7, 8),
        (8, 6),
        (8, 9),
        (9, 10),
        (8, 10),
        (10, 11),
        (11, 10),
        (0, 5),
        (4, 9),
        (7, 11),
        (1, 6),
    ];
    let dir_types: Vec<u16> = vec![1, 1, 1, 2, 2, 2, 1, 1, 2, 2, 1, 2];
    let sender_cov: Vec<f64> = (0..n_dir).map(|i| (i as f64) * 0.15 - 0.8).collect();
    let receiver_cov: Vec<f64> = (0..n_dir)
        .map(|i| ((i * 7 % 11) as f64) * 0.12 - 0.5)
        .collect();
    let (g_dir, adj_dir) = graph_and_adj_from_edges(n_dir, dir_edges, Some(&dir_types), true);

    let all_dir_terms = vec![
        ErgmTerm::Edges,
        ErgmTerm::Mutual,
        ErgmTerm::OutStar2,
        ErgmTerm::InStar2,
        ErgmTerm::TwoPath,
        ErgmTerm::Triangles,
        ErgmTerm::CyclicTriads,
        ErgmTerm::Gwdegree { decay: 0.40 },
        ErgmTerm::Gwesp { decay: 0.50 },
        ErgmTerm::NodeMatch {
            name: Some("group".into()),
            values: None,
        },
        ErgmTerm::NodeOutCov {
            name: Some("send".into()),
            values: sender_cov.clone(),
        },
        ErgmTerm::NodeInCov {
            name: Some("recv".into()),
            values: receiver_cov.clone(),
        },
    ];
    let mut all_dir_opts = ErgmFitOpts::new(all_dir_terms.clone(), ErgmMethod::Mple);
    all_dir_opts.neg_sample_ratio = 0;
    all_dir_opts.l2_penalty = 1e-3;
    let res_all_dir = g_dir.ergm_fit(&all_dir_opts).unwrap();
    let oracle_obs_dir = oracle_sufficient_stats(n_dir, true, &adj_dir, &all_dir_terms, &dir_types);
    for (idx, est) in res_all_dir.estimates.iter().enumerate() {
        assert!(
            (est.observed_stat - oracle_obs_dir[idx]).abs() < 1e-11,
            "directed observed_stat mismatch on {}: got {}, expected {}",
            est.name,
            est.observed_stat,
            oracle_obs_dir[idx]
        );
    }

    // Verify exact directed MPLE (including directed OTP `Gwesp`, `CyclicTriads`, `Mutual`, `TwoPath`)
    // against brute-force adjacency-flip change-statistic oracle!
    let dir_fit_terms = vec![
        ErgmTerm::Edges,
        ErgmTerm::Mutual,
        ErgmTerm::TwoPath,
        ErgmTerm::CyclicTriads,
        ErgmTerm::Gwesp { decay: 0.50 },
        ErgmTerm::NodeOutCov {
            name: Some("send".into()),
            values: sender_cov,
        },
        ErgmTerm::NodeInCov {
            name: Some("recv".into()),
            values: receiver_cov,
        },
    ];
    let mut dir_opts = ErgmFitOpts::new(dir_fit_terms.clone(), ErgmMethod::Mple);
    dir_opts.neg_sample_ratio = 0;
    dir_opts.tol = 1e-11;
    let dir_res = g_dir.ergm_fit(&dir_opts).unwrap();
    let (dor_theta, dor_se, dor_lpl) =
        oracle_exact_mple(n_dir, true, &adj_dir, &dir_fit_terms, &dir_types);

    assert!(
        (dir_res.log_likelihood - dor_lpl).abs() < 1e-9,
        "Directed MPLE log_pl mismatch: {} vs {}",
        dir_res.log_likelihood,
        dor_lpl
    );
    for k in 0..dir_fit_terms.len() {
        assert!(
            (dir_res.estimates[k].theta - dor_theta[k]).abs() < 1e-8,
            "Directed MPLE theta[{}] ({}) mismatch: {} vs {}",
            k,
            dir_res.estimates[k].name,
            dir_res.estimates[k].theta,
            dor_theta[k]
        );
        assert!(
            (dir_res.estimates[k].std_error - dor_se[k]).abs() < 1e-8,
            "Directed MPLE SE[{}] ({}) mismatch: {} vs {}",
            k,
            dir_res.estimates[k].name,
            dir_res.estimates[k].std_error,
            dor_se[k]
        );
    }
}

#[test]
fn ergm_raftery_case_control_sampled_mple_tracks_full_mple_on_large_graph() {
    // 1,200-node clustered homophily graph (719,400 undirected dyads):
    // Compare exact 719,400-dyad MPLE vs 10:1 Case-Control Sampled MPLE (~66,000 dyads, >10x fewer!)
    let n = 1_200_usize;
    let groups: Vec<u16> = (0..n).map(|i| (i % 6) as u16).collect();
    let mut edge_set: HashSet<(u32, u32)> = HashSet::new();
    let mut rng_state = 0x5447_E46A_u64;
    let mut next_r = || {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1_u64 << 53) as f64)
    };

    // Intra-group dense triads + sparse inter-group links (~5,500 edges)
    for u in 0..n {
        for step in 1..=14 {
            let v = (u + step * 6) % n; // same group (`% 6`)
            if u < v && next_r() < 0.34 {
                edge_set.insert((u as u32, v as u32));
            }
        }
        for _ in 0..3 {
            let v = ((next_r() * (n as f64)) as usize).min(n - 1);
            if u != v && next_r() < 0.30 {
                let pair = if u < v {
                    (u as u32, v as u32)
                } else {
                    (v as u32, u as u32)
                };
                edge_set.insert(pair);
            }
        }
    }
    let edges: Vec<(u32, u32)> = edge_set.into_iter().collect();
    let (g, _) = graph_and_adj_from_edges(n, &edges, Some(&groups), false);

    let terms = vec![
        ErgmTerm::Edges,
        ErgmTerm::Gwesp { decay: 0.5 },
        ErgmTerm::NodeMatch {
            name: Some("cluster".into()),
            values: None,
        },
    ];

    let mut exact_opts = ErgmFitOpts::new(terms.clone(), ErgmMethod::Mple);
    exact_opts.neg_sample_ratio = 0;
    let exact_res = g.ergm_fit(&exact_opts).unwrap();
    assert_eq!(exact_res.method_used, "exact_mple");
    assert_eq!(exact_res.evaluated_dyads, (n * (n - 1) / 2) as u64);

    let mut sampled_opts = ErgmFitOpts::new(terms, ErgmMethod::Mple);
    sampled_opts.neg_sample_ratio = 10;
    sampled_opts.bootstrap_reps = 40;
    sampled_opts.seed = 77;
    let sampled_res = g.ergm_fit(&sampled_opts).unwrap();
    assert_eq!(sampled_res.method_used, "sampled_mple");
    assert!(sampled_res.evaluated_dyads < exact_res.evaluated_dyads / 8);

    // Raftery log(N_0 / M_neg) offset guarantees unbiased intercept (`edges`) AND slopes!
    for k in 0..3 {
        let diff = (sampled_res.estimates[k].theta - exact_res.estimates[k].theta).abs();
        assert!(
            diff < 0.09,
            "Sampled MPLE term {} ({:.4}) drifted from Exact MPLE ({:.4}) by {:.4}",
            exact_res.estimates[k].name,
            sampled_res.estimates[k].theta,
            exact_res.estimates[k].theta,
            diff
        );
        assert!(sampled_res.estimates[k].std_error > 0.0);
    }
}
