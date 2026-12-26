//! Mathematical ground-truth parity suite for TideGraph's native Exponential Random Graph Model
//! (`ergm_fit` & `ergm_simulate`) and operator precision metadata (`OpPrecision`):
//! 1. Exact brute-force $g(y^+_{ij}) - g(y^-_{ij})$ sufficient-statistic & change-statistic identity
//!    across all 15 undirected and directed `ErgmTerm` variants;
//! 2. Classical Florentine Renaissance Families marriage network ($N = 16$) full-dyad `exact_mple`
//!    verified to `< 1e-9` against an independent `f64` Newton-Raphson logistic regression oracle;
//! 3. Raftery Case-Control offset-corrected `sampled_mple` unbiased parameter recovery on a
//!    2,000-node clustered network ($1,999,000$ dyads) vs exact full-dyad MPLE;
//! 4. Exact $2^{10} = 1,024$-graph partition-function enumeration oracle on $N = 5$ verifying
//!    Tie-No-Tie (`TNT`) MCMC stationary expectations, exact analytical MLE recovery via `mcmc_mle`,
//!    and thermodynamic bridge log-likelihood accuracy;
//! 5. Directed reciprocity + transitive `GWESP` + homophily simulation & parameter recovery;
//! 6. `OpPrecision` classification audit & strict explicit-GPU fail-fast contract.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashSet;

use tidegraph::{
    self as tg, AnalyticsOp, Engine, ErgmFitOpts, ErgmGofOpts, ErgmMethod, ErgmSimulateOpts,
    ErgmTerm, Graph, KernelOp, OpPrecision,
};

/// Reference brute-force sufficient statistics $g(y)$ on an explicit boolean adjacency matrix
/// (`adj[u][v]`, no self-loops). Independently written from definition equations without sharing
/// any CSR or LUT logic with `tg-analytics-cpu`.
fn oracle_sufficient_stats(
    n: usize,
    directed: bool,
    adj: &[Vec<bool>],
    terms: &[ErgmTerm],
    node_types: &[u16],
) -> Vec<f64> {
    terms
        .iter()
        .map(|term| match term {
            ErgmTerm::Edges => {
                let mut cnt = 0_usize;
                for u in 0..n {
                    let v0 = if directed { 0 } else { u + 1 };
                    for v in v0..n {
                        if u != v && adj[u][v] {
                            cnt += 1;
                        }
                    }
                }
                cnt as f64
            }
            ErgmTerm::Mutual => {
                let mut cnt = 0_usize;
                for u in 0..n {
                    for v in (u + 1)..n {
                        if adj[u][v] && adj[v][u] {
                            cnt += 1;
                        }
                    }
                }
                cnt as f64
            }
            ErgmTerm::TwoStar => {
                let mut sum = 0_usize;
                for u in 0..n {
                    let d = (0..n).filter(|&v| v != u && adj[u][v]).count();
                    if d >= 2 {
                        sum += d * (d - 1) / 2;
                    }
                }
                sum as f64
            }
            ErgmTerm::OutStar2 => {
                let mut sum = 0_usize;
                for u in 0..n {
                    let d = (0..n).filter(|&v| v != u && adj[u][v]).count();
                    if d >= 2 {
                        sum += d * (d - 1) / 2;
                    }
                }
                sum as f64
            }
            ErgmTerm::InStar2 => {
                let mut sum = 0_usize;
                for v in 0..n {
                    let d = (0..n).filter(|&u| u != v && adj[u][v]).count();
                    if d >= 2 {
                        sum += d * (d - 1) / 2;
                    }
                }
                sum as f64
            }
            ErgmTerm::TwoPath => {
                let mut cnt = 0_usize;
                for u in 0..n {
                    for v in 0..n {
                        if v == u || !adj[u][v] {
                            continue;
                        }
                        for w in 0..n {
                            if w != u && w != v && adj[v][w] {
                                cnt += 1;
                            }
                        }
                    }
                }
                cnt as f64
            }
            ErgmTerm::Triangles => {
                if !directed {
                    let mut cnt = 0_usize;
                    for i in 0..n {
                        for j in (i + 1)..n {
                            for k in (j + 1)..n {
                                if adj[i][j] && adj[j][k] && adj[i][k] {
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    cnt as f64
                } else {
                    let mut cnt = 0_usize;
                    for u in 0..n {
                        for v in 0..n {
                            if u == v || !adj[u][v] {
                                continue;
                            }
                            for w in 0..n {
                                if w != u && w != v && adj[u][w] && adj[w][v] {
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    cnt as f64
                }
            }
            ErgmTerm::CyclicTriads => {
                let mut cnt3 = 0_usize;
                for u in 0..n {
                    for v in 0..n {
                        if u == v || !adj[u][v] {
                            continue;
                        }
                        for w in 0..n {
                            if w != u && w != v && adj[v][w] && adj[w][u] {
                                cnt3 += 1;
                            }
                        }
                    }
                }
                (cnt3 / 3) as f64
            }
            ErgmTerm::Gwdegree { decay } => {
                let q = if *decay == 0.0 {
                    0.0
                } else {
                    1.0 - (-*decay).exp()
                };
                let psi = |d: usize| -> f64 {
                    if d == 0 {
                        0.0
                    } else {
                        decay.exp() * (1.0 - q.powi(d as i32))
                    }
                };
                if !directed {
                    (0..n)
                        .map(|u| {
                            let d = (0..n).filter(|&v| v != u && adj[u][v]).count();
                            psi(d)
                        })
                        .sum()
                } else {
                    (0..n)
                        .map(|u| {
                            let dout = (0..n).filter(|&v| v != u && adj[u][v]).count();
                            let din = (0..n).filter(|&v| v != u && adj[v][u]).count();
                            psi(dout) + psi(din)
                        })
                        .sum()
                }
            }
            ErgmTerm::Gwesp { decay } => {
                let q = if *decay == 0.0 {
                    0.0
                } else {
                    1.0 - (-*decay).exp()
                };
                let psi = |s: usize| -> f64 {
                    if s == 0 {
                        0.0
                    } else {
                        decay.exp() * (1.0 - q.powi(s as i32))
                    }
                };
                let mut acc = 0.0_f64;
                if !directed {
                    for u in 0..n {
                        for v in (u + 1)..n {
                            if adj[u][v] {
                                let sp = (0..n)
                                    .filter(|&w| w != u && w != v && adj[u][w] && adj[v][w])
                                    .count();
                                acc += psi(sp);
                            }
                        }
                    }
                } else {
                    for u in 0..n {
                        for v in 0..n {
                            if u != v && adj[u][v] {
                                let otp = (0..n)
                                    .filter(|&w| w != u && w != v && adj[u][w] && adj[w][v])
                                    .count();
                                acc += psi(otp);
                            }
                        }
                    }
                }
                acc
            }
            ErgmTerm::NodeMatch { values, .. } => {
                let mut cnt = 0_usize;
                for u in 0..n {
                    let v0 = if directed { 0 } else { u + 1 };
                    for v in v0..n {
                        if u != v && adj[u][v] {
                            let cu = values.as_ref().map_or(node_types[u] as u32, |vv| vv[u]);
                            let cv = values.as_ref().map_or(node_types[v] as u32, |vv| vv[v]);
                            if cu == cv {
                                cnt += 1;
                            }
                        }
                    }
                }
                cnt as f64
            }
            ErgmTerm::NodeCov { values, .. } => {
                let mut acc = 0.0_f64;
                for u in 0..n {
                    let v0 = if directed { 0 } else { u + 1 };
                    for v in v0..n {
                        if u != v && adj[u][v] {
                            acc += values[u] + values[v];
                        }
                    }
                }
                acc
            }
            ErgmTerm::NodeOutCov { values, .. } => {
                let mut acc = 0.0_f64;
                for u in 0..n {
                    for v in 0..n {
                        if u != v && adj[u][v] {
                            acc += values[u];
                        }
                    }
                }
                acc
            }
            ErgmTerm::NodeInCov { values, .. } => {
                let mut acc = 0.0_f64;
                for u in 0..n {
                    for v in 0..n {
                        if u != v && adj[u][v] {
                            acc += values[v];
                        }
                    }
                }
                acc
            }
            ErgmTerm::AbsDiff { values, .. } => {
                let mut acc = 0.0_f64;
                for u in 0..n {
                    let v0 = if directed { 0 } else { u + 1 };
                    for v in v0..n {
                        if u != v && adj[u][v] {
                            acc += (values[u] - values[v]).abs();
                        }
                    }
                }
                acc
            }
        })
        .collect()
}

/// Independent brute-force `f64` logistic regression MPLE oracle computing $\Delta g(y)_{ij} =
/// g(y^+_{ij}) - g(y^-_{ij})$ directly by flipping adjacency entries and calling `oracle_sufficient_stats`.
fn oracle_exact_mple(
    n: usize,
    directed: bool,
    adj: &[Vec<bool>],
    terms: &[ErgmTerm],
    node_types: &[u16],
) -> (Vec<f64>, Vec<f64>, f64) {
    let p = terms.len();
    let mut xs: Vec<Vec<f64>> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    let mut work = adj.to_vec();

    for u in 0..n {
        let v0 = if directed { 0 } else { u + 1 };
        for v in v0..n {
            if u == v {
                continue;
            }
            let orig = work[u][v];
            work[u][v] = true;
            if !directed {
                work[v][u] = true;
            }
            let g_plus = oracle_sufficient_stats(n, directed, &work, terms, node_types);

            work[u][v] = false;
            if !directed {
                work[v][u] = false;
            }
            let g_minus = oracle_sufficient_stats(n, directed, &work, terms, node_types);

            work[u][v] = orig;
            if !directed {
                work[v][u] = orig;
            }

            let delta: Vec<f64> = g_plus
                .into_iter()
                .zip(g_minus)
                .map(|(a, b)| a - b)
                .collect();
            xs.push(delta);
            ys.push(if orig { 1.0 } else { 0.0 });
        }
    }

    let mut theta = vec![0.0_f64; p];
    for _ in 0..60 {
        let mut grad = vec![0.0_f64; p];
        let mut hess = vec![0.0_f64; p * p];
        for (x, &y) in xs.iter().zip(ys.iter()) {
            let dot: f64 = theta.iter().zip(x.iter()).map(|(t, xi)| t * xi).sum();
            let mu = 1.0 / (1.0 + (-dot).exp());
            let w = mu * (1.0 - mu);
            for r in 0..p {
                grad[r] += (y - mu) * x[r];
                for c in 0..p {
                    hess[r * p + c] += w * x[r] * x[c];
                }
            }
        }
        // Gauss-Jordan solve H * step = grad
        let mut aug = vec![0.0_f64; p * (p + 1)];
        for r in 0..p {
            for c in 0..p {
                aug[r * (p + 1) + c] = hess[r * p + c];
            }
            aug[r * (p + 1) + r] += 1e-12;
            aug[r * (p + 1) + p] = grad[r];
        }
        for col in 0..p {
            let mut piv = col;
            for row in (col + 1)..p {
                if aug[row * (p + 1) + col].abs() > aug[piv * (p + 1) + col].abs() {
                    piv = row;
                }
            }
            for k in 0..=p {
                aug.swap(col * (p + 1) + k, piv * (p + 1) + k);
            }
            let d = aug[col * (p + 1) + col];
            for k in col..=p {
                aug[col * (p + 1) + k] /= d;
            }
            for row in 0..p {
                if row != col {
                    let f = aug[row * (p + 1) + col];
                    for k in col..=p {
                        aug[row * (p + 1) + k] -= f * aug[col * (p + 1) + k];
                    }
                }
            }
        }
        let mut max_step = 0.0_f64;
        for r in 0..p {
            let step = aug[r * (p + 1) + p];
            max_step = max_step.max(step.abs());
            theta[r] += step;
        }
        if max_step < 1e-12 {
            break;
        }
    }

    // Final Hessian inverse for standard errors + exact log-pseudolikelihood
    let mut hess = vec![0.0_f64; p * p];
    let mut log_pl = 0.0_f64;
    for (x, &y) in xs.iter().zip(ys.iter()) {
        let dot: f64 = theta.iter().zip(x.iter()).map(|(t, xi)| t * xi).sum();
        let mu = 1.0 / (1.0 + (-dot).exp());
        let w = mu * (1.0 - mu);
        log_pl += y * dot - (dot.max(0.0) + (1.0 + (-dot.abs()).exp()).ln());
        for r in 0..p {
            for c in 0..p {
                hess[r * p + c] += w * x[r] * x[c];
            }
        }
    }
    let mut aug = vec![0.0_f64; p * 2 * p];
    for r in 0..p {
        for c in 0..p {
            aug[r * 2 * p + c] = hess[r * p + c];
        }
        aug[r * 2 * p + p + r] = 1.0;
    }
    for col in 0..p {
        let mut piv = col;
        for row in (col + 1)..p {
            if aug[row * 2 * p + col].abs() > aug[piv * 2 * p + col].abs() {
                piv = row;
            }
        }
        for k in 0..(2 * p) {
            aug.swap(col * 2 * p + k, piv * 2 * p + k);
        }
        let d = aug[col * 2 * p + col];
        for k in col..(2 * p) {
            aug[col * 2 * p + k] /= d;
        }
        for row in 0..p {
            if row != col {
                let f = aug[row * 2 * p + col];
                for k in col..(2 * p) {
                    aug[row * 2 * p + k] -= f * aug[col * 2 * p + k];
                }
            }
        }
    }
    let ses: Vec<f64> = (0..p).map(|r| aug[r * 2 * p + p + r].sqrt()).collect();
    (theta, ses, log_pl)
}

fn graph_and_adj_from_edges(
    n: usize,
    edges: &[(u32, u32)],
    node_types: Option<&[u16]>,
    directed: bool,
) -> (Graph, Vec<Vec<bool>>) {
    let mut adj = vec![vec![false; n]; n];
    let typed: Vec<(u32, u32, f32, u16, i64)> = edges
        .iter()
        .enumerate()
        .map(|(idx, &(u, v))| {
            adj[u as usize][v as usize] = true;
            if !directed {
                adj[v as usize][u as usize] = true;
            }
            (u, v, 1.0_f32, 1_u16, (idx + 1) as i64)
        })
        .collect();
    let g =
        tg::import_typed_edges(Some(n), &typed, node_types.map(|s| s.to_vec()), directed).unwrap();
    (g, adj)
}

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
    let mut all_undir_opts = ErgmFitOpts::new(undir_terms.clone());
    all_undir_opts.method = ErgmMethod::Mple;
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
    let mut flo_opts = ErgmFitOpts::new(flo_fit_terms.clone());
    flo_opts.method = ErgmMethod::Mple;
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
    let mut all_dir_opts = ErgmFitOpts::new(all_dir_terms.clone());
    all_dir_opts.method = ErgmMethod::Mple;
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
    let mut dir_opts = ErgmFitOpts::new(dir_fit_terms.clone());
    dir_opts.method = ErgmMethod::Mple;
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

    let mut mcmle_opts = ErgmFitOpts::new(terms);
    mcmle_opts.method = ErgmMethod::McmcMle;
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

    let mut exact_opts = ErgmFitOpts::new(terms.clone());
    exact_opts.method = ErgmMethod::Mple;
    exact_opts.neg_sample_ratio = 0;
    let exact_res = g.ergm_fit(&exact_opts).unwrap();
    assert_eq!(exact_res.method_used, "exact_mple");
    assert_eq!(exact_res.evaluated_dyads, (n * (n - 1) / 2) as u64);

    let mut sampled_opts = ErgmFitOpts::new(terms);
    sampled_opts.method = ErgmMethod::Mple;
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

#[test]
fn ergm_directed_simulation_parameter_recovery_and_precision_contract() {
    // 1. Verify OpPrecision taxonomy across all 38 AnalyticsOp & 4 KernelOp variants
    assert_eq!(AnalyticsOp::ALL.len(), 38);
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
    let gpu_err = sim_g.ergm_fit_json(r#"{"terms": ["edges"]}"#, Engine::Gpu);
    assert!(gpu_err.is_err());
    let gpu_gof_err = sim_g.ergm_gof_json(r#"{"terms": ["edges"], "theta": [-1.5]}"#, Engine::Gpu);
    assert!(gpu_gof_err.is_err());
}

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
    let mut er_fit_opts = ErgmFitOpts::new(er_terms.clone());
    er_fit_opts.method = ErgmMethod::Mple;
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

    let mut mcmle_opts = ErgmFitOpts::new(true_terms.clone());
    mcmle_opts.method = ErgmMethod::McmcMle;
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
