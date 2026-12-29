//! Brute-force dense-matrix sufficient-statistics and exact logistic MPLE oracles.
#![allow(unused_imports)]

use std::collections::HashSet;

use tidegraph::{
    self as tg, AnalyticsOp, Engine, ErgmFitOpts, ErgmGofOpts, ErgmMethod, ErgmSimulateOpts,
    ErgmTerm, Graph, KernelOp, OpPrecision,
};

/// Reference brute-force sufficient statistics $g(y)$ on an explicit boolean adjacency matrix
/// (`adj[u][v]`, no self-loops). Independently written from definition equations without sharing
/// any CSR or LUT logic with `tg-analytics-cpu`.
pub(super) fn oracle_sufficient_stats(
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
pub(super) fn oracle_exact_mple(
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

pub(super) fn graph_and_adj_from_edges(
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
