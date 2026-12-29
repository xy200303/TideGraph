//! Numerical accuracy norms, CSR dumps, ERGM brute-force oracles, and precision-tier census.

use serde::Serialize;
use tidegraph::{AnalyticsOp, CsrGraph, ErgmTerm, KernelOp, OpPrecision};

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x as f64) - (y as f64)).abs())
        .fold(0.0_f64, f64::max)
}

pub fn all_finite(xs: &[f32]) -> bool {
    xs.iter().all(|v| v.is_finite())
}

#[derive(Serialize)]
pub struct CsrDump {
    pub num_nodes: usize,
    pub directed: bool,
    pub indptr: Vec<i64>,
    pub indices: Vec<u32>,
    pub weights: Vec<f32>,
}

impl CsrDump {
    pub fn from_csr(csr: &CsrGraph) -> Self {
        Self {
            num_nodes: csr.num_nodes,
            directed: csr.directed,
            indptr: csr.indptr.clone(),
            indices: csr.indices.clone(),
            weights: csr.weights.clone(),
        }
    }
}

/// Independent brute-force sufficient statistics $g(y)$ on an explicit boolean adjacency matrix.
pub fn oracle_sufficient_stats(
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
                for (u, row) in adj.iter().enumerate() {
                    let v0 = if directed { 0 } else { u + 1 };
                    for (v, &linked) in row.iter().enumerate().skip(v0) {
                        if u != v && linked {
                            cnt += 1;
                        }
                    }
                }
                cnt as f64
            }
            ErgmTerm::Mutual => {
                let mut cnt = 0_usize;
                for (u, row) in adj.iter().enumerate() {
                    for (v, &linked) in row.iter().enumerate().skip(u + 1) {
                        if linked && adj[v][u] {
                            cnt += 1;
                        }
                    }
                }
                cnt as f64
            }
            ErgmTerm::TwoStar | ErgmTerm::OutStar2 => {
                let mut sum = 0_usize;
                for (u, row) in adj.iter().enumerate() {
                    let d = (0..n).filter(|&v| v != u && row[v]).count();
                    if d >= 2 {
                        sum += d * (d - 1) / 2;
                    }
                }
                sum as f64
            }
            ErgmTerm::InStar2 => {
                let mut sum = 0_usize;
                for v in 0..n {
                    let d = adj
                        .iter()
                        .enumerate()
                        .filter(|(u, row)| *u != v && row[v])
                        .count();
                    if d >= 2 {
                        sum += d * (d - 1) / 2;
                    }
                }
                sum as f64
            }
            ErgmTerm::TwoPath => {
                let mut cnt = 0_usize;
                for u in 0..n {
                    for (v, row) in adj.iter().enumerate() {
                        if v == u || !adj[u][v] {
                            continue;
                        }
                        for (w, &linked) in row.iter().enumerate() {
                            if w != u && w != v && linked {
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
                            for (w, row) in adj.iter().enumerate() {
                                if w != u && w != v && adj[u][w] && row[v] {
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
                        for (w, row) in adj.iter().enumerate() {
                            if w != u && w != v && adj[v][w] && row[u] {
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
                        .map(|u| psi((0..n).filter(|&v| v != u && adj[u][v]).count()))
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
                for (u, row) in adj.iter().enumerate() {
                    for (v, &linked) in row.iter().enumerate() {
                        if u != v && linked {
                            acc += values[u];
                        }
                    }
                }
                acc
            }
            ErgmTerm::NodeInCov { values, .. } => {
                let mut acc = 0.0_f64;
                for (u, row) in adj.iter().enumerate() {
                    for (v, &linked) in row.iter().enumerate() {
                        if u != v && linked {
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

pub fn oracle_exact_mple(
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
            xs.push(
                g_plus
                    .into_iter()
                    .zip(g_minus)
                    .map(|(a, b)| a - b)
                    .collect(),
            );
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
        if max_step < 1e-13 {
            break;
        }
    }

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

#[derive(Serialize)]
pub struct PrecisionTierCensus {
    pub tier: String,
    pub analytics_count: usize,
    pub kernel_count: usize,
    pub operators: Vec<String>,
}

pub fn collect_precision_census() -> Vec<PrecisionTierCensus> {
    // ------------------------------------------------------------------------
    // 4. Six-Tier `OpPrecision` Census Across All 37 Analytics + 4 Kernel Ops
    // ------------------------------------------------------------------------
    let tiers = [
        OpPrecision::Exact,
        OpPrecision::IterativeConvergent,
        OpPrecision::ExactOrSampled,
        OpPrecision::ApproximationBound,
        OpPrecision::Heuristic,
        OpPrecision::StatisticalEstimator,
    ];
    let kernels = [
        KernelOp::Jaccard,
        KernelOp::MinHash,
        KernelOp::CosineKnn,
        KernelOp::CustomEdgeKernel,
    ];
    let precision_census: Vec<PrecisionTierCensus> = tiers
        .iter()
        .map(|&tier| {
            let mut ops: Vec<String> = Vec::new();
            let mut k_cnt = 0_usize;
            for &kop in &kernels {
                if kop.precision() == tier {
                    k_cnt += 1;
                    ops.push(format!("kernel:{}", kop.as_str()));
                }
            }
            let mut a_cnt = 0_usize;
            for aop in AnalyticsOp::ALL {
                if aop.precision() == tier {
                    a_cnt += 1;
                    ops.push(aop.as_str().to_string());
                }
            }
            PrecisionTierCensus {
                tier: tier.as_str().to_string(),
                analytics_count: a_cnt,
                kernel_count: k_cnt,
                operators: ops,
            }
        })
        .collect();

    precision_census
}
