//! Empirical Accuracy & Large-Scale Throughput Benchmark for TideGraph's Native 64B-CSR
//! Exponential Random Graph Model (`ergm_fit` & `ergm_simulate`) and 6-Tier `OpPrecision` Contract.
//!
//! Writes measured results to `benchmarks/results/latest_ergm_results.json`.
//! Run with:
//!   `cargo run --manifest-path benchmarks/Cargo.toml --release --locked --example ergm_eval`

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::Serialize;
use tidegraph::{
    self as tg, AnalyticsOp, ErgmFitOpts, ErgmMethod, ErgmSimulateOpts, ErgmTerm, Graph, KernelOp,
    OpPrecision,
};

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn next_f64(state: &mut u64) -> f64 {
    ((next_u64(state) >> 11) as f64) / ((1_u64 << 53) as f64)
}

fn median_ms<T>(
    warmup: usize,
    runs: usize,
    mut f: impl FnMut() -> tg::Result<T>,
) -> tg::Result<(T, f64)> {
    if runs == 0 {
        return Err(tg::Error::InvalidArgument(
            "expected at least one measured run".into(),
        ));
    }
    for _ in 0..warmup {
        std::hint::black_box(f()?);
    }
    let mut times = Vec::with_capacity(runs);
    let mut last_out = None;
    for _ in 0..runs {
        let t0 = Instant::now();
        let out = f()?;
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        last_out = Some(out);
    }
    times.sort_by(f64::total_cmp);
    let last = last_out.ok_or_else(|| tg::Error::Internal("no measured output".into()))?;
    Ok((last, times[times.len() / 2]))
}

/// Independent brute-force sufficient statistics $g(y)$ on an explicit boolean adjacency matrix.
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

fn build_clustered_homophily_graph(n: usize, seed: u64) -> tg::Result<(Graph, Vec<f64>, usize)> {
    let groups: Vec<u16> = (0..n).map(|i| (i % 8) as u16).collect();
    let mut rng = seed;
    let cov: Vec<f64> = (0..n)
        .map(|i| ((i % 8) as f64) * 0.25 + (next_f64(&mut rng) - 0.5) * 0.4)
        .collect();

    let mut edges: Vec<(u32, u32, f32, u16, i64)> = Vec::with_capacity(n * 8);
    let mut seen: HashSet<(u32, u32)> = HashSet::with_capacity(n * 8);
    let mut seq = 1_i64;

    for u in 0..n {
        // Local intra-cluster triadic links
        for step in 1..=10 {
            let v = (u + step * 8) % n;
            if u < v && next_f64(&mut rng) < 0.42 && seen.insert((u as u32, v as u32)) {
                edges.push((u as u32, v as u32, 1.0, 1, seq));
                seq += 1;
            }
        }
        // Long-range cross-cluster bridges
        for _ in 0..2 {
            let v = (next_u64(&mut rng) as usize) % n;
            if u != v && next_f64(&mut rng) < 0.35 {
                let pair = if u < v {
                    (u as u32, v as u32)
                } else {
                    (v as u32, u as u32)
                };
                if seen.insert(pair) {
                    edges.push((pair.0, pair.1, 1.0, 1, seq));
                    seq += 1;
                }
            }
        }
    }
    let num_undir_edges = edges.len();
    let g = tg::import_typed_edges(Some(n), &edges, Some(groups), false)?;
    Ok((g, cov, num_undir_edges))
}

#[derive(Serialize)]
struct MpleOracleRow {
    dataset: String,
    num_nodes: usize,
    total_dyads: u64,
    num_terms: usize,
    observed_stat_linf: f64,
    theta_linf: f64,
    se_linf: f64,
    log_pl_abs_err: f64,
    median_ms: f64,
}

#[derive(Serialize)]
struct PartitionOracleSummary {
    num_nodes: usize,
    enumerated_graphs: usize,
    tnt_sim_draws: usize,
    tnt_max_z_error: f64,
    mcmle_theta_linf: f64,
    mcmle_max_abs_t_ratio: f64,
    bridge_log_lik_abs_err: f64,
    exact_log_lik: f64,
    bridge_log_lik: f64,
    mcmle_median_ms: f64,
    sim_per_chain_ms: f64,
    sim_proposals_per_sec: f64,
}

#[derive(Serialize)]
struct ScalingRow {
    num_nodes: usize,
    num_edges: usize,
    total_dyads: u64,
    dense_r_matrix_mb: f64,
    sampled_dyads: u64,
    sampled_workspace_mb: f64,
    sampled_mple_ms: f64,
    exact_mple_ms: Option<f64>,
    speedup_vs_exact: Option<f64>,
    theta_linf_vs_exact: Option<f64>,
}

#[derive(Serialize)]
struct RatioConvergenceRow {
    neg_sample_ratio: usize,
    evaluated_dyads: u64,
    median_ms: f64,
    speedup_vs_exact: f64,
    theta_linf_vs_exact: f64,
}

#[derive(Serialize)]
struct PrecisionTierCensus {
    tier: String,
    analytics_count: usize,
    kernel_count: usize,
    operators: Vec<String>,
}

#[derive(Serialize)]
struct ErgmBenchmarkReport {
    mple_oracle: Vec<MpleOracleRow>,
    partition_1024_oracle: PartitionOracleSummary,
    scaling_4term_curved: Vec<ScalingRow>,
    case_control_ratio_convergence_n2000: Vec<RatioConvergenceRow>,
    precision_census: Vec<PrecisionTierCensus>,
}

fn main() -> tg::Result<()> {
    println!("=== TideGraph Native 64B-CSR ERGM Accuracy & Large-Scale Benchmark ===");

    // ------------------------------------------------------------------------
    // 1. Exact Brute-Force MPLE Oracle Verification (Undirected & Directed)
    // ------------------------------------------------------------------------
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
    let mut adj_flo = vec![vec![false; n_flo]; n_flo];
    let typed_flo: Vec<(u32, u32, f32, u16, i64)> = flo_edges
        .iter()
        .enumerate()
        .map(|(idx, &(u, v))| {
            adj_flo[u as usize][v as usize] = true;
            adj_flo[v as usize][u as usize] = true;
            (u, v, 1.0, 1, (idx + 1) as i64)
        })
        .collect();
    let g_flo = tg::import_typed_edges(Some(n_flo), &typed_flo, Some(flo_factions.clone()), false)?;
    let flo_terms = vec![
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
    let mut flo_opts = ErgmFitOpts::new(flo_terms.clone(), ErgmMethod::Mple);
    flo_opts.neg_sample_ratio = 0;
    flo_opts.tol = 1e-12;
    let (flo_fit, flo_ms) = median_ms(3, 15, || g_flo.ergm_fit(&flo_opts))?;
    let or_obs_flo = oracle_sufficient_stats(n_flo, false, &adj_flo, &flo_terms, &flo_factions);
    let (or_th_flo, or_se_flo, or_lp_flo) =
        oracle_exact_mple(n_flo, false, &adj_flo, &flo_terms, &flo_factions);

    let obs_err_flo = flo_fit
        .estimates
        .iter()
        .zip(or_obs_flo.iter())
        .fold(0.0_f64, |m, (e, &o)| m.max((e.observed_stat - o).abs()));
    let th_err_flo = flo_fit
        .estimates
        .iter()
        .zip(or_th_flo.iter())
        .fold(0.0_f64, |m, (e, &o)| m.max((e.theta - o).abs()));
    let se_err_flo = flo_fit
        .estimates
        .iter()
        .zip(or_se_flo.iter())
        .fold(0.0_f64, |m, (e, &o)| m.max((e.std_error - o).abs()));

    // Directed 18-node network with 7 structural & covariate terms
    let n_dir = 18_usize;
    let mut rng_d = 0xD1E4_2026_u64;
    let dir_types: Vec<u16> = (0..n_dir).map(|i| (i % 3) as u16).collect();
    let send_cov: Vec<f64> = (0..n_dir).map(|i| (i as f64) * 0.11 - 0.9).collect();
    let recv_cov: Vec<f64> = (0..n_dir)
        .map(|i| ((i * 5 % 13) as f64) * 0.14 - 0.7)
        .collect();
    let mut adj_dir = vec![vec![false; n_dir]; n_dir];
    let mut typed_dir = Vec::new();
    for u in 0..n_dir {
        for v in 0..n_dir {
            if u == v {
                continue;
            }
            let p = if dir_types[u] == dir_types[v] {
                0.34
            } else {
                0.14
            };
            if next_f64(&mut rng_d) < p {
                adj_dir[u][v] = true;
                typed_dir.push((
                    u as u32,
                    v as u32,
                    1.0_f32,
                    1_u16,
                    typed_dir.len() as i64 + 1,
                ));
            }
        }
    }
    let g_dir = tg::import_typed_edges(Some(n_dir), &typed_dir, Some(dir_types.clone()), true)?;
    let dir_terms = vec![
        ErgmTerm::Edges,
        ErgmTerm::Mutual,
        ErgmTerm::TwoPath,
        ErgmTerm::CyclicTriads,
        ErgmTerm::Gwesp { decay: 0.50 },
        ErgmTerm::NodeOutCov {
            name: Some("send".into()),
            values: send_cov,
        },
        ErgmTerm::NodeInCov {
            name: Some("recv".into()),
            values: recv_cov,
        },
    ];
    let mut dir_opts = ErgmFitOpts::new(dir_terms.clone(), ErgmMethod::Mple);
    dir_opts.neg_sample_ratio = 0;
    dir_opts.tol = 1e-12;
    let (dir_fit, dir_ms) = median_ms(3, 15, || g_dir.ergm_fit(&dir_opts))?;
    let or_obs_dir = oracle_sufficient_stats(n_dir, true, &adj_dir, &dir_terms, &dir_types);
    let (or_th_dir, or_se_dir, or_lp_dir) =
        oracle_exact_mple(n_dir, true, &adj_dir, &dir_terms, &dir_types);

    let obs_err_dir = dir_fit
        .estimates
        .iter()
        .zip(or_obs_dir.iter())
        .fold(0.0_f64, |m, (e, &o)| m.max((e.observed_stat - o).abs()));
    let th_err_dir = dir_fit
        .estimates
        .iter()
        .zip(or_th_dir.iter())
        .fold(0.0_f64, |m, (e, &o)| m.max((e.theta - o).abs()));
    let se_err_dir = dir_fit
        .estimates
        .iter()
        .zip(or_se_dir.iter())
        .fold(0.0_f64, |m, (e, &o)| m.max((e.std_error - o).abs()));

    let mple_oracle = vec![
        MpleOracleRow {
            dataset: "Florentine Families (N=16, 5-term Curved Undirected)".into(),
            num_nodes: n_flo,
            total_dyads: 120,
            num_terms: flo_terms.len(),
            observed_stat_linf: obs_err_flo,
            theta_linf: th_err_flo,
            se_linf: se_err_flo,
            log_pl_abs_err: (flo_fit.log_likelihood - or_lp_flo).abs(),
            median_ms: flo_ms,
        },
        MpleOracleRow {
            dataset: "Directed Multi-Motif (N=18, 7-term OTP-GWESP/Cyclic)".into(),
            num_nodes: n_dir,
            total_dyads: (n_dir * (n_dir - 1)) as u64,
            num_terms: dir_terms.len(),
            observed_stat_linf: obs_err_dir,
            theta_linf: th_err_dir,
            se_linf: se_err_dir,
            log_pl_abs_err: (dir_fit.log_likelihood - or_lp_dir).abs(),
            median_ms: dir_ms,
        },
    ];
    println!(
        "[1] Exact MPLE Oracle: Florentine theta L_inf={:.2e} ({:.3} ms), Directed theta L_inf={:.2e} ({:.3} ms)",
        th_err_flo, flo_ms, th_err_dir, dir_ms
    );

    // ------------------------------------------------------------------------
    // 2. Exact 2^10 = 1,024-Graph Partition Function Oracle (N = 5)
    // ------------------------------------------------------------------------
    let n5 = 5_usize;
    let nt5: Vec<u16> = vec![0, 0, 1, 1, 1];
    let dyads5 = [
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
    let terms5 = vec![
        ErgmTerm::Edges,
        ErgmTerm::Gwesp { decay: 0.5 },
        ErgmTerm::NodeMatch {
            name: None,
            values: None,
        },
    ];
    let mut all_stats5: Vec<[f64; 3]> = Vec::with_capacity(1024);
    for mask in 0_u32..1024 {
        let mut adj = vec![vec![false; n5]; n5];
        for (bit, &(u, v)) in dyads5.iter().enumerate() {
            if (mask & (1 << bit)) != 0 {
                adj[u][v] = true;
                adj[v][u] = true;
            }
        }
        let st = oracle_sufficient_stats(n5, false, &adj, &terms5, &nt5);
        all_stats5.push([st[0], st[1], st[2]]);
    }
    let exact_moments = |th: &[f64; 3]| -> (f64, [f64; 3], [[f64; 3]; 3]) {
        let mut max_lp = f64::NEG_INFINITY;
        let mut lps = [0.0_f64; 1024];
        for (m, g) in all_stats5.iter().enumerate() {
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
                mean[k] += probs[m] * all_stats5[m][k];
            }
        }
        let mut cov = [[0.0_f64; 3]; 3];
        for m in 0..1024 {
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] +=
                        probs[m] * (all_stats5[m][r] - mean[r]) * (all_stats5[m][c] - mean[c]);
                }
            }
        }
        (log_kappa, mean, cov)
    };

    let true_th5 = [-0.75_f64, 0.42, 0.68];
    let (_, ex_mean5, ex_cov5) = exact_moments(&true_th5);
    let obs5_edges = [
        (2_u32, 3_u32, 1.0_f32, 1_u16, 1_i64),
        (3, 4, 1.0, 1, 2),
        (2, 4, 1.0, 1, 3),
        (0, 2, 1.0, 1, 4),
        (1, 3, 1.0, 1, 5),
    ];
    let g_obs5 = tg::import_typed_edges(Some(n5), &obs5_edges, Some(nt5.clone()), false)?;

    let tnt_draws = 3_200_usize;
    let mut emp_mean5 = [0.0_f64; 3];
    for s in 0..tnt_draws {
        let mut sopts = ErgmSimulateOpts::new(terms5.clone(), true_th5.to_vec());
        sopts.burn_in = 1_200;
        sopts.seed = 20_000 + s as u64;
        let sg = g_obs5.ergm_simulate(&sopts)?;
        let csr = sg.as_csr()?;
        let mut adj = vec![vec![false; n5]; n5];
        for (u, row) in adj.iter_mut().enumerate() {
            for pos in (csr.indptr[u] as usize)..(csr.indptr[u + 1] as usize) {
                row[csr.indices[pos] as usize] = true;
            }
        }
        let st = oracle_sufficient_stats(n5, false, &adj, &terms5, &nt5);
        for k in 0..3 {
            emp_mean5[k] += st[k] / (tnt_draws as f64);
        }
    }
    let max_z5 = (0..3).fold(0.0_f64, |m, k| {
        let se = (ex_cov5[k][k] / (tnt_draws as f64)).sqrt();
        m.max((emp_mean5[k] - ex_mean5[k]).abs() / se)
    });

    // Exact analytical MLE on `g_obs5`
    let mut obs_adj5 = vec![vec![false; n5]; n5];
    for &(u, v, _, _, _) in &obs5_edges {
        obs_adj5[u as usize][v as usize] = true;
        obs_adj5[v as usize][u as usize] = true;
    }
    let obs_vec5 = oracle_sufficient_stats(n5, false, &obs_adj5, &terms5, &nt5);
    let mut exact_mle5 = [0.0_f64; 3];
    for _ in 0..60 {
        let (_, mean, cov) = exact_moments(&exact_mle5);
        let grad = [
            obs_vec5[0] - mean[0],
            obs_vec5[1] - mean[1],
            obs_vec5[2] - mean[2],
        ];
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
            for entry in &mut aug[col][col..] {
                *entry /= d;
            }
            let pivot = aug[col];
            for (row, values) in aug.iter_mut().enumerate() {
                if row != col {
                    let f = values[col];
                    for (value, factor) in values[col..].iter_mut().zip(&pivot[col..]) {
                        *value -= f * factor;
                    }
                }
            }
        }
        for r in 0..3 {
            exact_mle5[r] += aug[r][3];
        }
    }
    let (ex_lk5, _, _) = exact_moments(&exact_mle5);
    let ex_ll5 =
        exact_mle5[0] * obs_vec5[0] + exact_mle5[1] * obs_vec5[1] + exact_mle5[2] * obs_vec5[2]
            - ex_lk5;

    let mut mcmle_opts = ErgmFitOpts::new(terms5.clone(), ErgmMethod::McmcMle);
    mcmle_opts.mcmc_phases = 7;
    mcmle_opts.mcmc_burn_in = 3_000;
    mcmle_opts.mcmc_samples = 3_200;
    mcmle_opts.mcmc_interval = 25;
    mcmle_opts.mcmc_chains = 8;
    mcmle_opts.seed = 2026;
    let (mcmle_fit, mcmle_ms) = median_ms(1, 5, || g_obs5.ergm_fit(&mcmle_opts))?;
    let mcmle_th_err = (0..3).fold(0.0_f64, |m, k| {
        m.max((mcmle_fit.estimates[k].theta - exact_mle5[k]).abs())
    });
    let mcmle_max_tr = mcmle_fit
        .estimates
        .iter()
        .fold(0.0_f64, |m, e| m.max(e.mcmc_t_ratio.unwrap_or(0.0).abs()));

    // Measure TNT simulation throughput on N = 1,000 (100,000 proposals)
    let (g1k_sim_base, cov1k_sim, _) = build_clustered_homophily_graph(1_000, 0x51A0_1000)?;
    let sim1k_terms = vec![
        ErgmTerm::Edges,
        ErgmTerm::Gwesp { decay: 0.5 },
        ErgmTerm::NodeMatch {
            name: None,
            values: None,
        },
        ErgmTerm::AbsDiff {
            name: Some("x".into()),
            values: cov1k_sim,
        },
    ];
    let mut sim1k_opts = ErgmSimulateOpts::new(sim1k_terms, vec![-5.2, 0.55, 1.10, -0.35]);
    sim1k_opts.burn_in = 100_000;
    sim1k_opts.start_from_observed = true;
    let (_, sim1k_ms) = median_ms(1, 5, || g1k_sim_base.ergm_simulate(&sim1k_opts))?;
    let proposals_per_sec = 100_000.0 / (sim1k_ms / 1000.0);

    let partition_1024_oracle = PartitionOracleSummary {
        num_nodes: n5,
        enumerated_graphs: 1024,
        tnt_sim_draws: tnt_draws,
        tnt_max_z_error: max_z5,
        mcmle_theta_linf: mcmle_th_err,
        mcmle_max_abs_t_ratio: mcmle_max_tr,
        bridge_log_lik_abs_err: (mcmle_fit.log_likelihood - ex_ll5).abs(),
        exact_log_lik: ex_ll5,
        bridge_log_lik: mcmle_fit.log_likelihood,
        mcmle_median_ms: mcmle_ms,
        sim_per_chain_ms: sim1k_ms,
        sim_proposals_per_sec: proposals_per_sec,
    };
    println!(
        "[2] 1024-Graph Partition Oracle: MCMLE theta L_inf={:.4}, max |t_ratio|={:.4}, bridge_err={:.4} ({:.2} ms); N=1K TNT {:.2e} proposals/s",
        mcmle_th_err,
        mcmle_max_tr,
        (mcmle_fit.log_likelihood - ex_ll5).abs(),
        mcmle_ms,
        proposals_per_sec
    );

    // ------------------------------------------------------------------------
    // 3. Large-Scale Scaling (N = 500 up to N = 100,000 / 5 Billion Dyads!)
    // ------------------------------------------------------------------------
    let sizes = [500_usize, 1_000, 2_000, 5_000, 20_000, 50_000, 100_000];
    let mut scaling_rows = Vec::with_capacity(sizes.len());
    let mut ratio_conv_rows = Vec::new();

    for &n in &sizes {
        let (g, cov, num_edges) = build_clustered_homophily_graph(n, 0xE46A_0000 + n as u64)?;
        let terms = vec![
            ErgmTerm::Edges,
            ErgmTerm::Gwesp { decay: 0.5 },
            ErgmTerm::NodeMatch {
                name: Some("cluster".into()),
                values: None,
            },
            ErgmTerm::AbsDiff {
                name: Some("cov".into()),
                values: cov,
            },
        ];
        let total_dyads = (n as u64) * ((n - 1) as u64) / 2;
        // Dense R/GLM design matrix memory: D rows * (4 float64 X + 1 float64 y + 1 float64 weight) = 48 bytes/dyad
        let dense_r_matrix_mb = (total_dyads as f64) * 48.0 / (1024.0 * 1024.0);

        let mut samp_opts = ErgmFitOpts::new(terms.clone(), ErgmMethod::Mple);
        samp_opts.neg_sample_ratio = 5;
        samp_opts.seed = 42;
        let runs = if n >= 50_000 { 3 } else { 5 };
        let (samp_fit, samp_ms) = median_ms(1, runs, || g.ergm_fit(&samp_opts))?;
        let sampled_dyads = samp_fit.evaluated_dyads;
        // Streaming workspace threshold is 2,000,000 rows; cached uses `sampled_dyads * (4*8 + 12)` bytes, streaming uses < 0.05 MB!
        let sampled_workspace_mb = if (sampled_dyads as usize) <= 2_000_000 {
            (sampled_dyads as f64) * 44.0 / (1024.0 * 1024.0)
        } else {
            (sampled_dyads as f64) * 12.0 / (1024.0 * 1024.0)
        };

        let (exact_ms_opt, speedup_opt, th_diff_opt) = if n <= 2_000 {
            let mut ex_opts = ErgmFitOpts::new(terms.clone(), ErgmMethod::Mple);
            ex_opts.neg_sample_ratio = 0;
            let (ex_fit, ex_ms) = median_ms(1, 5, || g.ergm_fit(&ex_opts))?;
            let th_diff = (0..4).fold(0.0_f64, |m, k| {
                m.max((samp_fit.estimates[k].theta - ex_fit.estimates[k].theta).abs())
            });

            if n == 2_000 {
                for &ratio in &[2_usize, 5, 10, 20, 40] {
                    let mut ropts = ErgmFitOpts::new(terms.clone(), ErgmMethod::Mple);
                    ropts.neg_sample_ratio = ratio;
                    ropts.seed = 77;
                    let (rfit, rms) = median_ms(1, 5, || g.ergm_fit(&ropts))?;
                    // Average ||theta_sampled - theta_exact||_inf over 11 independent seeds for smooth E[error]
                    let mut sum_diff = 0.0_f64;
                    for trial in 0_u64..11 {
                        let mut topts = ropts.clone();
                        topts.seed = 1_000 + trial * 97;
                        let tfit = g.ergm_fit(&topts)?;
                        let d = (0..4).fold(0.0_f64, |m, k| {
                            m.max((tfit.estimates[k].theta - ex_fit.estimates[k].theta).abs())
                        });
                        sum_diff += d / 11.0;
                    }
                    ratio_conv_rows.push(RatioConvergenceRow {
                        neg_sample_ratio: ratio,
                        evaluated_dyads: rfit.evaluated_dyads,
                        median_ms: rms,
                        speedup_vs_exact: ex_ms / rms,
                        theta_linf_vs_exact: sum_diff,
                    });
                }
            }

            (Some(ex_ms), Some(ex_ms / samp_ms), Some(th_diff))
        } else {
            (None, None, None)
        };

        println!(
            "[3] Scaling N={:>6} (|E|={:>6}, D={:>10}): sampled_mple={:>7.2} ms (exact={:?} ms, dense_R_RAM={:.1} MB vs TG={:.2} MB)",
            n,
            num_edges,
            total_dyads,
            samp_ms,
            exact_ms_opt,
            dense_r_matrix_mb,
            sampled_workspace_mb
        );

        scaling_rows.push(ScalingRow {
            num_nodes: n,
            num_edges,
            total_dyads,
            dense_r_matrix_mb,
            sampled_dyads,
            sampled_workspace_mb,
            sampled_mple_ms: samp_ms,
            exact_mple_ms: exact_ms_opt,
            speedup_vs_exact: speedup_opt,
            theta_linf_vs_exact: th_diff_opt,
        });
    }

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

    let report = ErgmBenchmarkReport {
        mple_oracle,
        partition_1024_oracle,
        scaling_4term_curved: scaling_rows,
        case_control_ratio_convergence_n2000: ratio_conv_rows,
        precision_census,
    };

    let out_path = Path::new("benchmarks/results/latest_ergm_results.json");
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
    println!("Saved {}", out_path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_or_empty_measurements_cannot_produce_a_report() {
        assert!(median_ms(0, 0, || Ok(1)).is_err());
        let mut calls = 0;
        let result = median_ms(1, 3, || {
            calls += 1;
            if calls == 3 {
                return Err(tg::Error::InvalidArgument("failed run".into()));
            }
            Ok(calls)
        });
        assert!(result.is_err());
        assert_eq!(calls, 3);
    }

    #[test]
    fn explicit_triangle_and_directed_path_counts() {
        let triangle = vec![
            vec![false, true, true],
            vec![true, false, true],
            vec![true, true, false],
        ];
        let terms = [ErgmTerm::Edges, ErgmTerm::TwoStar, ErgmTerm::Triangles];
        assert_eq!(
            oracle_sufficient_stats(3, false, &triangle, &terms, &[0; 3]),
            [3., 3., 1.]
        );
        let directed = vec![
            vec![false, true, false],
            vec![false, false, true],
            vec![false; 3],
        ];
        let terms = [ErgmTerm::Edges, ErgmTerm::Mutual, ErgmTerm::TwoPath];
        assert_eq!(
            oracle_sufficient_stats(3, true, &directed, &terms, &[0; 3]),
            [2., 0., 1.]
        );
    }
}
