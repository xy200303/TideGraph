//! Complete 7-Centrality suite across in-memory parallel CSR (`*_cpu_rayon` / `*_cpu_rustworkx`)
//! and Out-of-Core 2-slot Ping-Pong disk streaming (`*_ooc_stream`):
//! 1. `degree_centrality` (unweighted & weighted strength)
//! 2. `eigenvector_centrality` (lock-free Pull power iteration + L2 normalization)
//! 3. `katz_centrality` (attenuated path power iteration solving DAG zero-indegree collapse)
//! 4. `pagerank` & `ppr` (lock-free Pull CSC + dangling mass teleport)
//! 5. `hits` (Kleinberg alternating Hub & Authority power iteration)
//! 6. `betweenness_centrality` (zero-copy `rustworkx-core` exact Brandes + $K$-pivot parallel sampling)
//! 7. `closeness_centrality` & `harmonic_centrality` (Wasserman-Faust disconnected-safe + $K$-sample)

use std::collections::VecDeque;

use rayon::prelude::*;
pub use tg_backend::{HitsResult, PageRankResult};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

// ============================================================================
// 1. DEGREE CENTRALITY
// ============================================================================

/// Compute normalized out-degree (or weighted strength) centrality (`*_cpu_rayon`).
pub fn compute_degree_centrality_cpu_rayon(graph: &CsrGraph, weighted: bool) -> Vec<f32> {
    let n = graph.num_nodes;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }
    let norm = 1.0 / ((n - 1) as f32);
    if !weighted {
        graph
            .degrees
            .par_iter()
            .map(|&d| (d as f32) * norm)
            .collect()
    } else {
        (0..n)
            .into_par_iter()
            .map(|u| {
                let s = graph.indptr[u] as usize;
                let e = graph.indptr[u + 1] as usize;
                graph.weights[s..e].iter().copied().sum::<f32>() * norm
            })
            .collect()
    }
}

/// Out-of-Core degree centrality reading ONLY lightweight chunk offset headers (`*_ooc_stream`).
pub fn compute_degree_centrality_ooc_stream(catalog: &DiskGraphCatalog) -> Result<Vec<f32>> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![0.0]);
    }
    let degs = catalog.degrees_stream()?;
    let norm = 1.0 / ((n - 1) as f32);
    Ok(degs.into_par_iter().map(|d| (d as f32) * norm).collect())
}

// ============================================================================
// 2. EIGENVECTOR & KATZ CENTRALITY
// ============================================================================

/// Lock-free Pull CSC Eigenvector Centrality (`*_cpu_rayon`) with L2 normalization.
pub fn compute_eigenvector_centrality_cpu_rayon(
    graph: &CsrGraph,
    max_iters: u32,
    tol: f32,
) -> Result<PageRankResult> {
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let csc = graph.incoming_csc();
    let init_val = 1.0 / (n as f32).sqrt();
    let mut cur = vec![init_val; n];
    let mut next = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        next.par_iter_mut().enumerate().for_each(|(v, slot)| {
            let s = csc.indptr[v];
            let e = csc.indptr[v + 1];
            let mut acc = 0.0_f32;
            for pos in s..e {
                let u = csc.srcs[pos] as usize;
                let w = graph.weights[csc.edge_ids[pos]];
                acc += cur[u] * w;
            }
            *slot = acc;
        });

        let norm_sq: f64 = next.par_iter().map(|&x| (x as f64) * (x as f64)).sum();
        if norm_sq <= 1e-24 {
            next.fill(0.0);
            return Ok(PageRankResult {
                scores: next,
                iterations: iter + 1,
                residual_l1: 0.0,
            });
        }
        let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
        residual = next
            .par_iter_mut()
            .zip(cur.par_iter())
            .map(|(nx, &cx)| {
                *nx *= inv_norm;
                (*nx - cx).abs()
            })
            .sum();

        std::mem::swap(&mut cur, &mut next);
        iterations = iter + 1;
        if residual <= tol {
            break;
        }
    }

    Ok(PageRankResult {
        scores: cur,
        iterations,
        residual_l1: residual,
    })
}

/// Out-of-Core streaming Eigenvector Centrality (`*_ooc_stream`).
pub fn compute_eigenvector_centrality_ooc_stream(
    catalog: &DiskGraphCatalog,
    max_iters: u32,
    tol: f32,
) -> Result<PageRankResult> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let init_val = 1.0 / (n as f32).sqrt();
    let mut cur = vec![init_val; n];
    let mut next = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        next.fill(0.0);
        catalog.stream_chunks_ping_pong(|chunk| {
            for local_u in 0..chunk.num_nodes {
                let u = chunk.start_node + local_u;
                let cu = cur[u];
                if cu == 0.0 {
                    continue;
                }
                let s = chunk.indptr[local_u] as usize;
                let e = chunk.indptr[local_u + 1] as usize;
                for pos in s..e {
                    next[chunk.indices[pos] as usize] += cu * chunk.weights[pos];
                }
            }
            Ok(())
        })?;

        let norm_sq: f64 = next.par_iter().map(|&x| (x as f64) * (x as f64)).sum();
        if norm_sq <= 1e-24 {
            next.fill(0.0);
            return Ok(PageRankResult {
                scores: next,
                iterations: iter + 1,
                residual_l1: 0.0,
            });
        }
        let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
        residual = next
            .par_iter_mut()
            .zip(cur.par_iter())
            .map(|(nx, &cx)| {
                *nx *= inv_norm;
                (*nx - cx).abs()
            })
            .sum();

        std::mem::swap(&mut cur, &mut next);
        iterations = iter + 1;
        if residual <= tol {
            break;
        }
    }

    Ok(PageRankResult {
        scores: cur,
        iterations,
        residual_l1: residual,
    })
}

/// Lock-free Pull CSC Katz Centrality ($x^{(t+1)} = \alpha A^T x^{(t)} + \beta$, L2-normalized at convergence).
pub fn compute_katz_centrality_cpu_rayon(
    graph: &CsrGraph,
    alpha: f32,
    beta: f32,
    max_iters: u32,
    tol: f32,
) -> Result<PageRankResult> {
    if alpha <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidArgument(
            "Katz alpha must be > 0 and finite, beta must be finite".into(),
        ));
    }
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let csc = graph.incoming_csc();
    let mut cur = vec![0.0_f32; n];
    let mut next = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        residual = next
            .par_iter_mut()
            .enumerate()
            .map(|(v, slot)| {
                let s = csc.indptr[v];
                let e = csc.indptr[v + 1];
                let mut acc = 0.0_f32;
                for pos in s..e {
                    let u = csc.srcs[pos] as usize;
                    let w = graph.weights[csc.edge_ids[pos]];
                    acc += cur[u] * w;
                }
                let val = alpha * acc + beta;
                let diff = (val - cur[v]).abs();
                *slot = val;
                diff
            })
            .sum();

        std::mem::swap(&mut cur, &mut next);
        iterations = iter + 1;
        if residual <= tol {
            break;
        }
    }

    let norm_sq: f64 = cur.par_iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq > 1e-24 && norm_sq.is_finite() {
        let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
        cur.par_iter_mut().for_each(|x| *x *= inv_norm);
    }

    Ok(PageRankResult {
        scores: cur,
        iterations,
        residual_l1: residual,
    })
}

/// Out-of-Core streaming Katz Centrality (`*_ooc_stream`).
pub fn compute_katz_centrality_ooc_stream(
    catalog: &DiskGraphCatalog,
    alpha: f32,
    beta: f32,
    max_iters: u32,
    tol: f32,
) -> Result<PageRankResult> {
    if alpha <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidArgument(
            "Katz alpha must be > 0 and finite, beta must be finite".into(),
        ));
    }
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let mut cur = vec![0.0_f32; n];
    let mut next = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        next.fill(beta);
        catalog.stream_chunks_ping_pong(|chunk| {
            for local_u in 0..chunk.num_nodes {
                let u = chunk.start_node + local_u;
                let scaled = alpha * cur[u];
                if scaled == 0.0 {
                    continue;
                }
                let s = chunk.indptr[local_u] as usize;
                let e = chunk.indptr[local_u + 1] as usize;
                for pos in s..e {
                    next[chunk.indices[pos] as usize] += scaled * chunk.weights[pos];
                }
            }
            Ok(())
        })?;

        residual = next
            .par_iter()
            .zip(cur.par_iter())
            .map(|(&nx, &cx)| (nx - cx).abs())
            .sum();

        std::mem::swap(&mut cur, &mut next);
        iterations = iter + 1;
        if residual <= tol {
            break;
        }
    }

    let norm_sq: f64 = cur.par_iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq > 1e-24 && norm_sq.is_finite() {
        let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
        cur.par_iter_mut().for_each(|x| *x *= inv_norm);
    }

    Ok(PageRankResult {
        scores: cur,
        iterations,
        residual_l1: residual,
    })
}

// ============================================================================
// 3. PAGERANK & EXPLICIT PERSONALIZED PAGERANK (`pagerank` & `ppr`)
// ============================================================================

/// Parallel lock-free Pull CSC PageRank (`*_cpu_rayon`).
pub fn compute_pagerank_cpu_rayon(
    graph: &CsrGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    compute_random_walk_pull_cpu(graph, None, alpha, max_iters, tol_l1)
}

/// Parallel lock-free Pull CSC Personalized PageRank (`*_cpu_rayon`) over explicit seed set `seeds`.
pub fn compute_ppr_cpu_rayon(
    graph: &CsrGraph,
    seeds: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    if seeds.is_empty() {
        return Err(Error::InvalidArgument("PPR seeds cannot be empty".into()));
    }
    compute_random_walk_pull_cpu(graph, Some(seeds), alpha, max_iters, tol_l1)
}

fn compute_random_walk_pull_cpu(
    graph: &CsrGraph,
    seeds_opt: Option<&[u32]>,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    if !(0.0..1.0).contains(&alpha) {
        return Err(Error::InvalidArgument(format!(
            "alpha {} must lie in [0.0, 1.0)",
            alpha
        )));
    }
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }

    let teleport_vec: Option<Vec<f32>> = match seeds_opt {
        None => None,
        Some(seeds) => {
            let mut tv = vec![0.0_f32; n];
            for &sid in seeds {
                if (sid as usize) >= n {
                    return Err(Error::InvalidArgument(format!(
                        "PPR seed {} >= num_nodes {}",
                        sid, n
                    )));
                }
                tv[sid as usize] += 1.0;
            }
            let sum: f32 = tv.iter().sum();
            for v in &mut tv {
                *v /= sum;
            }
            Some(tv)
        }
    };

    let out_weight_sums: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|u| {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            graph.weights[s..e].iter().copied().sum::<f32>()
        })
        .collect();

    let csc = graph.incoming_csc();
    let csc_norm_w: Vec<f32> = csc
        .srcs
        .par_iter()
        .zip(csc.edge_ids.par_iter())
        .map(|(&u, &eid)| {
            let denom = out_weight_sums[u as usize];
            if denom > 0.0 {
                graph.weights[eid] / denom
            } else {
                0.0
            }
        })
        .collect();

    let inv_n = 1.0 / (n as f32);
    let mut cur_pr = match &teleport_vec {
        Some(tv) => tv.clone(),
        None => vec![inv_n; n],
    };
    let mut next_pr = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        let dangling_sum: f64 = cur_pr
            .par_iter()
            .zip(out_weight_sums.par_iter())
            .map(|(&pr, &w_sum)| if w_sum <= 0.0 { pr as f64 } else { 0.0 })
            .sum();

        let alpha_f64 = alpha as f64;
        let restart_mass = (1.0 - alpha_f64) + alpha_f64 * dangling_sum;

        let res_f64: f64 = next_pr
            .par_iter_mut()
            .enumerate()
            .map(|(v, dst_slot)| {
                let s = csc.indptr[v];
                let e = csc.indptr[v + 1];
                let mut incoming = 0.0_f64;
                for pos in s..e {
                    incoming += (cur_pr[csc.srcs[pos] as usize] as f64) * (csc_norm_w[pos] as f64);
                }
                let base_t = match &teleport_vec {
                    Some(tv) => restart_mass * (tv[v] as f64),
                    None => restart_mass * (inv_n as f64),
                };
                let val = (base_t + alpha_f64 * incoming) as f32;
                let diff = ((val as f64) - (cur_pr[v] as f64)).abs();
                *dst_slot = val;
                diff
            })
            .sum();
        residual = res_f64 as f32;

        std::mem::swap(&mut cur_pr, &mut next_pr);
        iterations = iter + 1;
        if residual <= tol_l1 {
            break;
        }
    }

    Ok(PageRankResult {
        scores: cur_pr,
        iterations,
        residual_l1: residual,
    })
}

/// Out-of-Core 2-slot Ping-Pong streaming PageRank (`*_ooc_stream`).
pub fn compute_pagerank_ooc_stream(
    catalog: &DiskGraphCatalog,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    compute_random_walk_ooc_stream(catalog, None, alpha, max_iters, tol_l1)
}

/// Out-of-Core 2-slot Ping-Pong streaming Personalized PageRank (`*_ooc_stream`).
pub fn compute_ppr_ooc_stream(
    catalog: &DiskGraphCatalog,
    seeds: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    if seeds.is_empty() {
        return Err(Error::InvalidArgument("PPR seeds cannot be empty".into()));
    }
    compute_random_walk_ooc_stream(catalog, Some(seeds), alpha, max_iters, tol_l1)
}

fn compute_random_walk_ooc_stream(
    catalog: &DiskGraphCatalog,
    seeds_opt: Option<&[u32]>,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    if !(0.0..1.0).contains(&alpha) {
        return Err(Error::InvalidArgument(format!(
            "alpha {} must lie in [0.0, 1.0)",
            alpha
        )));
    }
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }

    let teleport_vec: Option<Vec<f32>> = match seeds_opt {
        None => None,
        Some(seeds) => {
            let mut tv = vec![0.0_f32; n];
            for &sid in seeds {
                if (sid as usize) >= n {
                    return Err(Error::InvalidArgument(format!(
                        "PPR seed {} >= num_nodes {}",
                        sid, n
                    )));
                }
                tv[sid as usize] += 1.0;
            }
            let sum: f32 = tv.iter().sum();
            for v in &mut tv {
                *v /= sum;
            }
            Some(tv)
        }
    };

    // Pass 0: compute out_weight_sums in O(N) RAM by streaming chunks once.
    let mut out_weight_sums = vec![0.0_f32; n];
    catalog.stream_chunks_ping_pong(|chunk| {
        for local_u in 0..chunk.num_nodes {
            let s = chunk.indptr[local_u] as usize;
            let e = chunk.indptr[local_u + 1] as usize;
            out_weight_sums[chunk.start_node + local_u] = chunk.weights[s..e].iter().sum();
        }
        Ok(())
    })?;

    let inv_n = 1.0 / (n as f32);
    let mut cur_pr = match &teleport_vec {
        Some(tv) => tv.clone(),
        None => vec![inv_n; n],
    };
    let mut next_pr_f64 = vec![0.0_f64; n];
    let mut next_pr = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;
    let alpha_f64 = alpha as f64;

    for iter in 0..max_iters.max(1) {
        let dangling_sum: f64 = cur_pr
            .par_iter()
            .zip(out_weight_sums.par_iter())
            .map(|(&pr, &w_sum)| if w_sum <= 0.0 { pr as f64 } else { 0.0 })
            .sum();

        let restart_mass = (1.0 - alpha_f64) + alpha_f64 * dangling_sum;
        match &teleport_vec {
            Some(tv) => {
                next_pr_f64
                    .par_iter_mut()
                    .zip(tv.par_iter())
                    .for_each(|(slot, &t)| *slot = restart_mass * (t as f64));
            }
            None => {
                next_pr_f64.fill(restart_mass * (inv_n as f64));
            }
        }

        catalog.stream_chunks_ping_pong(|chunk| {
            for local_u in 0..chunk.num_nodes {
                let u = chunk.start_node + local_u;
                let ow = out_weight_sums[u] as f64;
                if ow <= 0.0 {
                    continue;
                }
                let coeff = alpha_f64 * (cur_pr[u] as f64) / ow;
                if coeff == 0.0 {
                    continue;
                }
                let s = chunk.indptr[local_u] as usize;
                let e = chunk.indptr[local_u + 1] as usize;
                for pos in s..e {
                    next_pr_f64[chunk.indices[pos] as usize] += coeff * (chunk.weights[pos] as f64);
                }
            }
            Ok(())
        })?;

        let res_f64: f64 = next_pr
            .par_iter_mut()
            .zip(next_pr_f64.par_iter())
            .zip(cur_pr.par_iter())
            .map(|((dst, &nx64), &cx)| {
                let nx = nx64 as f32;
                *dst = nx;
                ((nx as f64) - (cx as f64)).abs()
            })
            .sum();
        residual = res_f64 as f32;

        std::mem::swap(&mut cur_pr, &mut next_pr);
        iterations = iter + 1;
        if residual <= tol_l1 {
            break;
        }
    }

    Ok(PageRankResult {
        scores: cur_pr,
        iterations,
        residual_l1: residual,
    })
}

// ============================================================================
// 4. KLEINBERG HITS HUB & AUTHORITY CENTRALITY
// ============================================================================

/// Kleinberg `HITS` alternating Hub & Authority power iteration (`*_cpu_rayon`).
pub fn compute_hits_cpu_rayon(graph: &CsrGraph, max_iters: u32, tol: f32) -> Result<HitsResult> {
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(HitsResult {
            hubs: Vec::new(),
            authorities: Vec::new(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let csc = graph.incoming_csc();
    let init = 1.0 / (n as f32).sqrt();
    let mut hubs = vec![init; n];
    let mut auth = vec![init; n];
    let mut next_hubs = vec![0.0_f32; n];
    let mut next_auth = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        // Authority update: a = A^T * h
        next_auth.par_iter_mut().enumerate().for_each(|(v, slot)| {
            let s = csc.indptr[v];
            let e = csc.indptr[v + 1];
            let mut sum = 0.0_f32;
            for pos in s..e {
                sum += hubs[csc.srcs[pos] as usize] * graph.weights[csc.edge_ids[pos]];
            }
            *slot = sum;
        });
        l2_normalize_inplace(&mut next_auth);

        // Hub update: h = A * a
        next_hubs.par_iter_mut().enumerate().for_each(|(u, slot)| {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            let mut sum = 0.0_f32;
            for pos in s..e {
                sum += next_auth[graph.indices[pos] as usize] * graph.weights[pos];
            }
            *slot = sum;
        });
        l2_normalize_inplace(&mut next_hubs);

        let diff_h: f32 = next_hubs
            .par_iter()
            .zip(hubs.par_iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        let diff_a: f32 = next_auth
            .par_iter()
            .zip(auth.par_iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        residual = diff_h + diff_a;

        std::mem::swap(&mut hubs, &mut next_hubs);
        std::mem::swap(&mut auth, &mut next_auth);
        iterations = iter + 1;
        if residual <= tol {
            break;
        }
    }

    Ok(HitsResult {
        hubs,
        authorities: auth,
        iterations,
        residual_l1: residual,
    })
}

/// Out-of-Core streaming `HITS` Hub & Authority centrality (`*_ooc_stream`).
pub fn compute_hits_ooc_stream(
    catalog: &DiskGraphCatalog,
    max_iters: u32,
    tol: f32,
) -> Result<HitsResult> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(HitsResult {
            hubs: Vec::new(),
            authorities: Vec::new(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let init = 1.0 / (n as f32).sqrt();
    let mut hubs = vec![init; n];
    let mut auth = vec![init; n];
    let mut next_hubs = vec![0.0_f32; n];
    let mut next_auth = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        next_auth.fill(0.0);
        catalog.stream_chunks_ping_pong(|chunk| {
            for local_u in 0..chunk.num_nodes {
                let hu = hubs[chunk.start_node + local_u];
                if hu == 0.0 {
                    continue;
                }
                let s = chunk.indptr[local_u] as usize;
                let e = chunk.indptr[local_u + 1] as usize;
                for pos in s..e {
                    next_auth[chunk.indices[pos] as usize] += hu * chunk.weights[pos];
                }
            }
            Ok(())
        })?;
        l2_normalize_inplace(&mut next_auth);

        next_hubs.fill(0.0);
        catalog.stream_chunks_ping_pong(|chunk| {
            let start = chunk.start_node;
            let end = start + chunk.num_nodes;
            next_hubs[start..end]
                .par_iter_mut()
                .enumerate()
                .for_each(|(local_u, slot)| {
                    let s = chunk.indptr[local_u] as usize;
                    let e = chunk.indptr[local_u + 1] as usize;
                    let mut sum = 0.0_f32;
                    for pos in s..e {
                        sum += next_auth[chunk.indices[pos] as usize] * chunk.weights[pos];
                    }
                    *slot = sum;
                });
            Ok(())
        })?;
        l2_normalize_inplace(&mut next_hubs);

        let diff_h: f32 = next_hubs
            .par_iter()
            .zip(hubs.par_iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        let diff_a: f32 = next_auth
            .par_iter()
            .zip(auth.par_iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        residual = diff_h + diff_a;

        std::mem::swap(&mut hubs, &mut next_hubs);
        std::mem::swap(&mut auth, &mut next_auth);
        iterations = iter + 1;
        if residual <= tol {
            break;
        }
    }

    Ok(HitsResult {
        hubs,
        authorities: auth,
        iterations,
        residual_l1: residual,
    })
}

fn l2_normalize_inplace(v: &mut [f32]) {
    let norm_sq: f64 = v.par_iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq > 1e-24 && norm_sq.is_finite() {
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        v.par_iter_mut().for_each(|x| *x *= inv);
    } else {
        v.fill(0.0);
    }
}

// ============================================================================
// 5. BETWEENNESS, CLOSENESS, AND HARMONIC CENTRALITY
// ============================================================================

/// Select `k` deterministic evenly/hash-spaced pivot vertices in `0..num_nodes`.
pub(crate) fn select_pivot_samples(num_nodes: usize, k_samples: Option<usize>) -> Vec<u32> {
    match k_samples {
        None => (0..num_nodes as u32).collect(),
        Some(k) if k >= num_nodes => (0..num_nodes as u32).collect(),
        Some(0) => Vec::new(),
        Some(k) => {
            let mut pivots = Vec::with_capacity(k);
            // Stride with coprime golden-ratio step for uniform coverage without duplicates.
            let step = (num_nodes as f64) / (k as f64);
            for i in 0..k {
                let idx = ((i as f64 * step).floor() as usize).min(num_nodes - 1);
                pivots.push(idx as u32);
            }
            pivots.sort_unstable();
            pivots.dedup();
            pivots
        }
    }
}

struct BrandesThreadWorkspace {
    stack: Vec<u32>,
    queue: VecDeque<u32>,
    dist: Vec<i32>,
    sigma: Vec<f64>,
    delta: Vec<f64>,
    preds: Vec<Vec<u32>>,
    accum: Vec<f64>,
}

impl BrandesThreadWorkspace {
    fn new(n: usize) -> Self {
        Self {
            stack: Vec::with_capacity(n),
            queue: VecDeque::with_capacity(256.min(n)),
            dist: vec![-1_i32; n],
            sigma: vec![0.0_f64; n],
            delta: vec![0.0_f64; n],
            preds: vec![Vec::new(); n],
            accum: vec![0.0_f64; n],
        }
    }
}

/// Lock-free parallel Brandes Betweenness Centrality (`k_samples = None` for exact full-graph Brandes,
/// `Some(K)` for parallel $K$-pivot approximation).
pub fn compute_betweenness_centrality_cpu(
    graph: &CsrGraph,
    k_samples: Option<usize>,
    normalized: bool,
) -> Result<Vec<f32>> {
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }
    if let Some(0) = k_samples {
        return Err(Error::InvalidArgument(
            "k_samples must be >= 1 when specified".into(),
        ));
    }

    let full_exact = k_samples.is_none() || k_samples.unwrap_or(n) >= n;
    let pivots: Vec<u32> = if full_exact {
        (0..(n as u32)).collect()
    } else {
        select_pivot_samples(n, k_samples)
    };

    // Lock-free parallel Brandes (2001) reusing one preallocated flat workspace per Rayon worker thread
    // and resetting only visited vertices in O(|V_reached|) per source:
    let total = pivots
        .par_iter()
        .fold(
            || BrandesThreadWorkspace::new(n),
            |mut ws, &src_u32| {
                let s = src_u32 as usize;
                ws.sigma[s] = 1.0;
                ws.dist[s] = 0;
                ws.queue.push_back(src_u32);

                while let Some(v_u32) = ws.queue.pop_front() {
                    ws.stack.push(v_u32);
                    let v = v_u32 as usize;
                    let dv = ws.dist[v];
                    let rs = graph.indptr[v] as usize;
                    let re = graph.indptr[v + 1] as usize;
                    for &w_u32 in &graph.indices[rs..re] {
                        let w = w_u32 as usize;
                        if ws.dist[w] < 0 {
                            ws.dist[w] = dv + 1;
                            ws.queue.push_back(w_u32);
                        }
                        if ws.dist[w] == dv + 1 {
                            ws.sigma[w] += ws.sigma[v];
                            ws.preds[w].push(v_u32);
                        }
                    }
                }

                while let Some(w_u32) = ws.stack.pop() {
                    let w = w_u32 as usize;
                    let sw = ws.sigma[w];
                    let dw = ws.delta[w];
                    if sw > 0.0 {
                        for &v_u32 in &ws.preds[w] {
                            let v = v_u32 as usize;
                            ws.delta[v] += (ws.sigma[v] / sw) * (1.0 + dw);
                        }
                    }
                    if w != s {
                        ws.accum[w] += dw;
                    }
                    ws.preds[w].clear();
                    ws.dist[w] = -1;
                    ws.sigma[w] = 0.0;
                    ws.delta[w] = 0.0;
                }
                ws
            },
        )
        .map(|ws| ws.accum)
        .reduce(
            || vec![0.0_f64; n],
            |mut a, b| {
                for (slot, &val) in a.iter_mut().zip(b.iter()) {
                    *slot += val;
                }
                a
            },
        );

    let sample_scale = (n as f64) / (pivots.len() as f64);
    let mut scale = sample_scale;
    if !graph.directed {
        scale *= 0.5;
    }
    if normalized && n > 2 {
        let denom = if graph.directed {
            ((n - 1) * (n - 2)) as f64
        } else {
            ((n - 1) * (n - 2)) as f64 * 0.5
        };
        scale /= denom;
    }

    Ok(total.into_iter().map(|x| (x * scale) as f32).collect())
}

/// Wasserman-Faust disconnected-safe Closeness Centrality (`harmonic == false`)
/// and Harmonic Centrality (`harmonic == true`: $\frac{1}{N-1} \sum_{v \neq u} \frac{1}{d(u, v)}$).
pub fn compute_closeness_or_harmonic_cpu(
    graph: &CsrGraph,
    k_samples: Option<usize>,
    harmonic: bool,
) -> Result<Vec<f32>> {
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![0.0]);
    }
    if let Some(0) = k_samples {
        return Err(Error::InvalidArgument(
            "k_samples must be >= 1 when specified".into(),
        ));
    }

    if k_samples.is_none() || k_samples.unwrap_or(n) >= n {
        let mut scores = vec![0.0_f32; n];
        scores.par_iter_mut().enumerate().for_each_init(
            || (vec![-1_i32; n], Vec::with_capacity(n)),
            |(dist, bfs_q), (u, out_slot)| {
                bfs_q.clear();
                dist[u] = 0;
                bfs_q.push(u as u32);
                let mut head = 0_usize;
                let mut reached = 0_usize;
                let mut sum_dist = 0_u64;
                let mut sum_inv = 0.0_f64;

                while head < bfs_q.len() {
                    let cur = bfs_q[head] as usize;
                    head += 1;
                    let d = dist[cur];
                    if cur != u {
                        reached += 1;
                        sum_dist += d as u64;
                        sum_inv += 1.0 / (d as f64);
                    }
                    let s = graph.indptr[cur] as usize;
                    let e = graph.indptr[cur + 1] as usize;
                    for &nbr in &graph.indices[s..e] {
                        let nb = nbr as usize;
                        if dist[nb] < 0 {
                            dist[nb] = d + 1;
                            bfs_q.push(nbr);
                        }
                    }
                }

                for &visited in bfs_q.iter() {
                    dist[visited as usize] = -1;
                }

                *out_slot = if harmonic {
                    (sum_inv / ((n - 1) as f64)) as f32
                } else if sum_dist > 0 && reached > 0 {
                    let r = reached as f64;
                    ((r / ((n - 1) as f64)) * (r / (sum_dist as f64))) as f32
                } else {
                    0.0
                };
            },
        );
        return Ok(scores);
    }

    // K-sample approximation: run K reverse BFS searches from sampled target pivots so we estimate
    // every vertex u's outgoing distance distribution in O(K * |E|)!
    let rev = if graph.directed {
        graph.transpose()?
    } else {
        graph.clone()
    };
    let pivots = select_pivot_samples(n, k_samples);
    let k_len = pivots.len() as f64;

    let per_pivot_dists: Vec<Vec<i32>> = pivots
        .par_iter()
        .map(|&p| {
            let mut dist = vec![-1_i32; n];
            let mut q = VecDeque::with_capacity(128);
            dist[p as usize] = 0;
            q.push_back(p);
            while let Some(cur_u32) = q.pop_front() {
                let cur = cur_u32 as usize;
                let d = dist[cur];
                let s = rev.indptr[cur] as usize;
                let e = rev.indptr[cur + 1] as usize;
                for &nbr in &rev.indices[s..e] {
                    let nb = nbr as usize;
                    if dist[nb] < 0 {
                        dist[nb] = d + 1;
                        q.push_back(nbr);
                    }
                }
            }
            dist
        })
        .collect();

    let scores: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|u| {
            let mut reached = 0_usize;
            let mut sum_d = 0_u64;
            let mut sum_inv = 0.0_f64;
            for d_vec in &per_pivot_dists {
                let d = d_vec[u];
                if d > 0 {
                    reached += 1;
                    sum_d += d as u64;
                    sum_inv += 1.0 / (d as f64);
                }
            }
            if harmonic {
                (sum_inv / k_len) as f32
            } else if sum_d > 0 && reached > 0 {
                let r = reached as f64;
                ((r / k_len) * (r / (sum_d as f64))) as f32
            } else {
                0.0
            }
        })
        .collect();

    Ok(scores)
}
