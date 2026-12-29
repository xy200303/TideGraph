//! Degree, betweenness, closeness and harmonic centrality.

use rayon::prelude::*;
use std::collections::VecDeque;
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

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

/// One pass over edge weights. Each row accumulates in CSR order, including self-loops.
pub(crate) fn compute_weighted_degree_centrality_ooc_stream(
    catalog: &DiskGraphCatalog,
) -> Result<Vec<f32>> {
    let n = catalog.num_nodes;
    let mut scores = vec![0.0; n];
    if n > 1 {
        let norm = 1.0 / (n - 1) as f32;
        catalog.stream_chunks_ping_pong(|chunk| {
            for (i, span) in chunk.indptr.windows(2).enumerate() {
                scores[chunk.start_node + i] = chunk.weights[span[0] as usize..span[1] as usize]
                    .iter()
                    .copied()
                    .sum::<f32>()
                    * norm;
            }
            Ok(())
        })?;
    }
    Ok(scores)
}

// ============================================================================
// BETWEENNESS, CLOSENESS, AND HARMONIC CENTRALITY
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
                        }
                    }
                }

                // Successors are final in reverse BFS order. Revisit adjacency
                // instead of reserving O(E) predecessor lists per Rayon worker.
                for &v in ws.stack.iter().rev() {
                    let v = v as usize;
                    let row =
                        &graph.indices[graph.indptr[v] as usize..graph.indptr[v + 1] as usize];
                    let dep = dependency(v, row, &ws.dist, &ws.sigma, &ws.delta);
                    ws.delta[v] = dep;
                    if v != s {
                        ws.accum[v] += dep;
                    }
                }
                for w in ws.stack.drain(..) {
                    let w = w as usize;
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

    Ok(scale_betweenness(
        total,
        pivots.len(),
        graph.directed,
        normalized,
    ))
}

pub(crate) fn dependency(v: usize, row: &[u32], dist: &[i32], sigma: &[f64], delta: &[f64]) -> f64 {
    row.iter()
        .map(|&w| w as usize)
        .filter(|&w| dist[w] == dist[v] + 1 && sigma[w] > 0.0)
        .map(|w| (sigma[v] / sigma[w]) * (1.0 + delta[w]))
        .sum()
}

pub(crate) fn scale_betweenness(
    total: Vec<f64>,
    samples: usize,
    directed: bool,
    normalized: bool,
) -> Vec<f32> {
    let n = total.len();
    let sample_scale = (n as f64) / samples as f64;
    let mut scale = sample_scale;
    if !directed {
        scale *= 0.5;
    }
    if normalized && n > 2 {
        let denom = if directed {
            (n - 1) as f64 * (n - 2) as f64
        } else {
            (n - 1) as f64 * (n - 2) as f64 * 0.5
        };
        scale /= denom;
    }

    total.into_iter().map(|x| (x * scale) as f32).collect()
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Distances {
    reached: u32,
    sum: u64,
    reciprocal: f64,
}

impl Distances {
    pub(crate) fn add(&mut self, d: i32) {
        if d > 0 {
            self.reached += 1;
            self.sum += d as u64;
            self.reciprocal += 1.0 / d as f64;
        }
    }
    pub(crate) fn score(&self, harmonic: bool, count: usize) -> f32 {
        let r = self.reached as f64;
        if harmonic {
            (self.reciprocal / count as f64) as f32
        } else if self.sum > 0 {
            ((r / count as f64) * (r / self.sum as f64)) as f32
        } else {
            0.0
        }
    }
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
                let mut distances = Distances::default();

                while head < bfs_q.len() {
                    let cur = bfs_q[head] as usize;
                    head += 1;
                    let d = dist[cur];
                    distances.add(d);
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

                *out_slot = distances.score(harmonic, n - 1);
            },
        );
        return Ok(scores);
    }

    // K-sample approximation: run K reverse BFS searches from sampled target pivots so we estimate
    // every vertex u's outgoing distance distribution in O(K * |E|)!
    let transpose;
    let rev = if graph.directed {
        transpose = graph.transpose()?;
        &transpose
    } else {
        graph
    };
    let pivots = select_pivot_samples(n, k_samples);
    // Bounded batches retain at most one distance vector per worker. Reuse
    // both arrays across batches and reduce in pivot order for stable scores.
    let workers = rayon::current_num_threads().min(pivots.len());
    let mut scratch: Vec<_> = (0..workers)
        .map(|_| (vec![-1_i32; n], Vec::with_capacity(n)))
        .collect();
    let mut stats = vec![Distances::default(); n];
    for batch in pivots.chunks(workers) {
        let active = &mut scratch[..batch.len()];
        active
            .par_iter_mut()
            .zip(batch.par_iter())
            .for_each(|((dist, queue), &p)| {
                dist.fill(-1);
                queue.clear();
                dist[p as usize] = 0;
                queue.push(p);
                let mut head = 0;
                while head < queue.len() {
                    let u = queue[head] as usize;
                    head += 1;
                    for &v in &rev.indices[rev.indptr[u] as usize..rev.indptr[u + 1] as usize] {
                        if dist[v as usize] < 0 {
                            dist[v as usize] = dist[u] + 1;
                            queue.push(v);
                        }
                    }
                }
            });
        stats.par_iter_mut().enumerate().for_each(|(u, stat)| {
            for (dist, _) in active.iter() {
                stat.add(dist[u]);
            }
        });
    }
    Ok(stats
        .into_iter()
        .map(|stat| stat.score(harmonic, pivots.len()))
        .collect())
}

mod disk;
pub(crate) use disk::{
    compute_betweenness_centrality_ooc_stream, compute_closeness_or_harmonic_ooc_stream,
};
