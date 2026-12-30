//! Degree, betweenness, closeness and harmonic centrality.

use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use tg_backend::BetweennessStats;
use tg_core::{
    CsrGraph, DiskGraphCatalog, Error, Result, ResultBuffer, Workspace, WorkspaceBuffer,
};

/// Compute normalized out-degree (or weighted strength) centrality (`*_cpu_rayon`).
pub fn compute_degree_centrality_cpu_rayon(
    graph: &CsrGraph,
    weighted: bool,
) -> Result<tg_core::ResultBuffer<f32>> {
    let n = graph.num_nodes;
    let mut out = graph.workspace().alloc_filled(n, 0.0)?;
    if n > 1 {
        let norm = 1.0 / (n - 1) as f32;
        out.par_iter_mut().enumerate().for_each(|(u, score)| {
            let degree = if weighted {
                graph.weights[graph.indptr[u] as usize..graph.indptr[u + 1] as usize]
                    .iter()
                    .copied()
                    .sum()
            } else {
                graph.degrees[u] as f32
            };
            *score = degree * norm;
        });
    }
    out.into_result()
}

pub fn compute_degree_centrality_ooc_stream(
    catalog: &DiskGraphCatalog,
) -> Result<tg_core::ResultBuffer<f32>> {
    let n = catalog.num_nodes;
    let mut out = catalog.workspace().alloc_filled(n, 0.)?;
    if n > 1 {
        let norm = 1.0 / (n - 1) as f32;
        let degrees = catalog.degrees_stream()?;
        out.par_iter_mut()
            .zip(degrees.par_iter())
            .for_each(|(score, &d)| *score = d as f32 * norm);
    }
    out.into_result()
}

pub(crate) fn compute_weighted_degree_centrality_ooc_stream(
    catalog: &DiskGraphCatalog,
) -> Result<tg_core::ResultBuffer<f32>> {
    let n = catalog.num_nodes;
    let mut scores = catalog.workspace().alloc_filled(n, 0.0)?;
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
    scores.into_result()
}

// ============================================================================
// BETWEENNESS, CLOSENESS, AND HARMONIC CENTRALITY
// ============================================================================

/// Select `k` deterministic evenly-spaced pivot vertices in `0..num_nodes`.
pub(crate) fn select_pivot_samples_in_workspace(
    ws: &Workspace,
    num_nodes: usize,
    k: usize,
) -> Result<WorkspaceBuffer<u32>> {
    let mut pivots = ws.with_capacity::<u32>(k)?;
    let step = (num_nodes as f64) / (k as f64);
    for i in 0..k {
        if (i & 4095) == 0 {
            ws.check_cancelled()?;
        }
        let idx = ((i as f64 * step).floor() as usize).min(num_nodes - 1);
        pivots.push(idx as u32)?;
    }
    pivots.as_mut_slice().sort_unstable();
    let len = pivots.len();
    if len > 1 {
        let slice = pivots.as_mut_slice();
        let mut write = 1_usize;
        for read in 1..len {
            if slice[read] != slice[write - 1] {
                slice[write] = slice[read];
                write += 1;
            }
        }
        pivots.truncate(write);
        pivots.shrink_to_fit()?;
    }
    Ok(pivots)
}

/// Reusable per-worker Brandes traversal state (`32 * N` bytes total).
///
/// `order` serves simultaneously as the forward BFS FIFO queue (`order[head..]`) and
/// the reverse-BFS-order stack (`order.iter().rev()`), avoiding a separate `VecDeque`.
struct BrandesSlot {
    order: WorkspaceBuffer<u32>,
    dist: WorkspaceBuffer<i32>,
    sigma: WorkspaceBuffer<f64>,
    delta: WorkspaceBuffer<f64>,
    accum: WorkspaceBuffer<f64>,
}

impl BrandesSlot {
    fn try_new(ws: &Workspace, n: usize, optional: bool) -> Result<Option<Self>> {
        let width = size_of::<u32>() + size_of::<i32>() + 3 * size_of::<f64>();
        let bytes = n
            .checked_mul(width)
            .ok_or_else(|| Error::InvalidArgument("Brandes slot size overflow".into()))?;
        let mut lease = if optional {
            let Some(spare) = ws.try_lease_spare_bytes(bytes)? else {
                return Ok(None);
            };
            spare
        } else {
            ws.lease_bytes(bytes)?
        };
        let Some(order) = lease.try_buffer(n)? else {
            return Ok(None);
        };
        let Some(mut dist) = lease.try_buffer(n)? else {
            return Ok(None);
        };
        let Some(mut sigma) = lease.try_buffer(n)? else {
            return Ok(None);
        };
        let Some(mut delta) = lease.try_buffer(n)? else {
            return Ok(None);
        };
        let Some(mut accum) = lease.try_buffer(n)? else {
            return Ok(None);
        };
        while dist.len() < n {
            ws.check_cancelled()?;
            let end = dist
                .len()
                .saturating_add(64 * tg_core::workspace::PAGE_NODES)
                .min(n);
            dist.resize(end, -1)?;
            sigma.resize(end, 0.0)?;
            delta.resize(end, 0.0)?;
            accum.resize(end, 0.0)?;
        }
        Ok(Some(Self {
            order,
            dist,
            sigma,
            delta,
            accum,
        }))
    }

    fn run_pivot(&mut self, graph: &CsrGraph, src_u32: u32) -> Result<()> {
        let s = src_u32 as usize;
        self.order.clear();
        let dist = self.dist.as_mut_slice();
        let sigma = self.sigma.as_mut_slice();
        let delta = self.delta.as_mut_slice();
        let accum = self.accum.as_mut_slice();

        sigma[s] = 1.0;
        dist[s] = 0;
        self.order.push(src_u32)?;

        let mut head = 0_usize;
        while head < self.order.len() {
            let v_u32 = self.order[head];
            head += 1;
            let v = v_u32 as usize;
            let dv = dist[v];
            let sv = sigma[v];
            let rs = graph.indptr[v] as usize;
            let re = graph.indptr[v + 1] as usize;
            for &w_u32 in &graph.indices[rs..re] {
                let w = w_u32 as usize;
                if dist[w] < 0 {
                    dist[w] = dv + 1;
                    self.order.push(w_u32)?;
                }
                if dist[w] == dv + 1 {
                    sigma[w] += sv;
                }
            }
        }

        let order_slice = self.order.as_slice();
        for &v_u32 in order_slice.iter().rev() {
            let v = v_u32 as usize;
            let row = &graph.indices[graph.indptr[v] as usize..graph.indptr[v + 1] as usize];
            let dep = dependency(v, row, dist, sigma, delta);
            delta[v] = dep;
            if v != s {
                accum[v] += dep;
            }
        }

        for &w_u32 in order_slice {
            let w = w_u32 as usize;
            dist[w] = -1;
            sigma[w] = 0.0;
            delta[w] = 0.0;
        }
        Ok(())
    }
}

/// Lock-free parallel Brandes Betweenness Centrality (`k_samples = None` for exact full-graph Brandes,
/// `Some(K)` for parallel $K$-pivot approximation) with workspace-bounded concurrency.
pub fn compute_betweenness_centrality_cpu(
    graph: &CsrGraph,
    ws: &Workspace,
    k_samples: Option<usize>,
    normalized: bool,
) -> Result<ResultBuffer<f32>> {
    Ok(compute_betweenness_centrality_cpu_with_stats(graph, ws, k_samples, normalized)?.0)
}

/// Parallel Brandes Betweenness Centrality returning both the owned score buffer and workspace slot statistics.
pub fn compute_betweenness_centrality_cpu_with_stats(
    graph: &CsrGraph,
    ws: &Workspace,
    k_samples: Option<usize>,
    normalized: bool,
) -> Result<(ResultBuffer<f32>, BetweennessStats)> {
    ws.check_cancelled()?;
    let n = graph.num_nodes;
    if n == 0 {
        return Ok((
            ResultBuffer::default(),
            BetweennessStats {
                pivots_evaluated: 0,
                slots_initialized: 0,
                max_live_slots: 0,
            },
        ));
    }
    if let Some(0) = k_samples {
        return Err(Error::InvalidArgument(
            "k_samples must be >= 1 when specified".into(),
        ));
    }

    let mut out_scores = ws.alloc_filled::<f32>(n, 0.0)?;
    let full_exact = k_samples.is_none() || k_samples.unwrap_or(n) >= n;
    let sampled_pivots = if full_exact {
        None
    } else {
        Some(select_pivot_samples_in_workspace(
            ws,
            n,
            k_samples.unwrap_or(n),
        )?)
    };
    let pivot_count = sampled_pivots.as_ref().map_or(n, WorkspaceBuffer::len);
    let pivot_at = |idx: usize| -> u32 {
        match &sampled_pivots {
            Some(buf) => buf[idx],
            None => idx as u32,
        }
    };

    let desired_slots = rayon::current_num_threads().max(1).min(pivot_count.max(1));
    let first_slot = BrandesSlot::try_new(ws, n, false)?
        .ok_or_else(|| Error::Runtime("Brandes slot allocation failed".into()))?;
    // Keep a pair of descriptors inline so two exact-size workers can run
    // without reserving a descriptor array for the entire Rayon pool.
    let mut first_slot = first_slot;
    let mut second = if desired_slots > 1 {
        BrandesSlot::try_new(ws, n, true)?
    } else {
        None
    };
    let mut extras = ws.buffer::<BrandesSlot>()?;
    let remaining = desired_slots.saturating_sub(2);
    if second.is_some()
        && remaining > 0
        && let Some(mut group) =
            ws.try_lease_spare_bytes(remaining.saturating_mul(size_of::<BrandesSlot>()))?
        && let Some(list) = group.try_buffer(remaining)?
    {
        extras = list;
        while extras.len() < remaining {
            let Some(slot) = BrandesSlot::try_new(ws, n, true)? else {
                break;
            };
            extras.push(slot)?;
        }
    }
    let slot_count = extras.len() + 1 + usize::from(second.is_some());
    if slot_count == 1 {
        let slot = &mut first_slot;
        for idx in 0..pivot_count {
            ws.check_cancelled()?;
            slot.run_pivot(graph, pivot_at(idx))?;
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        rayon::iter::once(&mut first_slot)
            .chain(second.par_iter_mut())
            .chain(extras.par_iter_mut())
            .try_for_each(|slot| -> Result<()> {
                loop {
                    ws.check_cancelled()?;
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= pivot_count {
                        break;
                    }
                    slot.run_pivot(graph, pivot_at(idx))?;
                }
                Ok(())
            })?;
    }

    // Merge worker accumulators in slot order and drop extra slots immediately to release quota.
    for other in second.into_iter().chain(extras.drain()) {
        for (dst, &val) in first_slot.accum.iter_mut().zip(other.accum.iter()) {
            *dst += val;
        }
    }

    scale_betweenness_into(
        first_slot.accum.as_slice(),
        out_scores.as_mut_slice(),
        pivot_count,
        graph.directed,
        normalized,
    );
    drop((first_slot, extras));
    drop(sampled_pivots);

    Ok((
        out_scores.into_result()?,
        BetweennessStats {
            pivots_evaluated: pivot_count,
            slots_initialized: slot_count,
            max_live_slots: slot_count,
        },
    ))
}

pub(crate) fn dependency(v: usize, row: &[u32], dist: &[i32], sigma: &[f64], delta: &[f64]) -> f64 {
    row.iter()
        .map(|&w| w as usize)
        .filter(|&w| dist[w] == dist[v] + 1 && sigma[w] > 0.0)
        .map(|w| (sigma[v] / sigma[w]) * (1.0 + delta[w]))
        .sum()
}

pub(crate) fn scale_betweenness_into(
    total: &[f64],
    out_scores: &mut [f32],
    samples: usize,
    directed: bool,
    normalized: bool,
) {
    let n = total.len();
    if n == 0 || samples == 0 {
        return;
    }
    let mut scale = (n as f64) / (samples as f64);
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
    for (dst, &x) in out_scores.iter_mut().zip(total.iter()) {
        *dst = (x * scale) as f32;
    }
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
) -> Result<tg_core::ResultBuffer<f32>> {
    let n = graph.num_nodes;
    let ws = &graph.workspace();
    if n < 2 {
        return ws.alloc_filled(n, 0.)?.into_result();
    }
    if let Some(0) = k_samples {
        return Err(Error::InvalidArgument(
            "k_samples must be >= 1 when specified".into(),
        ));
    }

    if k_samples.is_none() || k_samples.unwrap_or(n) >= n {
        let mut scores = ws.alloc_filled(n, 0.0_f32)?;
        let width = n.div_ceil(rayon::current_num_threads());
        scores
            .par_chunks_mut(width)
            .enumerate()
            .try_for_each(|(batch, scores)| -> Result<()> {
                let mut dist = ws.alloc_filled(n, -1_i32)?;
                let mut bfs_q = ws.with_capacity(n)?;
                for (i, out_slot) in scores.iter_mut().enumerate() {
                    let u = batch * width + i;
                    bfs_q.clear();
                    dist[u] = 0;
                    bfs_q.push(u as u32)?;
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
                                bfs_q.push(nbr)?;
                            }
                        }
                    }

                    for &visited in bfs_q.iter() {
                        dist[visited as usize] = -1;
                    }

                    *out_slot = distances.score(harmonic, n - 1);
                }
                Ok(())
            })?;
        return scores.into_result();
    }

    let transpose;
    let rev = if graph.directed {
        transpose = graph.transpose()?;
        &transpose
    } else {
        graph
    };
    let pivots = select_pivot_samples_in_workspace(ws, n, k_samples.unwrap_or(n))?;
    let workers = rayon::current_num_threads().min(pivots.len());
    let mut scratch = ws.with_capacity(workers)?;
    for _ in 0..workers {
        scratch.push((ws.alloc_filled(n, -1_i32)?, ws.with_capacity::<u32>(n)?))?;
    }
    let mut stats = ws.alloc_filled(n, Distances::default())?;
    for batch in pivots.chunks(workers) {
        let active = &mut scratch[..batch.len()];
        active.par_iter_mut().zip(batch.par_iter()).try_for_each(
            |((dist, queue), &p)| -> Result<()> {
                dist.fill(-1);
                queue.clear();
                dist[p as usize] = 0;
                queue.push(p)?;
                let mut head = 0;
                while head < queue.len() {
                    let u = queue[head] as usize;
                    head += 1;
                    for &v in &rev.indices[rev.indptr[u] as usize..rev.indptr[u + 1] as usize] {
                        if dist[v as usize] < 0 {
                            dist[v as usize] = dist[u] + 1;
                            queue.push(v)?;
                        }
                    }
                }
                Ok(())
            },
        )?;
        stats.par_iter_mut().enumerate().for_each(|(u, stat)| {
            for (dist, _) in active.iter() {
                stat.add(dist[u]);
            }
        });
    }
    ws.collect(stats.iter().map(|stat| stat.score(harmonic, pivots.len())))?
        .into_result()
}

mod disk;
pub(crate) use disk::{
    compute_betweenness_centrality_ooc_stream, compute_closeness_or_harmonic_ooc_stream,
};
