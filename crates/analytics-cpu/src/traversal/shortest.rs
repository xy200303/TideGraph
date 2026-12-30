//! The distance divided by delta can exceed even u64::MAX. Group reachable
//! distances without using the bucket number as an array index.
use super::disk::RowPass;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use tg_backend::traversal::Distance;
use tg_core::{
    CsrGraph, Error, Result, Workspace, WorkspaceBuffer, catalog::SelectedRows,
    workspace::PriorityQueue,
};

fn validate_weights(weights: &[f32]) -> Result<()> {
    if weights.iter().any(|&w| w < 0. || !w.is_finite()) {
        return Err(Error::InvalidArgument(
            "SSSP requires finite non-negative edge weights".into(),
        ));
    }
    Ok(())
}

pub(super) fn dijkstra_cpu(
    graph: &CsrGraph,
    source: u32,
    dist: &mut [f32],
    ws: &Workspace,
) -> Result<()> {
    dijkstra(graph, source, dist, ws)
}

pub(super) fn dijkstra_ooc_stream(
    rows: &mut SelectedRows<'_>,
    source: u32,
    dist: &mut [f32],
    ws: &Workspace,
) -> Result<()> {
    dijkstra(super::disk::Stream::new(rows), source, dist, ws)
}

fn initial_queue(ws: &Workspace, source: u32) -> Result<PriorityQueue<Distance>> {
    let mut queue = ws.priority_queue()?;
    queue.reserve(1)?;
    queue.push(Distance {
        cost: 0.,
        node: source,
    })?;
    Ok(queue)
}

fn dijkstra(mut rows: impl RowPass, source: u32, dist: &mut [f32], ws: &Workspace) -> Result<()> {
    let mut queue = initial_queue(ws, source)?;
    while let Some(Distance { cost, node }) = queue.pop() {
        let u = node as usize;
        if cost > dist[u] {
            continue;
        }
        rows.visit(std::iter::once(u), |indices, weights| {
            validate_weights(weights)?;
            if queue.spare() < indices.len() {
                // Bound new candidates by strict improvements, never by the degree of a hub.
                let updates = indices
                    .iter()
                    .zip(weights)
                    .filter(|&(&v, &w)| cost + w < dist[v as usize])
                    .count();
                queue.reserve(updates)?;
            }
            for (&v, &weight) in indices.iter().zip(weights) {
                let next = cost + weight;
                if next < dist[v as usize] {
                    queue.push(Distance {
                        node: v,
                        cost: next,
                    })?;
                    dist[v as usize] = next;
                }
            }
            Ok(())
        })?;
    }
    // Negative weights in unreachable components are invalid too.
    rows.visit(
        (0..dist.len()).filter(|&i| dist[i].is_infinite()),
        |_, weights| validate_weights(weights),
    )
}

struct Proposals<'a> {
    best: &'a [AtomicU32],
    touched: &'a [AtomicU32],
}
impl Proposals<'_> {
    fn gather(
        &self,
        graph: &CsrGraph,
        dist: &[f32],
        active: &[u32],
        delta: f32,
        light: bool,
    ) -> usize {
        let len = AtomicUsize::new(0);
        let visit = |&id: &u32| {
            let u = id as usize;
            let cost = dist[u];
            for p in graph.indptr[u] as usize..graph.indptr[u + 1] as usize {
                let weight = graph.weights[p];
                if (weight <= delta) != light {
                    continue;
                }
                let v = graph.indices[p];
                let next = cost + weight;
                // Nonnegative finite f32 distances have unsigned bit order.
                // Strict comparison also preserves improvements below 1e-7.
                if next < dist[v as usize]
                    && self.best[v as usize].fetch_min(next.to_bits(), Relaxed)
                        == f32::INFINITY.to_bits()
                {
                    self.touched[len.fetch_add(1, Relaxed)].store(v, Relaxed);
                }
            }
        };
        if active.len() < 64 {
            active.iter().for_each(visit)
        } else {
            active.par_iter().with_min_len(512).for_each(visit)
        }
        len.into_inner()
    }

    fn entry(&self, i: usize) -> Distance {
        let node = self.touched[i].load(Relaxed);
        let cost = f32::from_bits(self.best[node as usize].load(Relaxed));
        Distance { node, cost }
    }

    fn commit(
        &self,
        len: usize,
        dist: &mut [f32],
        queue: &mut PriorityQueue<Distance>,
        wave: &mut WorkspaceBuffer<u32>,
        in_wave: impl Fn(f32) -> bool,
    ) -> Result<()> {
        wave.clear();
        if queue.spare() < len {
            let future = (0..len).filter(|&i| !in_wave(self.entry(i).cost)).count();
            queue.reserve(future)?;
        }
        for i in 0..len {
            let update = self.entry(i);
            let v = update.node as usize;
            dist[v] = update.cost;
            self.best[v].store(f32::INFINITY.to_bits(), Relaxed);
            if in_wave(update.cost) {
                wave.push(update.node)?
            } else {
                queue.push(update)?;
            }
        }
        Ok(())
    }
}

pub(super) fn delta_stepping_cpu_rayon(
    graph: &CsrGraph,
    source: u32,
    dist: &mut [f32],
    delta: f32,
    ws: &Workspace,
) -> Result<()> {
    // A bucket with only light edges never needs a settled set or a
    // second scan. Classify during validation, before writing distances.
    let mut has_heavy = false;
    for &w in &graph.weights {
        if w < 0. || !w.is_finite() {
            return Err(Error::InvalidArgument(
                "SSSP requires finite non-negative edge weights".into(),
            ));
        }
        has_heavy |= w > delta;
    }
    let queue = &mut initial_queue(ws, source)?;
    let n = graph.num_nodes;
    let active = n.min(graph.num_edges().saturating_add(1));
    let bytes = n
        .checked_mul(size_of::<AtomicU32>() + usize::from(has_heavy) * size_of::<bool>())
        .and_then(|a| {
            a.checked_add(active.checked_mul(
                size_of::<AtomicU32>() + (1 + usize::from(has_heavy)) * size_of::<u32>(),
            )?)
        })
        .ok_or_else(|| Error::InvalidArgument("wave workspace overflow".into()))?;
    let mut group = ws.lease_bytes(bytes)?;
    let best = &group.init(n, || AtomicU32::new(f32::INFINITY.to_bits()))?;
    let touched = &group.init(active, || AtomicU32::new(0))?;
    let mut seen = group.filled(if has_heavy { n } else { 0 }, false)?;
    let wave = &mut group.buffer(active)?;
    let mut settled = group.buffer(if has_heavy { active } else { 0 })?;
    let proposals = Proposals { best, touched };
    let bucket = |cost: f32| (f64::from(cost) / f64::from(delta)).floor();
    while let Some(first) = queue.peek() {
        let current = bucket(first.cost);
        while queue.peek().is_some_and(|x| bucket(x.cost) == current) {
            let Some(entry) = queue.pop() else { break };
            // A later relaxation can supersede an entry in a future bucket.
            if entry.cost == dist[entry.node as usize] {
                wave.push(entry.node)?
            }
        }
        if wave.is_empty() {
            continue;
        }
        while !wave.is_empty() {
            if has_heavy {
                for &u in wave.iter() {
                    if !seen[u as usize] {
                        seen[u as usize] = true;
                        settled.push(u)?;
                    }
                }
            }
            let len = proposals.gather(graph, dist, wave, delta, true);
            proposals.commit(len, dist, queue, wave, |cost| bucket(cost) == current)?;
        }
        if !has_heavy {
            continue;
        }
        let len = proposals.gather(graph, dist, &settled, delta, false);
        proposals.commit(len, dist, queue, wave, |_| false)?;
        for u in settled.drain() {
            seen[u as usize] = false;
        }
    }
    Ok(())
}
