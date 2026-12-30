//! Bound final selection by the requested result, even with parallel edges.
use super::{
    AHashMap, ContextEdge, ContextNode, ContextSubgraphOpts, LocalGraphAccess, Ordering, Result,
    edge_allowed_and_decay,
};
use super::{ResultBuffer, memory::Buffer};
use crate::ResourceBudget;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Ranked {
    id: u32,
    score: f32,
}

impl Ord for Ranked {
    // The least useful retained vertex is at the head of the heap.
    fn cmp(&self, rhs: &Self) -> Ordering {
        rhs.score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(&rhs.id))
    }
}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl PartialEq for Ranked {
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs).is_eq()
    }
}
impl Eq for Ranked {}

pub(super) fn ranked(
    work: &crate::Workspace,
    out: &mut crate::WorkspaceBuffer<u32>,
    candidates: impl Iterator<Item = u32>,
    cap: usize,
    score: impl Fn(u32) -> f32,
) -> Result<()> {
    let start = out.len();
    let limit = cap.saturating_sub(start);
    if limit == 0 {
        return Ok(());
    }
    let mut best = work.priority_queue::<Ranked>()?;
    for id in candidates {
        let candidate = Ranked {
            id,
            score: score(id),
        };
        if best.len() < limit {
            best.reserve(1)?;
        } else if best.peek().is_some_and(|worst| candidate < *worst) {
            best.pop();
        } else {
            continue;
        }
        best.push(candidate)?;
    }
    out.try_reserve(best.len())?;
    while let Some(r) = best.pop() {
        out.push(r.id)?;
    }
    out[start..].reverse();
    Ok(())
}

struct Candidate {
    edge: ContextEdge,
    affinity: f32,
    chosen: bool,
}

impl Candidate {
    fn compare(&self, rhs: &Self) -> Ordering {
        let a = &self.edge;
        let b = &rhs.edge;
        b.is_bridge
            .cmp(&a.is_bridge)
            .then_with(|| rhs.affinity.total_cmp(&self.affinity))
            .then_with(|| a.src.cmp(&b.src))
            .then_with(|| a.dst.cmp(&b.dst))
            .then_with(|| a.edge_type.cmp(&b.edge_type))
            .then_with(|| a.edge_seq_id.cmp(&b.edge_seq_id))
            .then_with(|| a.timestamp_ms.cmp(&b.timestamp_ms))
            .then_with(|| a.weight.total_cmp(&b.weight))
    }
}

struct Forest<'a> {
    ids: &'a AHashMap<u32, usize>,
    parents: Buffer<usize>,
    candidates: Buffer<Candidate>,
    budget: &'a Arc<ResourceBudget>,
    limit: usize,
}

fn root(parents: &mut [usize], mut node: usize) -> usize {
    while parents[node] != node {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    node
}

impl<'a> Forest<'a> {
    fn new(
        ids: &'a AHashMap<u32, usize>,
        limit: usize,
        budget: &'a Arc<ResourceBudget>,
    ) -> Result<Self> {
        let mut parents = Buffer::with_capacity(budget, ids.len(), 0)?;
        parents.values.extend(0..ids.len());
        Ok(Self {
            ids,
            parents,
            candidates: Buffer::with_capacity(budget, 0, 0)?,
            limit,
            budget,
        })
    }

    fn offer(&mut self, edge: ContextEdge, affinity: f32) -> Result<()> {
        if self.limit == 0 {
            return Ok(());
        }
        let batch = self.limit.saturating_mul(4);
        if self.candidates.values.len() == batch {
            self.mark();
            // Existing cycles remain cycles after inserting more edges.
            // Keep every accepted bridge, plus the best K for filling spare
            // slots. Nothing ranked below that prefix can become a filler.
            let mut rank = 0;
            self.candidates.values.retain(|c| {
                rank += 1;
                rank <= self.limit || c.chosen
            });
        }
        self.candidates.push(
            Candidate {
                edge,
                affinity,
                chosen: false,
            },
            batch,
        )
    }

    fn mark(&mut self) {
        self.candidates.values.sort_unstable_by(Candidate::compare);
        for (id, parent) in self.parents.values.iter_mut().enumerate() {
            *parent = id;
        }
        let mut count = 0;
        for c in &mut self.candidates.values {
            c.chosen = false;
            if count == self.limit {
                continue;
            }
            let left = root(&mut self.parents.values, self.ids[&c.edge.src]);
            let right = root(&mut self.parents.values, self.ids[&c.edge.dst]);
            if c.edge.is_bridge || left != right {
                self.parents.values[left] = right;
                c.chosen = true;
                count += 1;
            }
        }
    }

    fn finish(mut self) -> Result<ResultBuffer<ContextEdge>> {
        self.mark();
        let mut out =
            Buffer::with_capacity(self.budget, self.limit.min(self.candidates.values.len()), 0)?;
        for chosen in [true, false] {
            for c in &self.candidates.values {
                if out.values.len() == self.limit {
                    return out.finish();
                }
                if c.chosen == chosen {
                    let mut edge = c.edge.clone();
                    edge.is_bridge = chosen;
                    out.values.push(edge);
                }
            }
        }
        out.finish()
    }
}

pub(super) fn edges(
    graph: &mut impl LocalGraphAccess,
    opts: &ContextSubgraphOpts,
    nodes: &[ContextNode],
    ids: &AHashMap<u32, usize>,
    bridges: &AHashMap<(u32, u32), ()>,
) -> Result<ResultBuffer<ContextEdge>> {
    if opts.max_edges == 0 {
        return Ok(ResultBuffer::default());
    }
    let directed = graph.is_directed();
    let budget = Arc::clone(graph.budget());
    let mut forest = Forest::new(ids, opts.max_edges, &budget)?;
    for node in nodes {
        let u = node.node_id;
        let mut visited = 0usize;
        graph.visit_outgoing(u as usize, |(v, w, ts, et, seq), _| {
            if visited.is_multiple_of(4096) {
                opts.cancellation.check()?;
            }
            visited += 1;
            // Keep the lower source's copy of each undirected observation.
            if !directed && u > v {
                return Ok(());
            }
            let Some(&target) = ids.get(&v) else {
                return Ok(());
            };
            let Some(ew) = edge_allowed_and_decay(
                w,
                ts,
                et,
                opts.edge_type_mask,
                opts.time_window_ms,
                opts.time_half_life_ms,
                opts.reference_ts_ms,
            ) else {
                return Ok(());
            };
            let affinity = ew * (node.fused_score + nodes[target].fused_score + 1e-4);
            forest.offer(
                ContextEdge {
                    src: u,
                    dst: v,
                    weight: w,
                    edge_type: et,
                    edge_seq_id: seq,
                    timestamp_ms: ts,
                    is_bridge: bridges.contains_key(&(u.min(v), u.max(v))),
                },
                affinity,
            )
        })?;
    }
    forest.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Full sort and component relabeling, independent of incremental pruning
    // and of the parent-array implementation.
    fn reference(input: &[(ContextEdge, u32)], n: usize, k: usize) -> Vec<(i64, bool)> {
        let mut rows = input.to_vec();
        rows.sort_by_key(|(edge, w)| {
            (
                !edge.is_bridge,
                std::cmp::Reverse(*w),
                edge.src,
                edge.dst,
                edge.edge_type,
                edge.edge_seq_id,
            )
        });
        let mut labels: Vec<_> = (0..n).collect();
        let mut bridges = Vec::new();
        let mut extra = Vec::new();
        for (e, _) in rows {
            let a = labels[e.src as usize];
            let b = labels[e.dst as usize];
            if e.is_bridge || a != b {
                bridges.push((e.edge_seq_id, true));
                for x in &mut labels {
                    if *x == a {
                        *x = b;
                    }
                }
            } else {
                extra.push((e.edge_seq_id, false));
            }
        }
        bridges.extend(extra);
        bridges.truncate(k);
        bridges
    }

    #[test]
    fn bounded_forest_matches_full_sort_across_batches() -> Result<()> {
        for n in [2, 7, 47] {
            let ids: AHashMap<_, _> = (0..n).map(|i| (i as u32, i)).collect();
            for forced in [false, true] {
                let edges: Vec<_> = (0..2049u32)
                    .map(|i| {
                        let src = (i * i * 7 + 3 * i + 1) % n as u32;
                        let dst = if i < 1500 {
                            (i + 1) % 2
                        } else {
                            (i * 29 + 3) % n as u32
                        };
                        // Low-affinity connectors may appear well after a dense prefix.
                        let affinity = if i < 1500 { 70 + i % 19 } else { i % 17 };
                        let edge = ContextEdge {
                            src,
                            dst,
                            weight: 1.,
                            edge_type: (i % 3) as u16,
                            edge_seq_id: (2049 - i) as i64,
                            timestamp_ms: Some(i as i64),
                            is_bridge: forced && i % 191 == 0,
                        };
                        (edge, affinity)
                    })
                    .collect();
                for limit in [0, 1, 2, 5, 13, 31, 128, 257, 4096, usize::MAX] {
                    let mut forest = Forest::new(&ids, limit, crate::process_budget())?;
                    for (e, w) in &edges {
                        forest.offer(e.clone(), *w as f32)?;
                        assert!(forest.candidates.values.len() <= limit.saturating_mul(4));
                    }
                    let actual: Vec<_> = forest
                        .finish()?
                        .iter()
                        .map(|e| (e.edge_seq_id, e.is_bridge))
                        .collect();
                    assert_eq!(
                        actual,
                        reference(&edges, n, limit),
                        "n={n}, k={limit}, forced={forced}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ties_choose_the_smallest_vertex_ids() -> Result<()> {
        let work = crate::Workspace::new(crate::process_budget());
        for cap in [0, 1, 3, 129, usize::MAX] {
            let mut got = work.buffer()?;
            ranked(&work, &mut got, (0..150).rev(), cap, |_| 0.25)?;
            assert_eq!(got.as_slice(), (0..cap.min(150) as u32).collect::<Vec<_>>());
        }
        Ok(())
    }
}
