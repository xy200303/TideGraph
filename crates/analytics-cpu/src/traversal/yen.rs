//! Yen's loopless $K$-shortest simple paths with reverse-Dijkstra lower-bound pruning.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use tg_backend::ShortestPath;
use tg_core::{CsrGraph, Error, Result};

// ============================================================================
// 2. YEN'S K-SHORTEST LOOPLESS PATHS (`k_shortest_paths`)
// ============================================================================

#[derive(Clone, Copy)]
pub(crate) struct HeapEntry64 {
    pub(crate) cost: f64,
    pub(crate) node: u32,
}

impl PartialEq for HeapEntry64 {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}
impl Eq for HeapEntry64 {}

impl PartialOrd for HeapEntry64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry64 {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

struct YenScratch {
    h_to_target: Vec<f64>,
    dist: Vec<f64>,
    parent: Vec<u32>,
    closed: Vec<bool>,
    banned_node: Vec<bool>,
    touched: Vec<u32>,
    banned_edges: Vec<(u32, u32)>,
    heap: BinaryHeap<HeapEntry64>,
}

impl YenScratch {
    fn new_with_reverse_dijkstra(graph: &CsrGraph, target: u32) -> Result<Self> {
        let n = graph.num_nodes;
        let mut h = vec![f64::INFINITY; n];
        let mut rev_closed = vec![false; n];
        let mut heap = BinaryHeap::new();
        h[target as usize] = 0.0;
        heap.push(HeapEntry64 {
            cost: 0.0,
            node: target,
        });

        if graph.directed {
            let csc = graph.incoming_csc()?;
            while let Some(HeapEntry64 { cost, node: v_u32 }) = heap.pop() {
                let v = v_u32 as usize;
                if rev_closed[v] {
                    continue;
                }
                rev_closed[v] = true;
                let s = csc.indptr[v];
                let e = csc.indptr[v + 1];
                for k in s..e {
                    let u_u32 = csc.srcs[k];
                    let u = u_u32 as usize;
                    if u == v || rev_closed[u] {
                        continue;
                    }
                    let edge_idx = csc.edge_ids[k];
                    let cand = cost + (graph.weights[edge_idx] as f64);
                    if cand < h[u] {
                        h[u] = cand;
                        heap.push(HeapEntry64 {
                            cost: cand,
                            node: u_u32,
                        });
                    }
                }
            }
        } else {
            while let Some(HeapEntry64 { cost, node: v_u32 }) = heap.pop() {
                let v = v_u32 as usize;
                if rev_closed[v] {
                    continue;
                }
                rev_closed[v] = true;
                let s = graph.indptr[v] as usize;
                let e = graph.indptr[v + 1] as usize;
                for pos in s..e {
                    let u_u32 = graph.indices[pos];
                    let u = u_u32 as usize;
                    if u == v || rev_closed[u] {
                        continue;
                    }
                    let cand = cost + (graph.weights[pos] as f64);
                    if cand < h[u] {
                        h[u] = cand;
                        heap.push(HeapEntry64 {
                            cost: cand,
                            node: u_u32,
                        });
                    }
                }
            }
        }

        heap.clear();
        Ok(Self {
            h_to_target: h,
            dist: vec![f64::INFINITY; n],
            parent: vec![u32::MAX; n],
            closed: vec![false; n],
            banned_node: vec![false; n],
            touched: Vec::with_capacity(256.min(n)),
            banned_edges: Vec::with_capacity(32),
            heap,
        })
    }

    fn shortest_spur_path(
        &mut self,
        graph: &CsrGraph,
        spur: u32,
        target: u32,
    ) -> Result<Option<(f64, Vec<u32>)>> {
        for &u in &self.touched {
            let idx = u as usize;
            self.dist[idx] = f64::INFINITY;
            self.parent[idx] = u32::MAX;
            self.closed[idx] = false;
        }
        self.touched.clear();
        self.heap.clear();

        let h_spur = self.h_to_target[spur as usize];
        if !h_spur.is_finite()
            || self.banned_node[spur as usize]
            || self.banned_node[target as usize]
        {
            return Ok(None);
        }

        self.dist[spur as usize] = 0.0;
        self.touched.push(spur);
        self.heap.push(HeapEntry64 {
            cost: h_spur,
            node: spur,
        });

        while let Some(HeapEntry64 {
            cost: _,
            node: u_u32,
        }) = self.heap.pop()
        {
            let u = u_u32 as usize;
            if self.closed[u] {
                continue;
            }
            self.closed[u] = true;
            let g_u = self.dist[u];
            if u_u32 == target {
                let mut path = Vec::new();
                let mut cur = target;
                while cur != u32::MAX {
                    path.push(cur);
                    if cur == spur {
                        break;
                    }
                    cur = self.parent[cur as usize];
                }
                path.reverse();
                return Ok(Some((g_u, path)));
            }

            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            for pos in s..e {
                let w = graph.weights[pos];
                let v_u32 = graph.indices[pos];
                let v = v_u32 as usize;
                let h_v = self.h_to_target[v];
                if v == u || !h_v.is_finite() || self.banned_node[v] || self.closed[v] {
                    continue;
                }
                if u_u32 == spur && self.banned_edges.contains(&(u_u32, v_u32)) {
                    continue;
                }
                let next_cost = g_u + (w as f64);
                let tol = 1e-12 * (1.0 + next_cost.abs());
                let better = if (next_cost - self.dist[v]).abs() <= tol {
                    u_u32 < self.parent[v]
                } else {
                    next_cost < self.dist[v]
                };
                if better {
                    if !self.dist[v].is_finite() {
                        self.touched.push(v_u32);
                    }
                    self.dist[v] = next_cost;
                    self.parent[v] = u_u32;
                    self.heap.push(HeapEntry64 {
                        cost: next_cost + h_v,
                        node: v_u32,
                    });
                }
            }
        }
        Ok(None)
    }
}

fn min_direct_edge_weight(graph: &CsrGraph, u: u32, v: u32) -> f64 {
    let s = graph.indptr[u as usize] as usize;
    let e = graph.indptr[u as usize + 1] as usize;
    let mut best = f64::INFINITY;
    for pos in s..e {
        if graph.indices[pos] == v {
            let w = graph.weights[pos] as f64;
            if w < best {
                best = w;
            }
        }
    }
    best
}

/// Yen's $K$ Shortest Loopless (Simple) Paths from `source` to `target`.
pub fn compute_k_shortest_paths_cpu(
    graph: &CsrGraph,
    source: u32,
    target: u32,
    k: usize,
) -> Result<Vec<ShortestPath>> {
    let n = graph.num_nodes;
    if (source as usize) >= n || (target as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "k_shortest_paths endpoints ({}, {}) exceed num_nodes {}",
            source, target, n
        )));
    }
    // Validate edge weights upfront so invalid negative edges fail deterministically even if k == 0:
    for &w in &graph.weights {
        if !w.is_finite() || w < 0.0 {
            return Err(Error::InvalidArgument(
                "k_shortest_paths requires finite non-negative edge weights".into(),
            ));
        }
    }
    if k == 0 {
        return Ok(Vec::new());
    }
    if source == target {
        return Ok(vec![ShortestPath {
            distance: 0.0,
            nodes: vec![source],
        }]);
    }

    let mut scratch = YenScratch::new_with_reverse_dijkstra(graph, target)?;
    let Some((first_cost, first_nodes)) = scratch.shortest_spur_path(graph, source, target)? else {
        return Ok(Vec::new());
    };

    let mut accepted: Vec<(f64, Vec<u32>)> = Vec::with_capacity(k);
    accepted.push((first_cost, first_nodes));
    let mut candidates: Vec<(f64, Vec<u32>)> = Vec::new();

    for path_idx in 1..k {
        let prev_nodes = accepted[path_idx - 1].1.clone();
        let mut root_cost = 0.0_f64;

        for spur_idx in 0..(prev_nodes.len().saturating_sub(1)) {
            if spur_idx > 0 {
                root_cost +=
                    min_direct_edge_weight(graph, prev_nodes[spur_idx - 1], prev_nodes[spur_idx]);
            }
            let spur_node = prev_nodes[spur_idx];
            let root_slice = &prev_nodes[..=spur_idx];

            scratch.banned_edges.clear();
            for (_, acc_nodes) in &accepted {
                if acc_nodes.len() > spur_idx && &acc_nodes[..=spur_idx] == root_slice {
                    scratch
                        .banned_edges
                        .push((spur_node, acc_nodes[spur_idx + 1]));
                }
            }

            for &ban_u in &prev_nodes[..spur_idx] {
                scratch.banned_node[ban_u as usize] = true;
            }

            let spur_res = scratch.shortest_spur_path(graph, spur_node, target)?;

            for &ban_u in &prev_nodes[..spur_idx] {
                scratch.banned_node[ban_u as usize] = false;
            }

            if let Some((spur_cost, spur_nodes)) = spur_res {
                let mut total_nodes = Vec::with_capacity(spur_idx + spur_nodes.len());
                total_nodes.extend_from_slice(&prev_nodes[..spur_idx]);
                total_nodes.extend_from_slice(&spur_nodes);
                let total_cost = root_cost + spur_cost;

                if !candidates.iter().any(|(_, p)| p == &total_nodes)
                    && !accepted.iter().any(|(_, p)| p == &total_nodes)
                {
                    candidates.push((total_cost, total_nodes));
                }
            }
        }

        if candidates.is_empty() {
            break;
        }
        // Select minimum-cost candidate (breaking ties lexicographically by node sequence):
        let mut best_idx = 0_usize;
        for idx in 1..candidates.len() {
            let ord = candidates[idx]
                .0
                .total_cmp(&candidates[best_idx].0)
                .then_with(|| candidates[idx].1.cmp(&candidates[best_idx].1));
            if ord == Ordering::Less {
                best_idx = idx;
            }
        }
        accepted.push(candidates.swap_remove(best_idx));
    }

    Ok(accepted
        .into_iter()
        .map(|(d, nodes)| ShortestPath {
            distance: d as f32,
            nodes,
        })
        .collect())
}
