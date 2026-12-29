//! Native CSR implementations of advanced path, cycle, network-flow, matching, Steiner-tree,
//! vertex-coloring, triangle-truss, and link-prediction algorithms.
//!
//! Design constraints:
//! - Zero runtime dependency on `rustworkx-core` or hash-table-heavy intermediate graph copies.
//! - Zero `.unwrap()` / `.expect()` (enforced workspace-wide).
//! - Preallocated flat array workspaces outside hot vertex/edge loops and non-recursive explicit
//!   stacks so deep `100K+` chains never overflow 1 MiB OS thread stacks.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use rayon::prelude::*;
use tg_backend::{
    BellmanFordResult, ColoringResult, KTrussResult, LinkPredictionMetric, MatchingResult,
    MaxFlowResult, ShortestPath, TrussEdge,
};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

// ============================================================================
// SHARED SYMMETRIC SIMPLE CSR HELPER (UNDUPED SORTED NEIGHBORS, NO SELF-LOOPS)
// ============================================================================

struct SimpleUndirCsr {
    num_nodes: usize,
    indptr: Vec<usize>,
    indices: Vec<u32>,
    weights: Vec<f32>,
}

impl SimpleUndirCsr {
    /// Build a deduplicated, self-loop-free symmetric CSR keeping the minimum edge weight
    /// (when `keep_max_weight == false`, for shortest-path / Steiner tasks) or maximum edge weight
    /// (when `keep_max_weight == true`, for maximum-weight matching).
    fn from_csr(graph: &CsrGraph, keep_max_weight: bool) -> Result<Self> {
        let n = graph.num_nodes;
        let mut raw_pairs: Vec<(u32, u32, f32)> = Vec::with_capacity(graph.num_edges() * 2);
        for u in 0..n {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            let u32_u = u as u32;
            for pos in s..e {
                let v = graph.indices[pos];
                let w = graph.weights[pos];
                if !w.is_finite() {
                    return Err(Error::InvalidArgument(
                        "graph contains non-finite (NaN/Inf) edge weight".into(),
                    ));
                }
                if u32_u == v {
                    continue;
                }
                raw_pairs.push((u32_u, v, w));
                if graph.directed {
                    raw_pairs.push((v, u32_u, w));
                }
            }
        }

        raw_pairs.par_sort_unstable_by(|a, b| {
            a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| {
                if keep_max_weight {
                    b.2.total_cmp(&a.2)
                } else {
                    a.2.total_cmp(&b.2)
                }
            })
        });

        let mut indptr = vec![0_usize; n + 1];
        let mut indices = Vec::with_capacity(raw_pairs.len());
        let mut weights = Vec::with_capacity(raw_pairs.len());

        let mut prev_uv: Option<(u32, u32)> = None;
        for (u, v, w) in raw_pairs {
            if prev_uv == Some((u, v)) {
                continue;
            }
            prev_uv = Some((u, v));
            indptr[u as usize + 1] += 1;
            indices.push(v);
            weights.push(w);
        }
        for u in 0..n {
            indptr[u + 1] += indptr[u];
        }

        Ok(Self {
            num_nodes: n,
            indptr,
            indices,
            weights,
        })
    }

    #[inline]
    fn degree(&self, u: usize) -> usize {
        self.indptr[u + 1] - self.indptr[u]
    }

    #[inline]
    fn neighbors(&self, u: usize) -> &[u32] {
        &self.indices[self.indptr[u]..self.indptr[u + 1]]
    }

    #[inline]
    fn row(&self, u: usize) -> (&[u32], &[f32]) {
        let s = self.indptr[u];
        let e = self.indptr[u + 1];
        (&self.indices[s..e], &self.weights[s..e])
    }
}

// ============================================================================
// 1. BELLMAN-FORD SHORTEST PATHS & NEGATIVE-CYCLE DETECTION (`bellman_ford`)
// ============================================================================

fn has_predecessor_cycle(pred: &[u32], visit_stamp: &mut [u32], cur_stamp: &mut u32) -> bool {
    let n = pred.len();
    for start in 0..n {
        if pred[start] == u32::MAX || visit_stamp[start] != 0 {
            continue;
        }
        *cur_stamp = cur_stamp.wrapping_add(1).max(1);
        let stamp = *cur_stamp;
        let mut curr = start;
        while curr < n && pred[curr] != u32::MAX {
            if visit_stamp[curr] == stamp {
                return true;
            }
            if visit_stamp[curr] != 0 {
                break;
            }
            visit_stamp[curr] = stamp;
            curr = pred[curr] as usize;
        }
    }
    false
}

/// Queue-optimized Bellman-Ford (SPFA + periodic $O(N)$ predecessor-cycle check) supporting
/// negative edge weights and exact reachable negative-cycle detection.
pub fn compute_bellman_ford_cpu(graph: &CsrGraph, source: u32) -> Result<BellmanFordResult> {
    let n = graph.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "bellman_ford source {} >= num_nodes {}",
            source, n
        )));
    }

    let mut dist64 = vec![f64::INFINITY; n];
    let mut pred = vec![u32::MAX; n];
    let mut in_queue = vec![false; n];
    let mut relax_count = vec![0_usize; n];
    let mut visit_stamp = vec![0_u32; n];
    let mut cur_stamp = 0_u32;
    let mut queue = VecDeque::with_capacity(256.min(n));

    dist64[source as usize] = 0.0;
    in_queue[source as usize] = true;
    queue.push_back(source);

    let mut pops_since_check = 0_usize;
    let check_interval = n.max(64);

    while let Some(u_u32) = queue.pop_front() {
        let u = u_u32 as usize;
        in_queue[u] = false;
        let du = dist64[u];
        if !du.is_finite() {
            continue;
        }

        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        for pos in s..e {
            let w_f32 = graph.weights[pos];
            if !w_f32.is_finite() {
                return Err(Error::InvalidArgument(
                    "bellman_ford encountered non-finite edge weight".into(),
                ));
            }
            let v_u32 = graph.indices[pos];
            let v = v_u32 as usize;
            let cand = du + (w_f32 as f64);
            let tol = 1e-11 * (1.0 + dist64[v].abs().min(1e18));
            if cand < dist64[v] - tol {
                if v == u {
                    return Ok(BellmanFordResult {
                        has_negative_cycle: true,
                        distances: Vec::new(),
                        predecessors: Vec::new(),
                    });
                }
                dist64[v] = cand;
                pred[v] = u_u32;
                relax_count[v] += 1;
                if relax_count[v] >= n {
                    return Ok(BellmanFordResult {
                        has_negative_cycle: true,
                        distances: Vec::new(),
                        predecessors: Vec::new(),
                    });
                }
                if !in_queue[v] {
                    in_queue[v] = true;
                    // SLF (Small Label First) heuristic speeds up sparse graphs:
                    if let Some(&front) = queue.front()
                        && cand < dist64[front as usize]
                    {
                        queue.push_front(v_u32);
                    } else {
                        queue.push_back(v_u32);
                    }
                }
            }
        }

        pops_since_check += 1;
        if pops_since_check >= check_interval {
            pops_since_check = 0;
            visit_stamp.fill(0);
            if has_predecessor_cycle(&pred, &mut visit_stamp, &mut cur_stamp) {
                return Ok(BellmanFordResult {
                    has_negative_cycle: true,
                    distances: Vec::new(),
                    predecessors: Vec::new(),
                });
            }
        }
    }

    // Source never has a predecessor on the shortest-path tree unless a negative cycle reached it:
    if pred[source as usize] != u32::MAX {
        if dist64[source as usize] < -1e-11 {
            return Ok(BellmanFordResult {
                has_negative_cycle: true,
                distances: Vec::new(),
                predecessors: Vec::new(),
            });
        }
        pred[source as usize] = u32::MAX;
    }

    let distances = dist64
        .into_iter()
        .map(|d| {
            if d.is_finite() {
                d as f32
            } else {
                f32::INFINITY
            }
        })
        .collect();

    Ok(BellmanFordResult {
        has_negative_cycle: false,
        distances,
        predecessors: pred,
    })
}

/// Out-of-Core Bellman-Ford streaming passes over [`DiskGraphCatalog`] (`< 1 MB` topology RAM).
pub fn compute_bellman_ford_ooc_stream(
    catalog: &DiskGraphCatalog,
    source: u32,
) -> Result<BellmanFordResult> {
    let n = catalog.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "bellman_ford source {} >= num_nodes {}",
            source, n
        )));
    }
    let mut dist64 = vec![f64::INFINITY; n];
    let mut pred = vec![u32::MAX; n];
    dist64[source as usize] = 0.0;

    for pass in 0..=n {
        let mut any_relaxed = false;
        catalog.stream_chunks_ping_pong(|chunk| {
            for local_u in 0..chunk.num_nodes {
                let u = chunk.start_node + local_u;
                let du = dist64[u];
                if !du.is_finite() {
                    continue;
                }
                let s = chunk.indptr[local_u] as usize;
                let e = chunk.indptr[local_u + 1] as usize;
                for pos in s..e {
                    let w = chunk.weights[pos];
                    if !w.is_finite() {
                        return Err(Error::InvalidArgument(
                            "bellman_ford encountered non-finite edge weight".into(),
                        ));
                    }
                    let v = chunk.indices[pos] as usize;
                    let cand = du + (w as f64);
                    let tol = 1e-11 * (1.0 + dist64[v].abs().min(1e18));
                    if cand < dist64[v] - tol {
                        dist64[v] = cand;
                        pred[v] = u as u32;
                        any_relaxed = true;
                    }
                }
            }
            Ok(())
        })?;

        if !any_relaxed {
            pred[source as usize] = u32::MAX;
            let distances = dist64
                .into_iter()
                .map(|d| {
                    if d.is_finite() {
                        d as f32
                    } else {
                        f32::INFINITY
                    }
                })
                .collect();
            return Ok(BellmanFordResult {
                has_negative_cycle: false,
                distances,
                predecessors: pred,
            });
        }
        if pass == n {
            return Ok(BellmanFordResult {
                has_negative_cycle: true,
                distances: Vec::new(),
                predecessors: Vec::new(),
            });
        }
    }

    Ok(BellmanFordResult {
        has_negative_cycle: true,
        distances: Vec::new(),
        predecessors: Vec::new(),
    })
}

// ============================================================================
// 2. YEN'S K-SHORTEST LOOPLESS PATHS (`k_shortest_paths`)
// ============================================================================

#[derive(Clone, Copy)]
struct HeapEntry64 {
    cost: f64,
    node: u32,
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

// ============================================================================
// 3. ITERATIVE NON-RECURSIVE CYCLE EXTRACTION (`find_cycle`)
// ============================================================================

/// Non-recursive DFS cycle finder supporting both directed and undirected [`CsrGraph`]s.
///
/// Returns `Ok(Some(cycle_nodes))` where consecutive vertices form a valid simple cycle
/// (`cycle[0] -> ... -> cycle[L-1] -> cycle[0]`), or `Ok(None)` if acyclic.
pub fn compute_find_cycle_cpu(graph: &CsrGraph, source: Option<u32>) -> Result<Option<Vec<u32>>> {
    let n = graph.num_nodes;
    if let Some(s) = source
        && (s as usize) >= n
    {
        return Err(Error::InvalidArgument(format!(
            "find_cycle source {} >= num_nodes {}",
            s, n
        )));
    }
    if n == 0 || graph.num_edges() == 0 {
        return Ok(None);
    }

    // Fast O(N + |E|) self-loop check when scanning whole graph (or from `source` during DFS):
    let mut color = vec![0_u8; n]; // 0 = unvisited, 1 = on_stack, 2 = finished
    let mut parent = vec![u32::MAX; n];

    let roots: Box<dyn Iterator<Item = u32>> = match source {
        Some(s) => Box::new(std::iter::once(s)),
        None => Box::new(0..(n as u32)),
    };

    if graph.directed {
        let mut stack: Vec<(u32, usize)> = Vec::with_capacity(256.min(n));
        for root in roots {
            if color[root as usize] != 0 {
                continue;
            }
            color[root as usize] = 1;
            parent[root as usize] = u32::MAX;
            stack.push((root, graph.indptr[root as usize] as usize));

            while let Some((u_u32, edge_pos)) = stack.last_mut() {
                let u = *u_u32 as usize;
                let end_pos = graph.indptr[u + 1] as usize;
                if *edge_pos < end_pos {
                    let v_u32 = graph.indices[*edge_pos];
                    *edge_pos += 1;
                    let v = v_u32 as usize;
                    if v == u {
                        return Ok(Some(vec![u as u32]));
                    }
                    match color[v] {
                        0 => {
                            color[v] = 1;
                            parent[v] = u as u32;
                            stack.push((v_u32, graph.indptr[v] as usize));
                        }
                        1 => {
                            let mut cycle = Vec::new();
                            let mut cur = u as u32;
                            while cur != u32::MAX {
                                cycle.push(cur);
                                if cur == v_u32 {
                                    break;
                                }
                                cur = parent[cur as usize];
                            }
                            cycle.reverse();
                            return Ok(Some(cycle));
                        }
                        _ => {}
                    }
                } else {
                    color[u] = 2;
                    stack.pop();
                }
            }
        }
    } else {
        // Frame: (u, current_edge_pos, parent_node, skipped_parent_tree_edge)
        let mut stack: Vec<(u32, usize, u32, bool)> = Vec::with_capacity(256.min(n));
        for root in roots {
            if color[root as usize] != 0 {
                continue;
            }
            color[root as usize] = 1;
            parent[root as usize] = u32::MAX;
            stack.push((root, graph.indptr[root as usize] as usize, u32::MAX, false));

            while let Some((u_u32, edge_pos, p_u32, skipped_parent)) = stack.last_mut() {
                let u = *u_u32 as usize;
                let p_copy = *p_u32;
                let end_pos = graph.indptr[u + 1] as usize;
                if *edge_pos < end_pos {
                    let v_u32 = graph.indices[*edge_pos];
                    *edge_pos += 1;
                    let v = v_u32 as usize;
                    if v == u {
                        return Ok(Some(vec![u as u32]));
                    }
                    if v_u32 == p_copy && !*skipped_parent {
                        *skipped_parent = true;
                        continue;
                    }
                    match color[v] {
                        0 => {
                            color[v] = 1;
                            parent[v] = u as u32;
                            stack.push((v_u32, graph.indptr[v] as usize, u as u32, false));
                        }
                        1 => {
                            let mut cycle = Vec::new();
                            let mut cur = u as u32;
                            while cur != u32::MAX {
                                cycle.push(cur);
                                if cur == v_u32 {
                                    break;
                                }
                                cur = parent[cur as usize];
                            }
                            cycle.reverse();
                            return Ok(Some(cycle));
                        }
                        _ => {}
                    }
                } else {
                    color[u] = 2;
                    stack.pop();
                }
            }
        }
    }

    Ok(None)
}

// ============================================================================
// 4. DINIC MAXIMUM S-T FLOW & MINIMUM CUT (`max_flow`)
// ============================================================================

/// Non-recursive Dinic's blocking-flow algorithm over a flat contiguous residual CSR.
pub fn compute_max_flow_cpu(graph: &CsrGraph, source: u32, sink: u32) -> Result<MaxFlowResult> {
    let n = graph.num_nodes;
    if (source as usize) >= n || (sink as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "max_flow endpoints ({}, {}) exceed num_nodes {}",
            source, sink, n
        )));
    }
    if source == sink {
        return Err(Error::InvalidArgument(
            "max_flow source and sink must be distinct vertices".into(),
        ));
    }

    // Coalesce parallel edges and validate finite non-negative capacities:
    let mut coalesced: Vec<(u32, u32, f64)> = Vec::with_capacity(graph.num_edges());
    for u in 0..n {
        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        let u_u32 = u as u32;
        let mut prev_v: Option<u32> = None;
        for pos in s..e {
            let w = graph.weights[pos];
            if !w.is_finite() || w < 0.0 {
                return Err(Error::InvalidArgument(
                    "max_flow requires finite non-negative edge capacities".into(),
                ));
            }
            let v = graph.indices[pos];
            if v == u_u32 || w == 0.0 {
                continue;
            }
            if prev_v == Some(v)
                && let Some(last) = coalesced.last_mut()
            {
                last.2 += w as f64;
            } else {
                prev_v = Some(v);
                coalesced.push((u_u32, v, w as f64));
            }
        }
    }

    // Build flat residual CSR (`2 * coalesced.len()` arcs):
    let mut deg = vec![0_usize; n];
    for &(u, v, _) in &coalesced {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
    }
    let mut res_indptr = vec![0_usize; n + 1];
    for u in 0..n {
        res_indptr[u + 1] = res_indptr[u] + deg[u];
    }
    let total_arcs = res_indptr[n];
    let mut res_to = vec![0_u32; total_arcs];
    let mut res_rev = vec![0_usize; total_arcs];
    let mut res_cap = vec![0.0_f64; total_arcs];
    let mut cursor = res_indptr[..n].to_vec();

    for (u, v, c) in coalesced {
        let fwd_idx = cursor[u as usize];
        cursor[u as usize] += 1;
        let rev_idx = cursor[v as usize];
        cursor[v as usize] += 1;

        res_to[fwd_idx] = v;
        res_rev[fwd_idx] = rev_idx;
        res_cap[fwd_idx] = c;

        res_to[rev_idx] = u;
        res_rev[rev_idx] = fwd_idx;
        res_cap[rev_idx] = 0.0;
    }

    const CAP_EPS: f64 = 1e-12;
    let mut level = vec![-1_i32; n];
    let mut bfs_q = Vec::<u32>::with_capacity(n);
    let mut cur_arc = vec![0_usize; n];
    let mut path_nodes = Vec::<u32>::with_capacity(256.min(n));
    let mut path_arcs = Vec::<usize>::with_capacity(256.min(n));
    let mut total_flow = 0.0_f64;

    loop {
        // 1. Build level graph via BFS from `source`:
        level.fill(-1);
        bfs_q.clear();
        level[source as usize] = 0;
        bfs_q.push(source);
        let mut head = 0_usize;
        while head < bfs_q.len() {
            let u = bfs_q[head] as usize;
            head += 1;
            let lu = level[u];
            if u == sink as usize {
                continue;
            }
            for arc in res_indptr[u]..res_indptr[u + 1] {
                if res_cap[arc] > CAP_EPS {
                    let v = res_to[arc] as usize;
                    if level[v] < 0 {
                        level[v] = lu + 1;
                        bfs_q.push(v as u32);
                    }
                }
            }
        }

        if level[sink as usize] < 0 {
            break;
        }

        // 2. Non-recursive blocking-flow augmentation with current-arc pointer advancement:
        cur_arc.copy_from_slice(&res_indptr[..n]);
        path_nodes.clear();
        path_arcs.clear();
        path_nodes.push(source);

        while let Some(&u_u32) = path_nodes.last() {
            if u_u32 == sink {
                // Find bottleneck capacity along `path_arcs`:
                let mut pushed = f64::INFINITY;
                let mut bottleneck_depth = 0_usize;
                for (depth, &arc) in path_arcs.iter().enumerate() {
                    if res_cap[arc] < pushed {
                        pushed = res_cap[arc];
                        bottleneck_depth = depth;
                    }
                }
                for &arc in &path_arcs {
                    res_cap[arc] -= pushed;
                    let r = res_rev[arc];
                    res_cap[r] += pushed;
                }
                total_flow += pushed;
                // Backtrack directly to the tail of the earliest saturated bottleneck arc:
                path_nodes.truncate(bottleneck_depth + 1);
                path_arcs.truncate(bottleneck_depth);
                continue;
            }

            let u = u_u32 as usize;
            let end_arc = res_indptr[u + 1];
            let mut advanced = false;
            while cur_arc[u] < end_arc {
                let arc = cur_arc[u];
                let v_u32 = res_to[arc];
                let v = v_u32 as usize;
                if res_cap[arc] > CAP_EPS && level[v] == level[u] + 1 {
                    path_nodes.push(v_u32);
                    path_arcs.push(arc);
                    advanced = true;
                    break;
                }
                cur_arc[u] += 1;
            }

            if !advanced {
                // Dead-end vertex in this level graph; prune it and step back:
                level[u] = -1;
                path_nodes.pop();
                if let Some(_prev_arc) = path_arcs.pop()
                    && let Some(&prev_u) = path_nodes.last()
                {
                    cur_arc[prev_u as usize] += 1;
                }
            }
        }
    }

    let source_partition: Vec<bool> = level.into_iter().map(|l| l >= 0).collect();
    Ok(MaxFlowResult {
        max_flow: total_flow,
        source_partition,
    })
}

// ============================================================================
// 5. WANG-CHENG BIN-SORT K-TRUSS DECOMPOSITION (`k_truss`)
// ============================================================================

/// Exact $O(|E|^{1.5})$ triangle-support edge peeling (`k_truss`) over sorted symmetric CSR
/// with direct $O(1)$ slot-to-edge-ID cross-indexing (zero HashMaps and zero binary searches).
pub fn compute_k_truss_cpu(graph: &CsrGraph) -> Result<KTrussResult> {
    let sym = SimpleUndirCsr::from_csr(graph, false)?;
    let n = sym.num_nodes;
    let m = sym.indices.len() / 2;
    if m == 0 {
        return Ok(KTrussResult {
            max_truss: 0,
            edges: Vec::new(),
        });
    }

    // Assign canonical undirected edge IDs `0..m` to `(u < v)` pairs and cross-link both symmetric slots:
    let mut canon_edges: Vec<(u32, u32)> = Vec::with_capacity(m);
    let mut slot_edge_id = vec![0_usize; sym.indices.len()];
    // Temporary per-vertex cursor tracking where reverse `(v > u)` slots sit:
    let mut rev_cursor = sym.indptr[..n].to_vec();

    for u in 0..n {
        let u_u32 = u as u32;
        for pos in sym.indptr[u]..sym.indptr[u + 1] {
            let v_u32 = sym.indices[pos];
            if u_u32 < v_u32 {
                let eid = canon_edges.len();
                canon_edges.push((u_u32, v_u32));
                slot_edge_id[pos] = eid;
                // Because `u` increases monotonically and `v`'s row is sorted ascending,
                // the matching `(v -> u)` entry in `v`'s row is the exact next slot `rev_cursor[v]`!
                let v = v_u32 as usize;
                let rpos = rev_cursor[v];
                slot_edge_id[rpos] = eid;
                rev_cursor[v] += 1;
            }
        }
    }

    // Parallel initial triangle support count `sup[eid]` via sorted two-pointer intersection:
    let mut sup: Vec<usize> = canon_edges
        .par_iter()
        .map(|&(u_u32, v_u32)| {
            let row_u = sym.neighbors(u_u32 as usize);
            let row_v = sym.neighbors(v_u32 as usize);
            let (mut i, mut j) = (0_usize, 0_usize);
            let mut cnt = 0_usize;
            while i < row_u.len() && j < row_v.len() {
                match row_u[i].cmp(&row_v[j]) {
                    Ordering::Equal => {
                        cnt += 1;
                        i += 1;
                        j += 1;
                    }
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                }
            }
            cnt
        })
        .collect();

    let max_sup = sup.iter().copied().max().unwrap_or(0);
    let mut bin_counts = vec![0_usize; max_sup + 1];
    for &s in &sup {
        bin_counts[s] += 1;
    }
    let mut bin_start = vec![0_usize; max_sup + 1];
    let mut start = 0_usize;
    for s in 0..=max_sup {
        bin_start[s] = start;
        start += bin_counts[s];
    }

    let mut order = vec![0_usize; m];
    let mut pos_in_order = vec![0_usize; m];
    let mut write_ptr = bin_start.clone();
    for (eid, &s) in sup.iter().enumerate() {
        let p = write_ptr[s];
        order[p] = eid;
        pos_in_order[eid] = p;
        write_ptr[s] += 1;
    }

    let mut alive = vec![true; m];
    let mut max_peeled_sup = 0_usize;

    let dec_support = |target_eid: usize,
                       cur_k: usize,
                       sup: &mut [usize],
                       bin_start: &mut [usize],
                       order: &mut [usize],
                       pos_in_order: &mut [usize]| {
        let s = sup[target_eid];
        if s > cur_k {
            let pe = pos_in_order[target_eid];
            let pw = bin_start[s];
            let swap_eid = order[pw];
            if target_eid != swap_eid {
                order[pe] = swap_eid;
                order[pw] = target_eid;
                pos_in_order[swap_eid] = pe;
                pos_in_order[target_eid] = pw;
            }
            bin_start[s] += 1;
            sup[target_eid] = s - 1;
        }
    };

    for idx in 0..m {
        let eid = order[idx];
        let cur_s = sup[eid];
        if cur_s > max_peeled_sup {
            max_peeled_sup = cur_s;
        }
        alive[eid] = false;

        let (u_u32, v_u32) = canon_edges[eid];
        let u = u_u32 as usize;
        let v = v_u32 as usize;
        let (mut pu, eu) = (sym.indptr[u], sym.indptr[u + 1]);
        let (mut pv, ev) = (sym.indptr[v], sym.indptr[v + 1]);

        while pu < eu && pv < ev {
            match sym.indices[pu].cmp(&sym.indices[pv]) {
                Ordering::Equal => {
                    let e_uw = slot_edge_id[pu];
                    let e_vw = slot_edge_id[pv];
                    if alive[e_uw] && alive[e_vw] {
                        dec_support(
                            e_uw,
                            cur_s,
                            &mut sup,
                            &mut bin_start,
                            &mut order,
                            &mut pos_in_order,
                        );
                        dec_support(
                            e_vw,
                            cur_s,
                            &mut sup,
                            &mut bin_start,
                            &mut order,
                            &mut pos_in_order,
                        );
                    }
                    pu += 1;
                    pv += 1;
                }
                Ordering::Less => pu += 1,
                Ordering::Greater => pv += 1,
            }
        }
    }

    let edges: Vec<TrussEdge> = canon_edges
        .into_iter()
        .zip(sup)
        .map(|((src, dst), s)| TrussEdge {
            src,
            dst,
            trussness: (s + 2) as u32,
        })
        .collect();

    Ok(KTrussResult {
        max_truss: (max_peeled_sup + 2) as u32,
        edges,
    })
}

// ============================================================================
// 6. WELSH-POWELL BITSET GREEDY VERTEX COLORING (`greedy_coloring`)
// ============================================================================

/// Degree-descending Welsh-Powell greedy graph coloring using a reusable 64-bit word bitset.
pub fn compute_greedy_coloring_cpu(graph: &CsrGraph) -> Result<ColoringResult> {
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(ColoringResult {
            num_colors: 0,
            colors: Vec::new(),
        });
    }

    let sym = SimpleUndirCsr::from_csr(graph, false)?;
    let mut vertices: Vec<u32> = (0..(n as u32)).collect();
    vertices.par_sort_unstable_by(|&a, &b| {
        sym.degree(b as usize)
            .cmp(&sym.degree(a as usize))
            .then_with(|| a.cmp(&b))
    });

    let mut colors = vec![u32::MAX; n];
    let mut forbidden_words = vec![0_u64; (n / 64) + 2];
    let mut touched_words = Vec::<usize>::with_capacity(64);
    let mut max_color_plus_one = 0_u32;

    for u_u32 in vertices {
        let u = u_u32 as usize;
        for &v_u32 in sym.neighbors(u) {
            let c = colors[v_u32 as usize];
            if c != u32::MAX {
                let w_idx = (c as usize) >> 6;
                if forbidden_words[w_idx] == 0 {
                    touched_words.push(w_idx);
                }
                forbidden_words[w_idx] |= 1_u64 << (c & 63);
            }
        }

        let mut chosen = 0_u32;
        for (w_idx, &word) in forbidden_words.iter().enumerate() {
            if word != u64::MAX {
                let bit = (!word).trailing_zeros();
                chosen = ((w_idx as u32) << 6) + bit;
                break;
            }
        }
        colors[u] = chosen;
        if chosen + 1 > max_color_plus_one {
            max_color_plus_one = chosen + 1;
        }

        for w_idx in touched_words.drain(..) {
            forbidden_words[w_idx] = 0;
        }
    }

    Ok(ColoringResult {
        num_colors: max_color_plus_one,
        colors,
    })
}

// ============================================================================
// 7. PARALLEL SORTED-CSR PAIRWISE LINK PREDICTION (`link_prediction`)
// ============================================================================

/// Evaluate neighborhood link-prediction scores (`CommonNeighbors`, `Jaccard`, `AdamicAdar`,
/// `ResourceAllocation`) across `pairs` in parallel over sorted simple undirected CSR rows.
pub fn compute_link_prediction_cpu_rayon(
    graph: &CsrGraph,
    pairs: &[(u32, u32)],
    metric: LinkPredictionMetric,
) -> Result<Vec<f32>> {
    let n = graph.num_nodes;
    for &(u, v) in pairs {
        if (u as usize) >= n || (v as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "link_prediction pair ({}, {}) exceeds num_nodes {}",
                u, v, n
            )));
        }
    }
    if pairs.is_empty() {
        return Ok(Vec::new());
    }

    let sym = SimpleUndirCsr::from_csr(graph, false)?;
    let node_factor: Vec<f64> = match metric {
        LinkPredictionMetric::AdamicAdar => (0..n)
            .map(|w| {
                let d = sym.degree(w);
                if d > 1 { 1.0 / (d as f64).ln() } else { 0.0 }
            })
            .collect(),
        LinkPredictionMetric::ResourceAllocation => (0..n)
            .map(|w| {
                let d = sym.degree(w);
                if d > 0 { 1.0 / (d as f64) } else { 0.0 }
            })
            .collect(),
        LinkPredictionMetric::CommonNeighbors | LinkPredictionMetric::Jaccard => Vec::new(),
    };

    let scores: Vec<f32> = pairs
        .par_iter()
        .map(|&(u_u32, v_u32)| {
            let row_u = sym.neighbors(u_u32 as usize);
            let row_v = sym.neighbors(v_u32 as usize);
            if row_u.is_empty() || row_v.is_empty() {
                return 0.0_f32;
            }
            let (mut i, mut j) = (0_usize, 0_usize);
            let mut common_cnt = 0_usize;
            let mut weighted_sum = 0.0_f64;

            while i < row_u.len() && j < row_v.len() {
                match row_u[i].cmp(&row_v[j]) {
                    Ordering::Equal => {
                        let w = row_u[i] as usize;
                        common_cnt += 1;
                        if !node_factor.is_empty() {
                            weighted_sum += node_factor[w];
                        }
                        i += 1;
                        j += 1;
                    }
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                }
            }

            match metric {
                LinkPredictionMetric::CommonNeighbors => common_cnt as f32,
                LinkPredictionMetric::Jaccard => {
                    let union = row_u.len() + row_v.len() - common_cnt;
                    if union > 0 {
                        (common_cnt as f64 / union as f64) as f32
                    } else {
                        0.0
                    }
                }
                LinkPredictionMetric::AdamicAdar | LinkPredictionMetric::ResourceAllocation => {
                    weighted_sum as f32
                }
            }
        })
        .collect();

    Ok(scores)
}

// ============================================================================
// 8. EDMONDS BLOSSOM MAXIMUM-WEIGHT GENERAL-GRAPH MATCHING (`max_weight_matching`)
// ============================================================================

const NONE: usize = usize::MAX;

struct BlossomSolver {
    n: usize,
    m: usize,
    max_cardinality: bool,
    ew: Vec<f64>,
    endp: Vec<usize>,
    neighbend: Vec<Vec<usize>>,
    mate: Vec<usize>,
    label: Vec<u8>,
    label_end: Vec<usize>,
    in_blossom: Vec<usize>,
    blossom_parent: Vec<usize>,
    blossom_childs: Vec<Vec<usize>>,
    blossom_base: Vec<usize>,
    blossom_endps: Vec<Vec<usize>>,
    best_edge: Vec<usize>,
    blossom_best_edges: Vec<Vec<usize>>,
    unused_blossoms: Vec<usize>,
    dual_var: Vec<f64>,
    allow_edge: Vec<bool>,
    queue: VecDeque<usize>,
    eps: f64,
}

impl BlossomSolver {
    fn new(n: usize, edges: &[(usize, usize, f64)], max_cardinality: bool) -> Self {
        let m = edges.len();
        let mut ew = Vec::with_capacity(m);
        let mut endp = Vec::with_capacity(2 * m);
        let mut neighbend = vec![Vec::new(); n];
        let mut max_weight = 0.0_f64;
        let mut max_abs = 1.0_f64;

        for (k, &(u, v, w)) in edges.iter().enumerate() {
            ew.push(w);
            endp.push(u);
            endp.push(v);
            neighbend[u].push(2 * k + 1);
            neighbend[v].push(2 * k);
            if w > max_weight {
                max_weight = w;
            }
            if w.abs() > max_abs {
                max_abs = w.abs();
            }
        }

        let mut blossom_base = vec![NONE; 2 * n];
        for (v, slot) in blossom_base.iter_mut().enumerate().take(n) {
            *slot = v;
        }
        let mut dual_var = vec![0.0_f64; 2 * n];
        for slot in dual_var.iter_mut().take(n) {
            *slot = max_weight;
        }

        Self {
            n,
            m,
            max_cardinality,
            ew,
            endp,
            neighbend,
            mate: vec![NONE; n],
            label: vec![0; 2 * n],
            label_end: vec![NONE; 2 * n],
            in_blossom: (0..n).collect(),
            blossom_parent: vec![NONE; 2 * n],
            blossom_childs: vec![Vec::new(); 2 * n],
            blossom_base,
            blossom_endps: vec![Vec::new(); 2 * n],
            best_edge: vec![NONE; 2 * n],
            blossom_best_edges: vec![Vec::new(); 2 * n],
            unused_blossoms: (n..(2 * n)).collect(),
            dual_var,
            allow_edge: vec![false; m],
            queue: VecDeque::with_capacity(n),
            eps: 1e-10 * max_abs,
        }
    }

    #[inline]
    fn slack(&self, k: usize) -> f64 {
        let v = self.endp[2 * k];
        let w = self.endp[2 * k + 1];
        self.dual_var[v] + self.dual_var[w] - 2.0 * self.ew[k]
    }

    fn blossom_leaves(&self, b: usize, out: &mut Vec<usize>) {
        if b < self.n {
            out.push(b);
            return;
        }
        let mut stack = vec![b];
        while let Some(cur) = stack.pop() {
            if cur < self.n {
                out.push(cur);
            } else {
                for &ch in self.blossom_childs[cur].iter().rev() {
                    stack.push(ch);
                }
            }
        }
    }

    fn assign_label(&mut self, w: usize, t: u8, p: usize) {
        let b = self.in_blossom[w];
        self.label[w] = t;
        self.label[b] = t;
        self.label_end[w] = p;
        self.label_end[b] = p;
        self.best_edge[w] = NONE;
        self.best_edge[b] = NONE;
        if t == 1 {
            let mut leaves = Vec::new();
            self.blossom_leaves(b, &mut leaves);
            for v in leaves {
                self.queue.push_back(v);
            }
        } else if t == 2 {
            let base = self.blossom_base[b];
            let mp = self.mate[base];
            let partner = self.endp[mp];
            self.assign_label(partner, 1, mp ^ 1);
        }
    }

    fn scan_blossom(&mut self, mut v: usize, mut w: usize) -> usize {
        let mut path = Vec::new();
        let mut base = NONE;
        while v != NONE || w != NONE {
            if v == NONE {
                std::mem::swap(&mut v, &mut w);
            }
            let b = self.in_blossom[v];
            if (self.label[b] & 4) != 0 {
                base = self.blossom_base[b];
                break;
            }
            path.push(b);
            self.label[b] = 5;
            if self.label_end[b] == NONE {
                v = NONE;
            } else {
                let t_vert = self.endp[self.label_end[b]];
                let tb = self.in_blossom[t_vert];
                v = self.endp[self.label_end[tb]];
            }
            if w != NONE {
                std::mem::swap(&mut v, &mut w);
            }
        }
        for b in path {
            self.label[b] = 1;
        }
        base
    }

    fn add_blossom(&mut self, base: usize, k: usize) {
        let mut v = self.endp[2 * k];
        let mut w = self.endp[2 * k + 1];
        let bb = self.in_blossom[base];
        let mut bv = self.in_blossom[v];
        let mut bw = self.in_blossom[w];

        let Some(b) = self.unused_blossoms.pop() else {
            return;
        };
        self.blossom_base[b] = base;
        self.blossom_parent[b] = NONE;
        self.blossom_parent[bb] = b;

        let mut path1 = Vec::new();
        let mut endps1 = Vec::new();
        while bv != bb {
            self.blossom_parent[bv] = b;
            path1.push(bv);
            let le = self.label_end[bv];
            endps1.push(le);
            v = self.endp[le];
            bv = self.in_blossom[v];
        }

        let mut path2 = Vec::new();
        let mut endps2 = Vec::new();
        while bw != bb {
            self.blossom_parent[bw] = b;
            path2.push(bw);
            let le = self.label_end[bw];
            endps2.push(le ^ 1);
            w = self.endp[le];
            bw = self.in_blossom[w];
        }

        let mut childs = Vec::with_capacity(1 + path1.len() + path2.len());
        childs.push(bb);
        for &ch in path1.iter().rev() {
            childs.push(ch);
        }
        childs.extend_from_slice(&path2);

        let mut endps = Vec::with_capacity(endps1.len() + 1 + endps2.len());
        for &ep in endps1.iter().rev() {
            endps.push(ep);
        }
        endps.push(2 * k);
        endps.extend_from_slice(&endps2);

        self.blossom_childs[b] = childs;
        self.blossom_endps[b] = endps;
        self.label[b] = 1;
        self.label_end[b] = self.label_end[bb];
        self.dual_var[b] = 0.0;

        let mut leaves = Vec::new();
        self.blossom_leaves(b, &mut leaves);
        for u in leaves {
            if self.label[self.in_blossom[u]] == 2 {
                self.queue.push_back(u);
            }
            self.in_blossom[u] = b;
        }

        // Compute best external edge per neighbor blossom:
        let mut best_edge_to = vec![NONE; 2 * self.n];
        let mut touched_nb = Vec::new();
        let childs_snapshot = self.blossom_childs[b].clone();
        for bv_ch in childs_snapshot {
            let candidates: Vec<usize> = if self.blossom_best_edges[bv_ch].is_empty() {
                let mut ch_leaves = Vec::new();
                self.blossom_leaves(bv_ch, &mut ch_leaves);
                let mut c = Vec::new();
                for u in ch_leaves {
                    for &p in &self.neighbend[u] {
                        c.push(p >> 1);
                    }
                }
                c
            } else {
                std::mem::take(&mut self.blossom_best_edges[bv_ch])
            };

            for ke in candidates {
                let i = self.endp[2 * ke];
                let j = self.endp[2 * ke + 1];
                let mut bj = self.in_blossom[j];
                if bj == b {
                    bj = self.in_blossom[i];
                }
                if bj != b && self.label[bj] == 1 {
                    let cur = best_edge_to[bj];
                    if cur == NONE || self.slack(ke) < self.slack(cur) {
                        if cur == NONE {
                            touched_nb.push(bj);
                        }
                        best_edge_to[bj] = ke;
                    }
                }
            }
            self.best_edge[bv_ch] = NONE;
        }

        let mut b_best_list = Vec::with_capacity(touched_nb.len());
        let mut overall_best = NONE;
        for bj in touched_nb {
            let ke = best_edge_to[bj];
            if ke != NONE {
                b_best_list.push(ke);
                if overall_best == NONE || self.slack(ke) < self.slack(overall_best) {
                    overall_best = ke;
                }
            }
        }
        self.blossom_best_edges[b] = b_best_list;
        self.best_edge[b] = overall_best;
    }

    fn expand_blossom(&mut self, b: usize, endstage: bool) {
        let childs = std::mem::take(&mut self.blossom_childs[b]);
        let endps = std::mem::take(&mut self.blossom_endps[b]);
        let num_ch = childs.len();

        for &s in &childs {
            self.blossom_parent[s] = NONE;
            if s < self.n {
                self.in_blossom[s] = s;
            } else if endstage && self.dual_var[s] <= self.eps {
                self.expand_blossom(s, endstage);
            } else {
                let mut leaves = Vec::new();
                self.blossom_leaves(s, &mut leaves);
                for v in leaves {
                    self.in_blossom[v] = s;
                }
            }
        }

        if !endstage && self.label[b] == 2 {
            let entry_child = self.in_blossom[self.endp[self.label_end[b] ^ 1]];
            let mut j = childs.iter().position(|&x| x == entry_child).unwrap_or(0);
            let (jstep, endptrick): (isize, usize) = if (j & 1) != 0 { (1, 0) } else { (-1, 1) };
            let mut p = self.label_end[b];
            while j != 0 {
                self.label[self.endp[p ^ 1]] = 0;
                let idx_ep = if jstep == 1 {
                    j.wrapping_sub(endptrick) % num_ch
                } else {
                    (j + num_ch - 1) % num_ch
                };
                self.label[self.endp[endps[idx_ep] ^ endptrick ^ 1]] = 0;
                self.assign_label(self.endp[p ^ 1], 2, p);
                let allow_ep = if jstep == 1 {
                    j
                } else {
                    (j + num_ch - 1) % num_ch
                };
                self.allow_edge[endps[allow_ep] >> 1] = true;
                j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;

                let next_ep = if jstep == 1 {
                    j
                } else {
                    (j + num_ch - 1) % num_ch
                };
                p = endps[next_ep] ^ endptrick;
                self.allow_edge[p >> 1] = true;
                j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            }

            let mut bv = childs[j];
            self.label[self.endp[p ^ 1]] = 2;
            self.label[bv] = 2;
            self.label_end[self.endp[p ^ 1]] = p;
            self.label_end[bv] = p;
            self.best_edge[bv] = NONE;

            j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            while childs[j] != entry_child {
                bv = childs[j];
                if self.label[bv] == 1 {
                    j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
                    continue;
                }
                let mut leaves = Vec::new();
                self.blossom_leaves(bv, &mut leaves);
                let mut chosen_v = leaves.first().copied().unwrap_or(0);
                for &cand_v in &leaves {
                    if self.label[cand_v] != 0 {
                        chosen_v = cand_v;
                        break;
                    }
                }
                if self.label[chosen_v] != 0 {
                    self.label[chosen_v] = 0;
                    self.label[self.endp[self.mate[self.blossom_base[bv]]]] = 0;
                    let prev_le = self.label_end[chosen_v];
                    self.assign_label(chosen_v, 2, prev_le);
                }
                j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            }
        }

        self.label[b] = 0;
        self.label_end[b] = NONE;
        self.blossom_base[b] = NONE;
        self.blossom_best_edges[b].clear();
        self.best_edge[b] = NONE;
        self.unused_blossoms.push(b);
    }

    fn augment_blossom(&mut self, b: usize, v: usize) {
        let mut t = v;
        while self.blossom_parent[t] != b {
            t = self.blossom_parent[t];
        }
        if t >= self.n {
            self.augment_blossom(t, v);
        }

        let num_ch = self.blossom_childs[b].len();
        let i = self.blossom_childs[b]
            .iter()
            .position(|&x| x == t)
            .unwrap_or(0);
        let mut j = i;
        let (jstep, endptrick): (isize, usize) = if (i & 1) != 0 { (1, 0) } else { (-1, 1) };

        while j != 0 {
            j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            let t1 = self.blossom_childs[b][j];
            let ep_idx = if jstep == 1 {
                j
            } else {
                (j + num_ch - 1) % num_ch
            };
            let p = self.blossom_endps[b][ep_idx] ^ endptrick;
            if t1 >= self.n {
                self.augment_blossom(t1, self.endp[p]);
            }
            j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            let t2 = self.blossom_childs[b][j];
            if t2 >= self.n {
                self.augment_blossom(t2, self.endp[p ^ 1]);
            }
            self.mate[self.endp[p]] = p ^ 1;
            self.mate[self.endp[p ^ 1]] = p;
        }

        self.blossom_childs[b].rotate_left(i);
        self.blossom_endps[b].rotate_left(i);
        self.blossom_base[b] = self.blossom_base[self.blossom_childs[b][0]];
    }

    fn augment_matching(&mut self, k: usize) {
        let v = self.endp[2 * k];
        let w = self.endp[2 * k + 1];
        for &(mut s, mut p) in &[(v, 2 * k + 1), (w, 2 * k)] {
            loop {
                let bs = self.in_blossom[s];
                if bs >= self.n {
                    self.augment_blossom(bs, s);
                }
                self.mate[s] = p;
                if self.label_end[bs] == NONE {
                    break;
                }
                let t = self.endp[self.label_end[bs]];
                let bt = self.in_blossom[t];
                s = self.endp[self.label_end[bt]];
                let j = self.endp[self.label_end[bt] ^ 1];
                if bt >= self.n {
                    self.augment_blossom(bt, j);
                }
                self.mate[j] = self.label_end[bt];
                p = self.label_end[bt] ^ 1;
            }
        }
    }

    fn solve(mut self) -> Vec<usize> {
        for _stage in 0..self.n {
            self.label.fill(0);
            self.best_edge.fill(NONE);
            for b in self.n..(2 * self.n) {
                self.blossom_best_edges[b].clear();
            }
            self.allow_edge.fill(false);
            self.queue.clear();

            for v in 0..self.n {
                if self.mate[v] == NONE && self.label[self.in_blossom[v]] == 0 {
                    self.assign_label(v, 1, NONE);
                }
            }

            let mut augmented = false;
            loop {
                while let Some(v) = self.queue.pop_front() {
                    if self.label[self.in_blossom[v]] != 1 {
                        continue;
                    }
                    let neighs = self.neighbend[v].clone();
                    for p in neighs {
                        let k = p >> 1;
                        let w = self.endp[p];
                        if self.in_blossom[v] == self.in_blossom[w] {
                            continue;
                        }
                        let mut kslack = 0.0;
                        if !self.allow_edge[k] {
                            kslack = self.slack(k);
                            if kslack <= self.eps {
                                self.allow_edge[k] = true;
                            }
                        }
                        if self.allow_edge[k] {
                            if self.label[self.in_blossom[w]] == 0 {
                                self.assign_label(w, 2, p ^ 1);
                            } else if self.label[self.in_blossom[w]] == 1 {
                                let base = self.scan_blossom(v, w);
                                if base != NONE {
                                    self.add_blossom(base, k);
                                } else {
                                    self.augment_matching(k);
                                    augmented = true;
                                    break;
                                }
                            } else if self.label[w] == 0 {
                                let bw = self.in_blossom[w];
                                self.label[w] = 2;
                                self.label_end[w] = p ^ 1;
                                let _ = bw;
                            }
                        } else if self.label[self.in_blossom[w]] == 1 {
                            let b = self.in_blossom[v];
                            if self.best_edge[b] == NONE || kslack < self.slack(self.best_edge[b]) {
                                self.best_edge[b] = k;
                            }
                        } else if self.label[w] == 0
                            && (self.best_edge[w] == NONE || kslack < self.slack(self.best_edge[w]))
                        {
                            self.best_edge[w] = k;
                        }
                    }
                    if augmented {
                        break;
                    }
                }

                if augmented {
                    break;
                }

                // Compute primal-dual step `(delta_type, delta, delta_edge, delta_blossom)`:
                let mut delta_type = 0_u8;
                let mut delta = f64::INFINITY;
                let mut delta_edge = NONE;
                let mut delta_blossom = NONE;

                if !self.max_cardinality {
                    delta_type = 1;
                    for v in 0..self.n {
                        if self.dual_var[v] < delta {
                            delta = self.dual_var[v];
                        }
                    }
                }

                for v in 0..self.n {
                    if self.label[self.in_blossom[v]] == 0 && self.best_edge[v] != NONE {
                        let d = self.slack(self.best_edge[v]);
                        if delta_type == 0 || d < delta {
                            delta = d;
                            delta_type = 2;
                            delta_edge = self.best_edge[v];
                        }
                    }
                }

                for b in 0..(2 * self.n) {
                    if self.blossom_parent[b] == NONE
                        && self.label[b] == 1
                        && self.best_edge[b] != NONE
                    {
                        let d = 0.5 * self.slack(self.best_edge[b]);
                        if delta_type == 0 || d < delta {
                            delta = d;
                            delta_type = 3;
                            delta_edge = self.best_edge[b];
                        }
                    }
                }

                for b in self.n..(2 * self.n) {
                    if self.blossom_base[b] != NONE
                        && self.blossom_parent[b] == NONE
                        && self.label[b] == 2
                        && (delta_type == 0 || self.dual_var[b] < delta)
                    {
                        delta = self.dual_var[b];
                        delta_type = 4;
                        delta_blossom = b;
                    }
                }

                if delta_type == 0 {
                    // Maximum cardinality reached, no further dual progress possible:
                    break;
                }

                for v in 0..self.n {
                    match self.label[self.in_blossom[v]] {
                        1 => self.dual_var[v] -= delta,
                        2 => self.dual_var[v] += delta,
                        _ => {}
                    }
                }
                for b in self.n..(2 * self.n) {
                    if self.blossom_base[b] != NONE && self.blossom_parent[b] == NONE {
                        match self.label[b] {
                            1 => self.dual_var[b] += delta,
                            2 => self.dual_var[b] -= delta,
                            _ => {}
                        }
                    }
                }

                if delta_type == 1 {
                    break;
                } else if delta_type == 2 {
                    self.allow_edge[delta_edge] = true;
                    let mut i = self.endp[2 * delta_edge];
                    let mut j = self.endp[2 * delta_edge + 1];
                    if self.label[self.in_blossom[i]] == 0 {
                        std::mem::swap(&mut i, &mut j);
                    }
                    self.queue.push_back(i);
                } else if delta_type == 3 {
                    self.allow_edge[delta_edge] = true;
                    let i = self.endp[2 * delta_edge];
                    self.queue.push_back(i);
                } else if delta_type == 4 {
                    self.expand_blossom(delta_blossom, false);
                }
            }

            if !augmented {
                break;
            }

            for b in self.n..(2 * self.n) {
                if self.blossom_parent[b] == NONE
                    && self.blossom_base[b] != NONE
                    && self.label[b] == 1
                    && self.dual_var[b] <= self.eps
                {
                    self.expand_blossom(b, true);
                }
            }
        }

        let _ = self.m;
        self.mate
    }
}

/// Edmonds Blossom maximum-weight general-graph matching (`max_cardinality == false` maximizes
/// total weight; `max_cardinality == true` maximizes weight among maximum-cardinality matchings).
pub fn compute_max_weight_matching_cpu(
    graph: &CsrGraph,
    max_cardinality: bool,
) -> Result<MatchingResult> {
    let sym = SimpleUndirCsr::from_csr(graph, true)?;
    let n = sym.num_nodes;
    if n <= 1 {
        return Ok(MatchingResult {
            total_weight: 0.0,
            pairs: Vec::new(),
        });
    }

    // Extract canonical undirected edges (`u < v`) and compact non-isolated vertices to `0..n_act`:
    let mut raw_edges: Vec<(u32, u32, f32)> = Vec::with_capacity(sym.indices.len() / 2);
    let mut active_map = vec![NONE; n];
    let mut orig_ids = Vec::<u32>::new();

    for u in 0..n {
        let u_u32 = u as u32;
        let (nbrs, wts) = sym.row(u);
        for (&v_u32, &w) in nbrs.iter().zip(wts.iter()) {
            if u_u32 < v_u32 && (max_cardinality || w > 0.0) {
                if active_map[u] == NONE {
                    active_map[u] = orig_ids.len();
                    orig_ids.push(u_u32);
                }
                let v = v_u32 as usize;
                if active_map[v] == NONE {
                    active_map[v] = orig_ids.len();
                    orig_ids.push(v_u32);
                }
                raw_edges.push((u_u32, v_u32, w));
            }
        }
    }

    if raw_edges.is_empty() {
        return Ok(MatchingResult {
            total_weight: 0.0,
            pairs: Vec::new(),
        });
    }

    let solver_edges: Vec<(usize, usize, f64)> = raw_edges
        .iter()
        .map(|&(u, v, w)| (active_map[u as usize], active_map[v as usize], w as f64))
        .collect();

    let solver = BlossomSolver::new(orig_ids.len(), &solver_edges, max_cardinality);
    let mate = solver.solve();

    let mut pairs = Vec::new();
    let mut total_weight = 0.0_f64;
    for (act_u, &mp) in mate.iter().enumerate() {
        if mp != NONE {
            let edge_idx = mp >> 1;
            let (ou, ov, ow) = raw_edges[edge_idx];
            let my_orig = orig_ids[act_u];
            let other_orig = if my_orig == ou { ov } else { ou };
            if my_orig < other_orig && (max_cardinality || ow > 0.0) {
                pairs.push((my_orig, other_orig, ow));
                total_weight += ow as f64;
            }
        }
    }
    pairs.sort_unstable_by_key(|&(u, v, _)| (u, v));

    Ok(MatchingResult {
        total_weight,
        pairs,
    })
}

// ============================================================================
// 9. PARALLEL TERMINAL-CLOSURE STEINER MINIMUM TREE (`steiner_tree`)
// ============================================================================

struct SimpleDsu {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl SimpleDsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            Ordering::Less => self.parent[ra] = rb,
            Ordering::Greater => self.parent[rb] = ra,
            Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] = self.rank[ra].saturating_add(1);
            }
        }
        true
    }
}

/// Parallel terminal-only Kou-Markowsky-Berman (KMB) 2-approximation Steiner Minimum Tree
/// running $|T|$ Dijkstras (rather than $N$ all-pairs Dijkstras) over non-negative undirected CSR.
pub fn compute_steiner_tree_cpu(
    graph: &CsrGraph,
    terminals: &[u32],
) -> Result<Vec<(u32, u32, f32)>> {
    let n = graph.num_nodes;
    let mut terms: Vec<u32> = Vec::with_capacity(terminals.len());
    for &t in terminals {
        if (t as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "steiner_tree terminal {} >= num_nodes {}",
                t, n
            )));
        }
        terms.push(t);
    }
    for &w in &graph.weights {
        if !w.is_finite() || w < 0.0 {
            return Err(Error::InvalidArgument(
                "steiner_tree requires finite non-negative edge weights".into(),
            ));
        }
    }

    terms.sort_unstable();
    terms.dedup();
    let t_len = terms.len();
    if t_len <= 1 {
        return Ok(Vec::new());
    }

    let sym = SimpleUndirCsr::from_csr(graph, false)?;
    let mut is_terminal = vec![false; n];
    for &t in &terms {
        is_terminal[t as usize] = true;
    }

    // 1. Run |T| parallel Dijkstras from each terminal `terms[ti]`:
    let dijkstra_trees: Vec<(Vec<f64>, Vec<u32>)> = terms
        .par_iter()
        .map(|&src| {
            let mut dist = vec![f64::INFINITY; n];
            let mut parent = vec![u32::MAX; n];
            let mut closed = vec![false; n];
            let mut heap = BinaryHeap::new();
            dist[src as usize] = 0.0;
            heap.push(HeapEntry64 {
                cost: 0.0,
                node: src,
            });

            while let Some(HeapEntry64 { cost, node: u_u32 }) = heap.pop() {
                let u = u_u32 as usize;
                if closed[u] {
                    continue;
                }
                closed[u] = true;
                let (nbrs, wts) = sym.row(u);
                for (&v_u32, &w) in nbrs.iter().zip(wts.iter()) {
                    let v = v_u32 as usize;
                    let cand = cost + (w as f64);
                    let tol = 1e-12 * (1.0 + cand.abs());
                    let better = if (cand - dist[v]).abs() <= tol {
                        u_u32 < parent[v]
                    } else {
                        cand < dist[v]
                    };
                    if better {
                        dist[v] = cand;
                        parent[v] = u_u32;
                        heap.push(HeapEntry64 {
                            cost: cand,
                            node: v_u32,
                        });
                    }
                }
            }
            (dist, parent)
        })
        .collect();

    // 2. Build Kruskal MST over the |T| x |T| terminal metric closure:
    let mut closure_edges: Vec<(usize, usize, f64)> = Vec::with_capacity(t_len * (t_len - 1) / 2);
    for i in 0..t_len {
        let (ref dist_i, _) = dijkstra_trees[i];
        for (j, &tj) in terms.iter().enumerate().skip(i + 1) {
            let d = dist_i[tj as usize];
            if d.is_finite() {
                closure_edges.push((i, j, d));
            }
        }
    }
    closure_edges.sort_unstable_by(|a, b| {
        a.2.total_cmp(&b.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut term_dsu = SimpleDsu::new(t_len);
    let mut merged_terms = 0_usize;
    let mut in_steiner_sub = vec![false; n];
    for &t in &terms {
        in_steiner_sub[t as usize] = true;
    }

    for (ti, tj, _) in closure_edges {
        if term_dsu.union(ti, tj) {
            merged_terms += 1;
            let (_, ref parent_i) = dijkstra_trees[ti];
            let src = terms[ti];
            let mut cur = terms[tj];
            while cur != src && cur != u32::MAX {
                in_steiner_sub[cur as usize] = true;
                cur = parent_i[cur as usize];
            }
        }
    }
    if merged_terms + 1 < t_len {
        return Err(Error::InvalidArgument(
            "steiner_tree terminals belong to disconnected graph components".into(),
        ));
    }

    // 3. Extract induced subgraph over `in_steiner_sub` and compute its MST:
    let mut sub_edges: Vec<(u32, u32, f32)> = Vec::new();
    for u in 0..n {
        if !in_steiner_sub[u] {
            continue;
        }
        let u_u32 = u as u32;
        let (nbrs, wts) = sym.row(u);
        for (&v_u32, &w) in nbrs.iter().zip(wts.iter()) {
            if u_u32 < v_u32 && in_steiner_sub[v_u32 as usize] {
                sub_edges.push((u_u32, v_u32, w));
            }
        }
    }
    sub_edges.sort_unstable_by(|a, b| {
        a.2.total_cmp(&b.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut node_dsu = SimpleDsu::new(n);
    let mut mst_edges: Vec<(u32, u32, f32)> = Vec::new();
    let mut tree_deg = vec![0_u32; n];
    let mut adj_xor = vec![0_u32; n]; // leaf neighbor tracker: XOR of incident alive neighbors!

    for (u, v, w) in sub_edges {
        if node_dsu.union(u as usize, v as usize) {
            mst_edges.push((u, v, w));
            tree_deg[u as usize] += 1;
            tree_deg[v as usize] += 1;
            adj_xor[u as usize] ^= v;
            adj_xor[v as usize] ^= u;
        }
    }

    // 4. Prune non-terminal leaves in O(|V_sub|) using XOR-linked leaf peeling:
    let mut leaf_q = VecDeque::new();
    let mut removed_node = vec![false; n];
    for u in 0..n {
        if in_steiner_sub[u] && !is_terminal[u] && tree_deg[u] == 1 {
            leaf_q.push_back(u as u32);
        }
    }
    while let Some(u_u32) = leaf_q.pop_front() {
        let u = u_u32 as usize;
        if tree_deg[u] != 1 || is_terminal[u] {
            continue;
        }
        removed_node[u] = true;
        tree_deg[u] = 0;
        let parent_u32 = adj_xor[u];
        let p = parent_u32 as usize;
        adj_xor[p] ^= u_u32;
        tree_deg[p] = tree_deg[p].saturating_sub(1);
        if !is_terminal[p] && tree_deg[p] == 1 {
            leaf_q.push_back(parent_u32);
        }
    }

    mst_edges.retain(|&(u, v, _)| !removed_node[u as usize] && !removed_node[v as usize]);
    mst_edges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Ok(mst_edges)
}
