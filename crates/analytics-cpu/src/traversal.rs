//! Graph traversal, shortest paths, connectivity, DAG ordering, spanning trees, and cut vulnerability:
//! - `bfs`: Beamer Direction-Optimizing (Top-Down Push <-> Bottom-Up Pull) + Out-of-Core on-demand chunk BFS.
//! - `sssp`: Parallel `Delta-Stepping` bucket relaxation + binary-heap `Dijkstra` + Out-of-Core on-demand relaxation.
//! - `astar`: Zero-copy `rustworkx-core` heuristic shortest path over `&CsrGraph`.
//! - `wcc`: Parallel `Afforest` atomic union-find + single-pass Out-of-Core stream union-find.
//! - `scc`: Forward-Backward degree-0 trim + non-recursive explicit-stack `Tarjan` (zero stack-overflow risk).
//! - `toposort`: Kahn parallel in-degree peeling with cycle detection.
//! - `mst`: Kruskal minimum spanning forest.
//! - `articulation_points` & `bridges`: Non-recursive Hopcroft-Tarjan biconnected vulnerability detection.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

use ahash::AHashMap;
use rayon::prelude::*;
pub use tg_backend::UNREACHABLE_HOP;
use tg_core::{CsrChunk, CsrGraph, DiskGraphCatalog, Error, Result};

// ============================================================================
// 1. BEAMER DIRECTION-OPTIMIZING BFS (`*_cpu_rayon` & `*_ooc_stream`)
// ============================================================================

/// Beamer Direction-Optimizing BFS (`Top-Down Push` <-> `Bottom-Up Pull`) over in-memory [`CsrGraph`].
pub fn compute_bfs_cpu_rayon(graph: &CsrGraph, source: u32) -> Result<Vec<u32>> {
    let n = graph.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "BFS source {} >= num_nodes {}",
            source, n
        )));
    }
    let mut dist = vec![UNREACHABLE_HOP; n];
    dist[source as usize] = 0;
    if n <= 1 || graph.num_edges() == 0 {
        return Ok(dist);
    }

    let mut frontier = vec![source];
    let mut unvisited_count = n - 1;
    let total_edges = graph.num_edges();
    let mut depth = 0_u32;

    while !frontier.is_empty() && unvisited_count > 0 {
        let frontier_out_edges: usize = frontier
            .iter()
            .map(|&u| graph.degrees[u as usize] as usize)
            .sum();

        // Beamer heuristic: switch to Bottom-Up CSC Pull when active frontier scans > ~7% of remaining edges.
        let use_bottom_up = n >= 512 && frontier_out_edges > (total_edges / 14).max(256);

        depth += 1;
        if use_bottom_up {
            let csc = graph.incoming_csc();
            let in_frontier: Vec<bool> = {
                let mut mask = vec![false; n];
                for &u in &frontier {
                    mask[u as usize] = true;
                }
                mask
            };

            let next_frontier: Vec<u32> = (0..n)
                .into_par_iter()
                .filter_map(|v| {
                    if dist[v] != UNREACHABLE_HOP {
                        return None;
                    }
                    let (s, e, srcs) = if !graph.directed {
                        (
                            graph.indptr[v] as usize,
                            graph.indptr[v + 1] as usize,
                            graph.indices.as_slice(),
                        )
                    } else {
                        (csc.indptr[v], csc.indptr[v + 1], csc.srcs.as_slice())
                    };
                    for &pred in &srcs[s..e] {
                        if in_frontier[pred as usize] {
                            return Some(v as u32);
                        }
                    }
                    None
                })
                .collect();

            for &v in &next_frontier {
                dist[v as usize] = depth;
            }
            unvisited_count = unvisited_count.saturating_sub(next_frontier.len());
            frontier = next_frontier;
        } else {
            let mut next_frontier = Vec::new();
            for &u in &frontier {
                let s = graph.indptr[u as usize] as usize;
                let e = graph.indptr[u as usize + 1] as usize;
                for &v in &graph.indices[s..e] {
                    let v_idx = v as usize;
                    if dist[v_idx] == UNREACHABLE_HOP {
                        dist[v_idx] = depth;
                        next_frontier.push(v);
                    }
                }
            }
            unvisited_count = unvisited_count.saturating_sub(next_frontier.len());
            frontier = next_frontier;
        }
    }

    Ok(dist)
}

/// Out-of-Core BFS over [`DiskGraphCatalog`] loading **only** disk chunks touched by active frontier vertices.
pub fn compute_bfs_ooc_on_demand(catalog: &DiskGraphCatalog, source: u32) -> Result<Vec<u32>> {
    let n = catalog.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "BFS source {} >= num_nodes {}",
            source, n
        )));
    }
    let mut dist = vec![UNREACHABLE_HOP; n];
    dist[source as usize] = 0;

    let mut frontier = vec![source];
    let mut depth = 0_u32;

    while !frontier.is_empty() {
        depth += 1;
        // Group frontier vertices by chunk_id so each touched chunk is read at most once per level!
        frontier.sort_unstable();
        let mut next_frontier = Vec::new();
        let mut current_chunk: Option<CsrChunk> = None;

        for &u in &frontier {
            let u_usize = u as usize;
            let c_idx = u_usize / catalog.chunk_nodes;
            let need_load = match &current_chunk {
                Some(c) => c.chunk_idx != c_idx,
                None => true,
            };
            if need_load {
                current_chunk = Some(catalog.read_chunk(c_idx)?);
            }
            if let Some(ref chunk) = current_chunk {
                let (nbrs, _) = chunk.neighbors_of_global(u_usize);
                for &v in nbrs {
                    let v_idx = v as usize;
                    if dist[v_idx] == UNREACHABLE_HOP {
                        dist[v_idx] = depth;
                        next_frontier.push(v);
                    }
                }
            }
        }
        frontier = next_frontier;
    }

    Ok(dist)
}

// ============================================================================
// 2. SINGLE-SOURCE SHORTEST PATHS: DELTA-STEPPING + DIJKSTRA (`sssp`) & `astar`
// ============================================================================

#[derive(Clone, Copy)]
struct MinDistEntry {
    cost: f32,
    node: u32,
}

impl PartialEq for MinDistEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}
impl Eq for MinDistEntry {}

impl PartialOrd for MinDistEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinDistEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Parallel `Delta-Stepping` + binary-heap `Dijkstra` Single-Source Shortest Paths (`*_cpu_rayon`).
pub fn compute_sssp_cpu_rayon(graph: &CsrGraph, source: u32, delta: f32) -> Result<Vec<f32>> {
    let n = graph.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "SSSP source {} >= num_nodes {}",
            source, n
        )));
    }
    for &w in &graph.weights {
        if w < 0.0 || !w.is_finite() {
            return Err(Error::InvalidArgument(
                "SSSP requires finite non-negative edge weights".into(),
            ));
        }
    }

    // Fast narrow-frontier Dijkstra path when delta <= 0 or small graph (< 4096 vertices).
    if delta <= 0.0 || n < 4096 {
        return Ok(dijkstra_cpu(graph, source));
    }

    // Meyer & Sanders Delta-Stepping bucketed relaxation.
    let mut dist = vec![f32::INFINITY; n];
    dist[source as usize] = 0.0;

    let mut buckets: Vec<Vec<u32>> = vec![vec![source]];
    let mut cur_bucket = 0_usize;

    let mut settled_in_phase = Vec::<u32>::new();
    let mut in_settled = vec![false; n];

    while cur_bucket < buckets.len() {
        if buckets[cur_bucket].is_empty() {
            cur_bucket += 1;
            continue;
        }

        settled_in_phase.clear();

        // Light-edge relaxation loop (`w <= delta`) within current bucket.
        while !buckets[cur_bucket].is_empty() {
            let req_nodes = std::mem::take(&mut buckets[cur_bucket]);

            let light_proposals: Vec<(u32, f32)> = req_nodes
                .par_iter()
                .flat_map_iter(|&u| {
                    let du = dist[u as usize];
                    let s = graph.indptr[u as usize] as usize;
                    let e = graph.indptr[u as usize + 1] as usize;
                    (s..e).filter_map(move |pos| {
                        let w = graph.weights[pos];
                        if w <= delta {
                            Some((graph.indices[pos], du + w))
                        } else {
                            None
                        }
                    })
                })
                .collect();

            for &u in &req_nodes {
                if !in_settled[u as usize] {
                    in_settled[u as usize] = true;
                    settled_in_phase.push(u);
                }
            }

            for (v, cand_d) in light_proposals {
                if cand_d + 1e-7 < dist[v as usize] {
                    dist[v as usize] = cand_d;
                    let b_idx = ((cand_d / delta).floor() as usize).max(cur_bucket);
                    if b_idx >= buckets.len() {
                        buckets.resize_with(b_idx + 1, Vec::new);
                    }
                    buckets[b_idx].push(v);
                }
            }
        }

        // Heavy-edge relaxation (`w > delta`) once for all vertices settled in this bucket.
        let heavy_proposals: Vec<(u32, f32)> = settled_in_phase
            .par_iter()
            .flat_map_iter(|&u| {
                let du = dist[u as usize];
                let s = graph.indptr[u as usize] as usize;
                let e = graph.indptr[u as usize + 1] as usize;
                (s..e).filter_map(move |pos| {
                    let w = graph.weights[pos];
                    if w > delta {
                        Some((graph.indices[pos], du + w))
                    } else {
                        None
                    }
                })
            })
            .collect();

        for &u in &settled_in_phase {
            in_settled[u as usize] = false;
        }

        for (v, cand_d) in heavy_proposals {
            if cand_d + 1e-7 < dist[v as usize] {
                dist[v as usize] = cand_d;
                let b_idx = ((cand_d / delta).floor() as usize).max(cur_bucket + 1);
                if b_idx >= buckets.len() {
                    buckets.resize_with(b_idx + 1, Vec::new);
                }
                buckets[b_idx].push(v);
            }
        }

        cur_bucket += 1;
    }

    Ok(dist)
}

fn dijkstra_cpu(graph: &CsrGraph, source: u32) -> Vec<f32> {
    let n = graph.num_nodes;
    let mut dist = vec![f32::INFINITY; n];
    dist[source as usize] = 0.0;
    let mut heap = BinaryHeap::new();
    heap.push(MinDistEntry {
        cost: 0.0,
        node: source,
    });

    while let Some(MinDistEntry { cost, node }) = heap.pop() {
        let u = node as usize;
        if cost > dist[u] {
            continue;
        }
        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        for pos in s..e {
            let v = graph.indices[pos] as usize;
            let next_cost = cost + graph.weights[pos];
            if next_cost < dist[v] {
                dist[v] = next_cost;
                heap.push(MinDistEntry {
                    cost: next_cost,
                    node: v as u32,
                });
            }
        }
    }
    dist
}

/// Out-of-Core SSSP over [`DiskGraphCatalog`] loading only chunks containing active relaxed vertices.
pub fn compute_sssp_ooc_on_demand(catalog: &DiskGraphCatalog, source: u32) -> Result<Vec<f32>> {
    let n = catalog.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "SSSP source {} >= num_nodes {}",
            source, n
        )));
    }
    let mut dist = vec![f32::INFINITY; n];
    dist[source as usize] = 0.0;
    let mut heap = BinaryHeap::new();
    heap.push(MinDistEntry {
        cost: 0.0,
        node: source,
    });
    let mut cached_chunk: Option<CsrChunk> = None;

    while let Some(MinDistEntry { cost, node }) = heap.pop() {
        let u = node as usize;
        if cost > dist[u] {
            continue;
        }
        let c_idx = u / catalog.chunk_nodes;
        let need_load = match &cached_chunk {
            Some(c) => c.chunk_idx != c_idx,
            None => true,
        };
        if need_load {
            cached_chunk = Some(catalog.read_chunk(c_idx)?);
        }
        if let Some(ref chunk) = cached_chunk {
            let (nbrs, wts) = chunk.neighbors_of_global(u);
            for (pos, &v_u32) in nbrs.iter().enumerate() {
                let w = wts[pos];
                if w < 0.0 || !w.is_finite() {
                    return Err(Error::InvalidArgument(
                        "SSSP requires finite non-negative edge weights".into(),
                    ));
                }
                let next_cost = cost + w;
                let v = v_u32 as usize;
                if next_cost < dist[v] {
                    dist[v] = next_cost;
                    heap.push(MinDistEntry {
                        cost: next_cost,
                        node: v_u32,
                    });
                }
            }
        }
    }
    Ok(dist)
}

/// Native CSR `A*` heuristic point-to-point shortest path using flat `g_score` / `parent` arrays
/// and a binary min-heap (zero hash-table allocations).
pub fn compute_astar_cpu<H>(
    graph: &CsrGraph,
    source: u32,
    target: u32,
    mut heuristic: H,
) -> Result<Option<(f32, Vec<u32>)>>
where
    H: FnMut(u32) -> f32,
{
    let n = graph.num_nodes;
    if (source as usize) >= n || (target as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "A* endpoints ({}, {}) exceed num_nodes {}",
            source, target, n
        )));
    }
    if source == target {
        return Ok(Some((0.0, vec![source])));
    }

    let mut g_score = vec![f32::INFINITY; n];
    let mut parent = vec![u32::MAX; n];
    let mut closed = vec![false; n];
    let mut heap = BinaryHeap::new();

    g_score[source as usize] = 0.0;
    let h0 = heuristic(source);
    let init_h = if h0.is_finite() && h0 > 0.0 { h0 } else { 0.0 };
    heap.push(MinDistEntry {
        cost: init_h,
        node: source,
    });

    while let Some(MinDistEntry { node: u_u32, .. }) = heap.pop() {
        let u = u_u32 as usize;
        if closed[u] {
            continue;
        }
        if u_u32 == target {
            let total_cost = g_score[u];
            let mut path = Vec::new();
            let mut cur = target;
            while cur != u32::MAX {
                path.push(cur);
                if cur == source {
                    break;
                }
                cur = parent[cur as usize];
            }
            path.reverse();
            return Ok(Some((total_cost, path)));
        }
        closed[u] = true;

        let gu = g_score[u];
        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        for pos in s..e {
            let w = graph.weights[pos];
            if w < 0.0 || !w.is_finite() {
                return Err(Error::InvalidArgument(
                    "A* requires finite non-negative edge weights".into(),
                ));
            }
            let v_u32 = graph.indices[pos];
            let v = v_u32 as usize;
            let tentative_g = gu + w;
            if tentative_g < g_score[v] {
                g_score[v] = tentative_g;
                parent[v] = u_u32;
                // Re-open `v` if an inconsistent heuristic closed it prematurely at a worse g-cost:
                closed[v] = false;
                let hv = heuristic(v_u32);
                let h_clean = if hv.is_finite() && hv > 0.0 { hv } else { 0.0 };
                heap.push(MinDistEntry {
                    cost: tentative_g + h_clean,
                    node: v_u32,
                });
            }
        }
    }

    Ok(None)
}

// ============================================================================
// 3. WEAKLY & STRONGLY CONNECTED COMPONENTS (`wcc` & `scc`)
// ============================================================================

/// Lock-free parallel Afforest Weakly Connected Components (`*_cpu_rayon`).
pub fn compute_wcc_cpu_rayon(graph: &CsrGraph) -> Vec<u32> {
    let n = graph.num_nodes;
    if n == 0 {
        return Vec::new();
    }

    let parents: Vec<AtomicU32> = (0..n).map(|i| AtomicU32::new(i as u32)).collect();

    for neighbor_round in 0..2_usize {
        (0..n).into_par_iter().for_each(|u| {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            if s + neighbor_round < e {
                let v = graph.indices[s + neighbor_round];
                link_atomic(&parents, u as u32, v);
            }
        });
        compress_atomic(&parents);
    }

    let mut sample_counts = AHashMap::<u32, usize>::new();
    for p in parents.iter().take(n.min(4096)) {
        *sample_counts
            .entry(p.load(AtomicOrdering::Relaxed))
            .or_insert(0) += 1;
    }
    let giant_root = sample_counts
        .into_iter()
        .max_by_key(|&(_, cnt)| cnt)
        .map(|(root, _)| root);

    (0..n).into_par_iter().for_each(|u| {
        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        if Some(parents[u].load(AtomicOrdering::Relaxed)) == giant_root {
            for &v in &graph.indices[(s + 2).min(e)..e] {
                if Some(parents[v as usize].load(AtomicOrdering::Relaxed)) != giant_root {
                    link_atomic(&parents, u as u32, v);
                }
            }
        } else {
            for &v in &graph.indices[(s + 2).min(e)..e] {
                link_atomic(&parents, u as u32, v);
            }
        }
    });
    compress_atomic(&parents);

    compact_atomic_roots(&parents)
}

/// Single-pass Out-of-Core Weakly Connected Components (`*_ooc_stream`) using only `4N` bytes of RAM.
pub fn compute_wcc_ooc_stream(catalog: &DiskGraphCatalog) -> Result<Vec<u32>> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }
    let parents: Vec<AtomicU32> = (0..n).map(|i| AtomicU32::new(i as u32)).collect();

    catalog.stream_chunks_ping_pong(|chunk| {
        (0..chunk.num_nodes).into_par_iter().for_each(|local_u| {
            let global_u = (chunk.start_node + local_u) as u32;
            let s = chunk.indptr[local_u] as usize;
            let e = chunk.indptr[local_u + 1] as usize;
            for &v in &chunk.indices[s..e] {
                link_atomic(&parents, global_u, v);
            }
        });
        Ok(())
    })?;

    compress_atomic(&parents);
    Ok(compact_atomic_roots(&parents))
}

#[inline]
fn link_atomic(parents: &[AtomicU32], u: u32, v: u32) {
    let mut p1 = parents[u as usize].load(AtomicOrdering::Relaxed);
    let mut p2 = parents[v as usize].load(AtomicOrdering::Relaxed);
    while p1 != p2 {
        let high = p1.max(p2);
        let low = p1.min(p2);
        match parents[high as usize].compare_exchange_weak(
            high,
            low,
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => {
                p1 = parents[actual as usize].load(AtomicOrdering::Relaxed);
                p2 = parents[low as usize].load(AtomicOrdering::Relaxed);
            }
        }
    }
}

fn compress_atomic(parents: &[AtomicU32]) {
    parents.par_iter().for_each(|slot| {
        let mut p = slot.load(AtomicOrdering::Relaxed);
        loop {
            let gp = parents[p as usize].load(AtomicOrdering::Relaxed);
            if gp == p {
                break;
            }
            slot.store(gp, AtomicOrdering::Relaxed);
            p = gp;
        }
    });
}

fn compact_atomic_roots(parents: &[AtomicU32]) -> Vec<u32> {
    let mut root_to_id = AHashMap::<u32, u32>::new();
    let mut labels = Vec::with_capacity(parents.len());
    let mut next_id = 0_u32;
    for p in parents {
        let root = p.load(AtomicOrdering::Relaxed);
        let cid = *root_to_id.entry(root).or_insert_with(|| {
            let assigned = next_id;
            next_id += 1;
            assigned
        });
        labels.push(cid);
    }
    labels
}

/// Strongly Connected Components (`*_cpu_rayon`) combining Forward-Backward degree-0 trim pruning
/// with non-recursive explicit-stack Tarjan DFS (zero recursion stack overflow on deep graphs).
pub fn compute_scc_cpu_tarjan(graph: &CsrGraph) -> Vec<u32> {
    let n = graph.num_nodes;
    if n == 0 {
        return Vec::new();
    }
    if !graph.directed {
        return compute_wcc_cpu_rayon(graph);
    }

    let mut comp = vec![u32::MAX; n];
    let mut next_comp = 0_u32;

    // Step 1: Fast trim of trivial 0-outdegree or 0-indegree singleton SCCs.
    let csc = graph.incoming_csc();
    for (u, comp_slot) in comp.iter_mut().enumerate() {
        if graph.degrees[u] == 0 || csc.in_degrees[u] == 0 {
            *comp_slot = next_comp;
            next_comp += 1;
        }
    }

    // Step 2: Non-recursive iterative Tarjan over remaining core vertices.
    let mut dfn = vec![0_u32; n];
    let mut low = vec![0_u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack = Vec::<u32>::with_capacity(256);
    let mut call_stack = Vec::<(u32, usize)>::with_capacity(256);
    let mut timer = 0_u32;

    for start in 0..n {
        if comp[start] != u32::MAX || dfn[start] != 0 {
            continue;
        }

        timer += 1;
        dfn[start] = timer;
        low[start] = timer;
        on_stack[start] = true;
        tarjan_stack.push(start as u32);
        call_stack.push((start as u32, graph.indptr[start] as usize));

        while let Some((u_u32, edge_pos)) = call_stack.last_mut() {
            let u = *u_u32 as usize;
            let end_pos = graph.indptr[u + 1] as usize;

            if *edge_pos < end_pos {
                let v = graph.indices[*edge_pos] as usize;
                *edge_pos += 1;

                if comp[v] != u32::MAX {
                    continue;
                }
                if dfn[v] == 0 {
                    timer += 1;
                    dfn[v] = timer;
                    low[v] = timer;
                    on_stack[v] = true;
                    tarjan_stack.push(v as u32);
                    call_stack.push((v as u32, graph.indptr[v] as usize));
                } else if on_stack[v] && dfn[v] < low[u] {
                    low[u] = dfn[v];
                }
            } else {
                let finished_u = *u_u32 as usize;
                call_stack.pop();

                if let Some(&(parent_u32, _)) = call_stack.last() {
                    let p = parent_u32 as usize;
                    if low[finished_u] < low[p] {
                        low[p] = low[finished_u];
                    }
                }

                if low[finished_u] == dfn[finished_u] {
                    let cid = next_comp;
                    next_comp += 1;
                    while let Some(w_u32) = tarjan_stack.pop() {
                        let w = w_u32 as usize;
                        on_stack[w] = false;
                        comp[w] = cid;
                        if w == finished_u {
                            break;
                        }
                    }
                }
            }
        }
    }

    comp
}

// ============================================================================
// 4. TOPOLOGICAL SORT (`toposort`), MINIMUM SPANNING TREE (`mst`), CUTS & BRIDGES
// ============================================================================

/// Kahn in-degree peeling topological ordering (`*_cpu_rayon`), returning an error if a directed cycle exists.
pub fn compute_toposort_cpu(graph: &CsrGraph) -> Result<Vec<u32>> {
    if !graph.directed && graph.num_edges() > 0 {
        return Err(Error::InvalidArgument(
            "toposort requires a directed acyclic graph (DAG)".into(),
        ));
    }
    let n = graph.num_nodes;
    let mut in_deg = vec![0_u32; n];
    for &v in &graph.indices {
        in_deg[v as usize] += 1;
    }

    let mut queue = VecDeque::new();
    for (u, &d) in in_deg.iter().enumerate() {
        if d == 0 {
            queue.push_back(u as u32);
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        let s = graph.indptr[u as usize] as usize;
        let e = graph.indptr[u as usize + 1] as usize;
        for &v in &graph.indices[s..e] {
            let slot = &mut in_deg[v as usize];
            *slot -= 1;
            if *slot == 0 {
                queue.push_back(v);
            }
        }
    }

    if order.len() != n {
        return Err(Error::InvalidArgument(format!(
            "cycle detected in directed graph: only {} of {} vertices are acyclic",
            order.len(),
            n
        )));
    }
    Ok(order)
}

/// Out-of-Core topological sort over [`DiskGraphCatalog`].
pub fn compute_toposort_ooc_stream(catalog: &DiskGraphCatalog) -> Result<Vec<u32>> {
    if !catalog.directed && catalog.num_edges > 0 {
        return Err(Error::InvalidArgument(
            "toposort requires a directed acyclic graph (DAG)".into(),
        ));
    }
    let n = catalog.num_nodes;
    let mut in_deg = vec![0_u32; n];
    catalog.stream_chunks_ping_pong(|chunk| {
        for &v in &chunk.indices {
            in_deg[v as usize] += 1;
        }
        Ok(())
    })?;

    let mut queue: Vec<u32> = (0..n)
        .filter(|&u| in_deg[u] == 0)
        .map(|u| u as u32)
        .collect();
    let mut order = Vec::with_capacity(n);

    while !queue.is_empty() {
        queue.sort_unstable();
        let batch = std::mem::take(&mut queue);
        let mut current_chunk: Option<CsrChunk> = None;

        for u in batch {
            order.push(u);
            let u_usize = u as usize;
            let c_idx = u_usize / catalog.chunk_nodes;
            if current_chunk.as_ref().map(|c| c.chunk_idx) != Some(c_idx) {
                current_chunk = Some(catalog.read_chunk(c_idx)?);
            }
            if let Some(ref chunk) = current_chunk {
                let (nbrs, _) = chunk.neighbors_of_global(u_usize);
                for &v in nbrs {
                    let slot = &mut in_deg[v as usize];
                    *slot -= 1;
                    if *slot == 0 {
                        queue.push(v);
                    }
                }
            }
        }
    }

    if order.len() != n {
        return Err(Error::InvalidArgument(format!(
            "cycle detected in directed graph: only {} of {} vertices are acyclic",
            order.len(),
            n
        )));
    }
    Ok(order)
}

struct DisjointSet {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            rank: vec![0; n],
        }
    }

    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        match self.rank[ra as usize].cmp(&self.rank[rb as usize]) {
            Ordering::Less => self.parent[ra as usize] = rb,
            Ordering::Greater => self.parent[rb as usize] = ra,
            Ordering::Equal => {
                self.parent[rb as usize] = ra;
                self.rank[ra as usize] = self.rank[ra as usize].saturating_add(1);
            }
        }
        true
    }
}

/// Minimum Spanning Forest (`*_cpu_rayon`) treating edges as undirected `(min(u,v), max(u,v), weight)`.
pub fn compute_mst_cpu(graph: &CsrGraph) -> Vec<(u32, u32, f32)> {
    let n = graph.num_nodes;
    if n <= 1 || graph.num_edges() == 0 {
        return Vec::new();
    }

    let mut edges = Vec::with_capacity(graph.num_edges());
    for u in 0..n {
        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        let u_u32 = u as u32;
        for pos in s..e {
            let v = graph.indices[pos];
            if u_u32 == v {
                continue;
            }
            let (a, b) = if u_u32 < v { (u_u32, v) } else { (v, u_u32) };
            edges.push((a, b, graph.weights[pos]));
        }
    }

    edges.par_sort_unstable_by(|x, y| {
        x.2.total_cmp(&y.2)
            .then_with(|| x.0.cmp(&y.0))
            .then_with(|| x.1.cmp(&y.1))
    });

    let mut dsu = DisjointSet::new(n);
    let mut tree = Vec::with_capacity(n - 1);
    for (u, v, w) in edges {
        if dsu.union(u, v) {
            tree.push((u, v, w));
            if tree.len() == n - 1 {
                break;
            }
        }
    }
    tree
}

/// Pair `(articulation_points, bridges)` returned by [`compute_articulation_points_and_bridges_cpu`].
pub type BiconnectedCutResult = (Vec<u32>, Vec<(u32, u32)>);

/// Non-recursive Hopcroft-Tarjan biconnected DFS computing `(articulation_points, bridges)`
/// over the symmetrized undirected view of [`CsrGraph`].
pub fn compute_articulation_points_and_bridges_cpu(
    graph: &CsrGraph,
) -> Result<BiconnectedCutResult> {
    let undir = if graph.directed {
        graph.to_undirected()?
    } else {
        graph.clone()
    };
    let n = undir.num_nodes;
    if n <= 1 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut disc = vec![0_u32; n];
    let mut low = vec![0_u32; n];
    let mut parent = vec![u32::MAX; n];
    let mut is_ap = vec![false; n];
    let mut bridges = Vec::<(u32, u32)>::new();
    let mut timer = 0_u32;

    // Frame: (u, current_edge_pos, root_children_count)
    let mut stack = Vec::<(u32, usize, u32)>::with_capacity(256);

    for root in 0..n {
        if disc[root] != 0 {
            continue;
        }
        timer += 1;
        disc[root] = timer;
        low[root] = timer;
        stack.push((root as u32, undir.indptr[root] as usize, 0));

        while let Some((u_u32, edge_pos, children)) = stack.last_mut() {
            let u = *u_u32 as usize;
            let end_pos = undir.indptr[u + 1] as usize;

            if *edge_pos < end_pos {
                let v_u32 = undir.indices[*edge_pos];
                *edge_pos += 1;
                let v = v_u32 as usize;
                if v == u || v_u32 == parent[u] {
                    continue;
                }
                if disc[v] == 0 {
                    parent[v] = u as u32;
                    *children += 1;
                    timer += 1;
                    disc[v] = timer;
                    low[v] = timer;
                    stack.push((v_u32, undir.indptr[v] as usize, 0));
                } else if disc[v] < low[u] {
                    low[u] = disc[v];
                }
            } else {
                let (fin_u_u32, _, fin_children) = stack.pop().unwrap_or((0, 0, 0));
                let fin_u = fin_u_u32 as usize;
                let p_u32 = parent[fin_u];

                if p_u32 == u32::MAX {
                    if fin_children > 1 {
                        is_ap[fin_u] = true;
                    }
                } else {
                    let p = p_u32 as usize;
                    if low[fin_u] < low[p] {
                        low[p] = low[fin_u];
                    }
                    if parent[p] != u32::MAX && low[fin_u] >= disc[p] {
                        is_ap[p] = true;
                    }
                    if low[fin_u] > disc[p] {
                        let (a, b) = if p_u32 < fin_u_u32 {
                            (p_u32, fin_u_u32)
                        } else {
                            (fin_u_u32, p_u32)
                        };
                        bridges.push((a, b));
                    }
                }
            }
        }
    }

    let aps: Vec<u32> = (0..n).filter(|&u| is_ap[u]).map(|u| u as u32).collect();
    bridges.sort_unstable();
    Ok((aps, bridges))
}
