//! Graph traversal, shortest paths, connectivity, DAG ordering, spanning trees, and cut vulnerability:
//! - `sssp`: Parallel `Delta-Stepping` bucket relaxation + binary-heap `Dijkstra` + Out-of-Core on-demand relaxation.
//! - `astar`: Binary-heap heuristic shortest path over `&CsrGraph`.
//! - `scc`: Forward-Backward degree-0 trim + non-recursive explicit-stack `Tarjan` (zero stack-overflow risk).
//! - `toposort`: Kahn layer-ordered in-degree peeling with cycle detection.
//! - `articulation_points` & `bridges`: Non-recursive Hopcroft-Tarjan biconnected vulnerability detection.

use std::collections::BinaryHeap;
use tg_backend::{
    Implementation,
    traversal::{CONTRACT_VERSION, Distance as MinDistEntry, Entry, Kernel},
};
use tg_core::{CsrGraph, Error, Result};

mod components;
mod disk;
mod shortest;

const fn kernel(name: &'static str, entry: Entry) -> Implementation {
    Implementation::Traversal(Kernel {
        name,
        entry,
        contract_version: CONTRACT_VERSION,
    })
}

pub(super) const DIJKSTRA: Implementation =
    kernel("dijkstra_cpu", Entry::Dijkstra(shortest::dijkstra_cpu));
pub(super) const DELTA: Implementation = kernel(
    "delta_stepping_cpu_rayon",
    Entry::DeltaStepping(shortest::delta_stepping_cpu_rayon),
);
pub(super) const DISK_DIJKSTRA: Implementation = kernel(
    "dijkstra_ooc_stream",
    Entry::DiskDijkstra(shortest::dijkstra_ooc_stream),
);
pub(super) const TOPO: Implementation = kernel("toposort_cpu", Entry::Toposort(disk::toposort_cpu));
pub(super) const DISK_TOPO: Implementation = kernel(
    "toposort_ooc_stream",
    Entry::DiskToposort(disk::toposort_ooc_stream),
);
pub(super) const TARJAN: Implementation =
    kernel("scc_tarjan_cpu", Entry::Tarjan(components::scc_tarjan_cpu));
pub(super) const UNDIRECTED: Implementation = kernel(
    "scc_undirected_cpu_rayon",
    Entry::UndirectedComponents(components::scc_undirected_cpu_rayon),
);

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
// CUTS & BRIDGES
// ============================================================================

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
