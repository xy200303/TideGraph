//! Native CSR `A*` heuristic point-to-point shortest path.

use std::collections::BinaryHeap;
use tg_backend::traversal::Distance as MinDistEntry;
use tg_core::{CsrGraph, Error, Result};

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
