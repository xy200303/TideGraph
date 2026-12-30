//! Native CSR `A*` heuristic point-to-point shortest path.

use tg_backend::traversal::Distance as MinDistEntry;
use tg_core::{CsrGraph, Error, Result, Workspace};

/// Native CSR `A*` heuristic point-to-point shortest path using budget-managed `g_score` / `parent`
/// workspace buffers and a dynamic [`tg_core::workspace::PriorityQueue`] frontier.
pub fn compute_astar_cpu<H>(
    graph: &CsrGraph,
    ws: &Workspace,
    source: u32,
    target: u32,
    mut heuristic: H,
) -> Result<Option<(f32, tg_core::ResultBuffer<u32>)>>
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
        return Ok(Some((0.0, ws.alloc_filled(1, source)?.into_result()?)));
    }

    let mut g_score = ws.alloc_filled(n, f32::INFINITY)?;
    let mut parent = ws.alloc_filled(n, u32::MAX)?;
    let mut closed = ws.alloc_filled(n, 0u8)?;
    let mut heap = ws.priority_queue::<MinDistEntry>()?;

    g_score[source as usize] = 0.0;
    let h0 = heuristic(source);
    let init_h = if h0.is_finite() && h0 > 0.0 { h0 } else { 0.0 };
    heap.reserve(1)?;
    heap.push(MinDistEntry {
        cost: init_h,
        node: source,
    })?;

    while let Some(MinDistEntry { node: u_u32, .. }) = heap.pop() {
        let u = u_u32 as usize;
        if closed[u] != 0 {
            continue;
        }
        if u_u32 == target {
            let total_cost = g_score[u];
            // The frontier and distances are dead. Count parents before allocating
            // so an exact-size path needs no growth or compaction at publication.
            drop((g_score, closed, heap));
            let mut len = 1usize;
            let mut cur = target;
            while cur != source {
                cur = parent[cur as usize];
                len += 1;
            }
            let mut path = ws.with_capacity::<u32>(len)?;
            cur = target;
            loop {
                path.push(cur)?;
                if cur == source {
                    break;
                }
                cur = parent[cur as usize];
            }
            path.reverse();
            return Ok(Some((total_cost, path.into_result()?)));
        }
        closed[u] = 1;

        let gu = g_score[u];
        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        let weights = &graph.weights[s..e];
        if weights.iter().any(|&w| w < 0.0 || !w.is_finite()) {
            return Err(Error::InvalidArgument(
                "A* requires finite non-negative edge weights".into(),
            ));
        }
        let indices = &graph.indices[s..e];
        if heap.spare() < indices.len() {
            let updates = indices
                .iter()
                .zip(weights)
                .filter(|&(&v_u32, &w)| gu + w < g_score[v_u32 as usize])
                .count();
            heap.reserve(updates)?;
        }
        for (&v_u32, &w) in indices.iter().zip(weights) {
            let v = v_u32 as usize;
            let tentative_g = gu + w;
            if tentative_g < g_score[v] {
                g_score[v] = tentative_g;
                parent[v] = u_u32;
                // Re-open `v` if an inconsistent heuristic closed it prematurely at a worse g-cost:
                closed[v] = 0;
                let hv = heuristic(v_u32);
                let h_clean = if hv.is_finite() && hv > 0.0 { hv } else { 0.0 };
                heap.push(MinDistEntry {
                    cost: tentative_g + h_clean,
                    node: v_u32,
                })?;
            }
        }
    }

    Ok(None)
}
