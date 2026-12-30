//! Dinic blocking-flow maximum s-t network flow and minimum cut (`compute_max_flow_cpu`).

use tg_backend::MaxFlowResult;
use tg_core::{CsrGraph, Error, Result};

// ============================================================================
// 4. DINIC MAXIMUM S-T FLOW & MINIMUM CUT (`max_flow`)
// ============================================================================

/// Non-recursive Dinic's blocking-flow algorithm over a flat contiguous residual CSR.
pub fn compute_max_flow_cpu(graph: &CsrGraph, source: u32, sink: u32) -> Result<MaxFlowResult> {
    let ws = graph.workspace();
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
    let mut coalesced = ws.with_capacity::<(u32, u32, f64)>(graph.num_edges())?;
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
                coalesced.push((u_u32, v, w as f64))?;
            }
        }
    }

    // Build flat residual CSR (`2 * coalesced.len()` arcs):
    let mut deg = ws.alloc_filled(n, 0_usize)?;
    for &(u, v, _) in &coalesced {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
    }
    let mut res_indptr = ws.alloc_filled(n + 1, 0_usize)?;
    for u in 0..n {
        res_indptr[u + 1] = res_indptr[u] + deg[u];
    }
    let total_arcs = res_indptr[n];
    let mut res_to = ws.alloc_filled(total_arcs, 0_u32)?;
    let mut res_rev = ws.alloc_filled(total_arcs, 0_usize)?;
    let mut res_cap = ws.alloc_filled(total_arcs, 0.0_f64)?;
    let mut cursor = ws.copy(&res_indptr[..n])?;

    for &(u, v, c) in &coalesced {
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
    let mut level = ws.alloc_filled(n, -1_i32)?;
    let mut bfs_q = ws.with_capacity::<u32>(n)?;
    let mut cur_arc = ws.alloc_filled(n, 0_usize)?;
    let mut path_nodes = ws.with_capacity::<u32>(256.min(n))?;
    let mut path_arcs = ws.with_capacity::<usize>(256.min(n))?;
    let mut total_flow = 0.0_f64;

    loop {
        // 1. Build level graph via BFS from `source`:
        level.fill(-1);
        bfs_q.clear();
        level[source as usize] = 0;
        bfs_q.push(source)?;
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
                        bfs_q.push(v as u32)?;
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
        path_nodes.push(source)?;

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
                    path_nodes.push(v_u32)?;
                    path_arcs.push(arc)?;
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

    let source_partition = ws.collect(level.iter().map(|&l| l >= 0))?.into_column();
    Ok(MaxFlowResult {
        max_flow: total_flow,
        source_partition,
    })
}
