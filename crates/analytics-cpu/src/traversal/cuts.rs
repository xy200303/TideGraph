//! Non-recursive Hopcroft-Tarjan biconnected articulation points and bridges.

use tg_core::{CsrGraph, Result};

/// Pair `(articulation_points, bridges)` returned by [`compute_articulation_points_and_bridges_cpu`].
pub type BiconnectedCutResult = (Vec<u32>, Vec<(u32, u32)>);

/// Non-recursive Hopcroft-Tarjan biconnected DFS computing `(articulation_points, bridges)`
/// over the symmetrized undirected view of [`CsrGraph`].
pub fn compute_articulation_points_and_bridges_cpu(
    graph: &CsrGraph,
) -> Result<BiconnectedCutResult> {
    let symmetric = graph.directed.then(|| graph.to_undirected()).transpose()?;
    let undir = symmetric.as_ref().unwrap_or(graph);
    let ws = graph.workspace();
    let n = undir.num_nodes;
    if n <= 1 {
        return Ok((Default::default(), Default::default()));
    }

    let mut disc = ws.alloc_filled(n, 0_u32)?;
    let mut low = ws.alloc_filled(n, 0_u32)?;
    let mut parent = ws.alloc_filled(n, u32::MAX)?;
    let mut is_ap = ws.alloc_filled(n, false)?;
    let mut bridges = ws.with_capacity::<(u32, u32)>(n - 1)?;
    let mut timer = 0_u32;

    // Frame: (u, current_edge_pos, root_children_count)
    let mut stack = ws.with_capacity::<(u32, usize, u32)>(256)?;

    for root in 0..n {
        if disc[root] != 0 {
            continue;
        }
        timer += 1;
        disc[root] = timer;
        low[root] = timer;
        stack.push((root as u32, undir.indptr[root] as usize, 0))?;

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
                    stack.push((v_u32, undir.indptr[v] as usize, 0))?;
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
                        bridges.push((a, b))?;
                    }
                }
            }
        }
    }

    let aps = ws
        .collect((0..n).filter(|&u| is_ap[u]).map(|u| u as u32))?
        .into_column();
    bridges.sort_unstable();
    Ok((aps, bridges.into_column()))
}
