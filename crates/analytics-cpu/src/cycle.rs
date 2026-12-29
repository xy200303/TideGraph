//! Non-recursive 3-color DFS directed/undirected cycle finder (`compute_find_cycle_cpu`).

use tg_core::{CsrGraph, Error, Result};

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
