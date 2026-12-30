//! Iterative Tarjan. The operator bounds both stacks by min(nodes, edges)
//! after trimming. A vertex left in the search has at least one incoming arc.
use tg_core::{CsrGraph, Error, Result, Workspace};

pub(super) fn scc_undirected_cpu_rayon(graph: &CsrGraph, labels: &mut [u32]) -> Result<()> {
    crate::wcc::wcc_cpu_rayon(graph, labels, &Default::default())?;
    Ok(())
}

pub(super) fn scc_tarjan_cpu(graph: &CsrGraph, comp: &mut [u32], ws: &Workspace) -> Result<()> {
    let n = graph.num_nodes;
    let active = n.min(graph.num_edges());
    let bytes = n
        .checked_mul(2 * size_of::<u32>())
        .and_then(|a| a.checked_add(active.checked_mul(3 * size_of::<u32>())?))
        .ok_or_else(|| Error::InvalidArgument("Tarjan workspace overflow".into()))?;
    let mut group = ws.lease_bytes(bytes)?;
    let mut dfn = group.filled(n, 0u32)?;
    let mut low = group.filled(n, 0u32)?;
    let mut tarjan_stack = group.buffer::<u32>(active)?;
    let mut call_stack = group.buffer::<(u32, u32)>(active)?;
    comp.fill(u32::MAX);
    let mut next_comp = 0_u32;

    // Step 1: Fast trim of trivial 0-outdegree or 0-indegree singleton SCCs.
    // Before discovery low doubles as the incoming-edge flag.
    for &v in &graph.indices {
        low[v as usize] = 1;
    }
    for (u, comp_slot) in comp.iter_mut().enumerate() {
        if graph.degrees[u] == 0 || low[u] == 0 {
            *comp_slot = next_comp;
            next_comp += 1;
        }
    }

    // Step 2: Non-recursive iterative Tarjan over remaining core vertices.
    let mut timer = 0_u32;

    for start in 0..n {
        if comp[start] != u32::MAX || dfn[start] != 0 {
            continue;
        }

        timer += 1;
        dfn[start] = timer;
        low[start] = timer;
        tarjan_stack.push(start as u32)?;
        call_stack.push((start as u32, 0))?;

        while let Some((u_u32, edge_pos)) = call_stack.last_mut() {
            let u = *u_u32 as usize;
            let degree = graph.degrees[u];

            if *edge_pos < degree {
                let v = graph.indices[graph.indptr[u] as usize + *edge_pos as usize] as usize;
                *edge_pos += 1;

                if comp[v] != u32::MAX {
                    continue;
                }
                if dfn[v] == 0 {
                    timer += 1;
                    dfn[v] = timer;
                    low[v] = timer;
                    tarjan_stack.push(v as u32)?;
                    call_stack.push((v as u32, 0))?;
                } else if dfn[v] < low[u] {
                    // Discovered and still unlabelled implies membership on the stack.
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
                        comp[w] = cid;
                        if w == finished_u {
                            break;
                        }
                    }
                }
            }
        }
    }

    Ok(())
}
