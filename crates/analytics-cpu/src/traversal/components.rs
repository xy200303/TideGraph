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

        // Scan each CSR row until the next descent. Save the cursor only
        // for a tree edge. A return resumes just after that edge.
        'search: while let Some((id, offset)) = call_stack.last_mut() {
            let id = *id;
            let u = id as usize;
            let row = &graph.indices[graph.indptr[u] as usize..graph.indptr[u + 1] as usize];
            for (pos, &neighbor) in row.iter().enumerate().skip(*offset as usize) {
                let v = neighbor as usize;
                if comp[v] != u32::MAX {
                    continue;
                }
                if dfn[v] == 0 {
                    timer += 1;
                    dfn[v] = timer;
                    low[v] = timer;
                    tarjan_stack.push(neighbor)?;
                    *offset = (pos + 1) as u32;
                    call_stack.push((neighbor, 0))?;
                    continue 'search;
                }
                low[u] = low[u].min(dfn[v]);
            }
            call_stack.pop();
            if let Some(&(parent, _)) = call_stack.last() {
                let p = parent as usize;
                low[p] = low[p].min(low[u]);
            }
            if low[u] == dfn[u] {
                while let Some(w) = tarjan_stack.pop() {
                    comp[w as usize] = next_comp;
                    if w == id {
                        break;
                    }
                }
                next_comp += 1;
            }
        }
    }

    Ok(())
}
