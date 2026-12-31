//! Resident BFS. Each vertex enters the queue at most once. A pull reads
//! immutable distances and publishes a compact hit mask at the layer barrier.
use super::UNREACHABLE_HOP;
use rayon::prelude::*;
use tg_core::{
    CsrGraph, Error, Result, ResultBuffer, Workspace, WorkspaceBuffer, workspace::PullWorkspace,
};

fn pull_layer_cpu(
    pull: &mut PullWorkspace,
    graph: &CsrGraph,
    dist: &mut [u32],
    depth: u32,
    queue: &mut WorkspaceBuffer<u32>,
) -> Result<()> {
    if let Some(csc) = &pull.incoming {
        pull_cpu_rayon(dist, depth, &mut pull.hits, |v| {
            &csc.srcs[csc.indptr[v]..csc.indptr[v + 1]]
        });
    } else {
        pull_cpu_rayon(dist, depth, &mut pull.hits, |v| {
            &graph.indices[graph.indptr[v] as usize..graph.indptr[v + 1] as usize]
        });
    }
    for (word, &bits) in pull.hits.iter().enumerate() {
        let mut active = bits;
        while active != 0 {
            let v = word * 64 + active.trailing_zeros() as usize;
            active &= active - 1;
            dist[v] = depth + 1;
            queue.push(v as u32)?;
        }
    }
    Ok(())
}

fn pull_cpu_rayon<'a>(
    dist: &[u32],
    depth: u32,
    hits: &mut [u64],
    incoming: impl Fn(usize) -> &'a [u32] + Sync,
) {
    hits.par_iter_mut().enumerate().for_each(|(word, mask)| {
        let first = word * 64;
        let mut bits = 0;
        for (bit, &d) in dist[first..dist.len().min(first.saturating_add(64))]
            .iter()
            .enumerate()
        {
            if d == UNREACHABLE_HOP
                && incoming(first + bit)
                    .iter()
                    .any(|&src| dist[src as usize] == depth)
            {
                bits |= 1u64 << bit;
            }
        }
        *mask = bits;
    });
}

#[inline]
fn push_row_cpu(
    graph: &CsrGraph,
    dist: &mut [u32],
    u: usize,
    depth: u32,
    mut enqueue: impl FnMut(u32) -> Result<()>,
) -> Result<()> {
    for &v in &graph.indices[graph.indptr[u] as usize..graph.indptr[u + 1] as usize] {
        let slot = &mut dist[v as usize];
        if *slot == UNREACHABLE_HOP {
            *slot = depth + 1;
            enqueue(v)?;
        }
    }
    Ok(())
}

fn layer_edges(graph: &CsrGraph, layer: &[u32]) -> usize {
    layer
        .iter()
        .map(|&u| graph.degrees[u as usize] as usize)
        .sum()
}

pub(super) fn bfs_queue_cpu_rayon(
    graph: &CsrGraph,
    source: u32,
    ws: &Workspace,
) -> Result<ResultBuffer<u32>> {
    let n = graph.num_nodes;
    if source as usize >= n {
        return Err(Error::InvalidArgument("invalid BFS source".into()));
    }
    let mut dist = ws.alloc_filled(n, UNREACHABLE_HOP)?;
    dist[source as usize] = 0;
    // Each edge can discover at most one vertex. Keep short searches on
    // the stack and promote only at a layer boundary, never mid-row.
    let mut inline = [0u32; super::ordered::SPARSE];
    inline[0] = source;
    let (mut first, mut len, mut depth) = (0, 1, 0);
    while first < len && len < n {
        ws.check_cancelled()?;
        let end = len;
        if layer_edges(graph, &inline[first..end]) > inline.len() - end {
            break;
        }
        for i in first..end {
            push_row_cpu(graph, &mut dist, inline[i] as usize, depth, |v| {
                inline[len] = v;
                len += 1;
                Ok(())
            })?;
        }
        first = end;
        depth += 1;
    }
    if first == len || len == n {
        return dist.into_result();
    }

    // At most one new vertex per edge, even if the graph has many isolates.
    let slots = n.min(graph.num_edges().saturating_add(1));
    let bytes = slots
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| Error::InvalidArgument("BFS queue size overflow".into()))?;
    let compact = super::ordered::workspace_bytes(n)?;
    let queue = if compact < bytes {
        match ws.try_lease_spare_bytes(bytes)? {
            Some(mut group) => group.try_buffer(slots)?,
            None => None,
        }
    } else {
        Some(ws.with_capacity(slots)?)
    };
    let Some(mut queue) = queue else {
        // Ordered traversal starts from a clean distance column. Only
        // the bounded prefix has been touched and no output was published.
        for &v in &inline[..len] {
            dist[v as usize] = UNREACHABLE_HOP;
        }
        let mut scratch = ws.lease_bytes(compact)?;
        super::ordered::bfs_ordered_cpu(graph, source, &mut dist, ws.cancellation(), &mut scratch)?;
        return dist.into_result();
    };
    queue.extend_from_slice(&inline[..len])?;
    let mut pull = None;
    let mut pull_allowed = n >= 512;
    let threshold = (graph.num_edges() / 14).max(256);
    while first < queue.len() && queue.len() < n {
        ws.check_cancelled()?;
        let end = queue.len();
        let dense = pull_allowed && layer_edges(graph, &queue[first..]) > threshold;
        if dense && pull.is_none() {
            pull = graph.try_pull_workspace()?;
            pull_allowed = pull.is_some();
        }
        if let Some(layer) = pull.as_mut().filter(|_| dense) {
            pull_layer_cpu(layer, graph, &mut dist, depth, &mut queue)?;
        } else {
            for i in first..end {
                push_row_cpu(graph, &mut dist, queue[i] as usize, depth, |v| {
                    queue.push(v)
                })?;
            }
        }
        first = end;
        depth += 1;
    }
    dist.into_result()
}
