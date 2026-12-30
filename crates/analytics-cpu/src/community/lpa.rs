//! Synchronous weighted voting over task-local workspaces.
//! A directed vote uses the maximum incident weight per neighbor.

use rayon::prelude::*;
use tg_backend::{
    Implementation,
    community::{Entry, Kernel, Labels},
    lpa::{compact, vote_cpu},
    symmetric::{Rows, max_by_neighbor},
};
use tg_core::{CsrGraph, IncomingCscIndex, Result, Workspace, WorkspaceBuffer};

type Row = WorkspaceBuffer<(u32, f32)>;

pub(crate) const LPA_CSR: Implementation = Implementation::Community(Kernel {
    name: "lpa_cpu_rayon",
    entry: Entry::LpaCsr(lpa_cpu_rayon),
});

pub(crate) const LPA_STREAM: Implementation = Implementation::Community(Kernel {
    name: "lpa_ooc_stream",
    entry: Entry::LpaStream(lpa_ooc_stream),
});

fn choose(row: &mut Row, directed: bool, labels: &[u32], u: usize, iter: u32) -> u32 {
    if directed {
        let keep = max_by_neighbor(row);
        row.truncate(keep);
    }
    for pair in row.iter_mut() {
        pair.0 = labels[pair.0 as usize];
    }
    vote_cpu(row, labels[u], u as u32, iter)
}

fn labels(ws: &Workspace, n: usize) -> Result<(WorkspaceBuffer<u32>, WorkspaceBuffer<u32>)> {
    Ok((
        ws.collect((0..n).map(|u| u as u32))?,
        ws.alloc_filled(n, 0)?,
    ))
}

pub fn lpa_cpu_rayon(
    g: &CsrGraph,
    incoming: Option<&IncomingCscIndex>,
    max_iters: u32,
    ws: &Workspace,
) -> Labels {
    let n = g.num_nodes;
    let (mut current, mut next) = labels(ws, n)?;
    let width = n.div_ceil(rayon::current_num_threads()).max(1);
    let mut buffers = ws.with_capacity(n.div_ceil(width))?;
    for _ in 0..n.div_ceil(width) {
        buffers.push(ws.buffer()?)?;
    }
    for iter in 0..max_iters.max(1) {
        let changed = next
            .par_chunks_mut(width)
            .zip(buffers.par_iter_mut())
            .enumerate()
            .map(|(block, (out, row))| -> Result<usize> {
                let mut count = 0;
                for (i, slot) in out.iter_mut().enumerate() {
                    let u = block * width + i;
                    row.clear();
                    let range = g.indptr[u] as usize..g.indptr[u + 1] as usize;
                    let extra = incoming.map_or(0, |r| r.indptr[u + 1] - r.indptr[u]);
                    row.try_reserve(range.len() + extra)?;
                    for j in range {
                        row.push((g.indices[j], g.weights[j]))?;
                    }
                    if let Some(r) = incoming {
                        for j in r.indptr[u]..r.indptr[u + 1] {
                            if r.srcs[j] as usize != u {
                                row.push((r.srcs[j], g.weights[r.edge_ids[j]]))?;
                            }
                        }
                    }
                    *slot = choose(row, g.directed, &current, u, iter);
                    count += usize::from(*slot != current[u]);
                }
                Ok(count)
            })
            .try_reduce(|| 0, |a, b| Ok(a + b))?;
        std::mem::swap(&mut current, &mut next);
        if changed == 0 {
            break;
        }
    }
    let groups = compact(&mut current, &mut next);
    Ok((current.into_result()?, groups))
}

pub fn lpa_ooc_stream(
    rows: &mut Rows<'_>,
    directed: bool,
    max_iters: u32,
    ws: &Workspace,
) -> Labels {
    let (mut current, mut next) = labels(ws, rows.num_nodes())?;
    let mut row = ws.buffer()?;
    for iter in 0..max_iters.max(1) {
        let mut changed = false;
        rows.visit(|u, indices, weights, incoming| {
            row.clear();
            row.try_reserve(indices.len())?;
            for (&v, &w) in indices.iter().zip(weights) {
                row.push((v, w))?;
            }
            if let Some(r) = incoming {
                let mut status = Ok(());
                r.visit(u, |v, w| {
                    if status.is_ok() {
                        status = row.push((v, w));
                    }
                })?;
                status?;
            }
            next[u] = choose(&mut row, directed, &current, u, iter);
            changed |= next[u] != current[u];
            Ok(())
        })?;
        std::mem::swap(&mut current, &mut next);
        if !changed {
            break;
        }
    }
    let groups = compact(&mut current, &mut next);
    Ok((current.into_result()?, groups))
}
