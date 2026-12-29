//! Synchronous weighted voting over pre-allocated workspaces.
//! A directed vote uses the maximum incident weight per neighbor.

use rayon::prelude::*;
use tg_backend::{
    Implementation,
    community::{CONTRACT_VERSION, Entry, Kernel, LpaCsrWork, LpaStreamWork},
    lpa::{compact, vote_cpu},
    symmetric::{Rows, max_by_neighbor},
};
use tg_core::{CsrGraph, IncomingCscIndex, Result};

type Row = Vec<(u32, f32)>;

pub(crate) const LPA_CSR: Implementation = Implementation::Community(Kernel {
    name: "lpa_cpu_rayon",
    contract_version: CONTRACT_VERSION,
    entry: Entry::LpaCsr(lpa_cpu_rayon),
});

pub(crate) const LPA_STREAM: Implementation = Implementation::Community(Kernel {
    name: "lpa_ooc_stream",
    contract_version: CONTRACT_VERSION,
    entry: Entry::LpaStream(lpa_ooc_stream),
});

fn choose(row: &mut Row, directed: bool, labels: &[u32], u: usize, iter: u32) -> u32 {
    if directed {
        max_by_neighbor(row);
    }
    for pair in row.iter_mut() {
        pair.0 = labels[pair.0 as usize];
    }
    vote_cpu(row, labels[u], u as u32, iter)
}

/// Pure Rayon chunked weighted Label Propagation over pre-allocated row buffers.
/// Compacts final community labels in-place into `work.current` and returns `num_communities`.
pub fn lpa_cpu_rayon(
    g: &CsrGraph,
    incoming: Option<&IncomingCscIndex>,
    max_iters: u32,
    work: LpaCsrWork<'_>,
) -> usize {
    let LpaCsrWork {
        mut current,
        mut next,
        chunk_width,
        row_buffers,
    } = work;
    if current.is_empty() {
        return 0;
    }
    let width = chunk_width.max(1);
    let mut swapped = false;
    for iter in 0..max_iters.max(1) {
        let changed: usize = next
            .par_chunks_mut(width)
            .zip(row_buffers.par_iter_mut())
            .enumerate()
            .map(|(block, (out, row))| {
                let mut count = 0;
                for (i, slot) in out.iter_mut().enumerate() {
                    let u = block * width + i;
                    row.clear();
                    row.extend(
                        (g.indptr[u] as usize..g.indptr[u + 1] as usize)
                            .map(|j| (g.indices[j], g.weights[j])),
                    );
                    if let Some(r) = incoming {
                        for j in r.indptr[u]..r.indptr[u + 1] {
                            if r.srcs[j] as usize != u {
                                row.push((r.srcs[j], g.weights[r.edge_ids[j]]));
                            }
                        }
                    }
                    *slot = choose(row, g.directed, current, u, iter);
                    count += usize::from(*slot != current[u]);
                }
                count
            })
            .sum();
        std::mem::swap(&mut current, &mut next);
        swapped = !swapped;
        if changed == 0 {
            break;
        }
    }
    let groups = compact(current, next);
    if swapped {
        next.copy_from_slice(current);
    }
    groups
}

/// Pure out-of-core streaming weighted Label Propagation over a pre-allocated row buffer.
/// Compacts final community labels in-place into `work.current` and returns `num_communities`.
pub fn lpa_ooc_stream(
    rows: &mut Rows<'_>,
    directed: bool,
    max_iters: u32,
    work: LpaStreamWork<'_>,
) -> Result<usize> {
    let LpaStreamWork {
        mut current,
        mut next,
        row_buffer,
    } = work;
    if current.is_empty() {
        return Ok(0);
    }
    let mut swapped = false;
    for iter in 0..max_iters.max(1) {
        let mut changed = false;
        rows.visit(|u, indices, weights, incoming| {
            row_buffer.clear();
            row_buffer.extend(indices.iter().copied().zip(weights.iter().copied()));
            if let Some(r) = incoming {
                r.visit(u, |v, w| row_buffer.push((v, w)))?;
            }
            next[u] = choose(row_buffer, directed, current, u, iter);
            changed |= next[u] != current[u];
            Ok(())
        })?;
        std::mem::swap(&mut current, &mut next);
        swapped = !swapped;
        if !changed {
            break;
        }
    }
    let groups = compact(current, next);
    if swapped {
        next.copy_from_slice(current);
    }
    Ok(groups)
}
