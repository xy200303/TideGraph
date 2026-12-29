//! Hooks go from a larger root to a smaller vertex. After all workers join,
//! following one parent in ascending ID order gives the final dense label.
//! No root dictionary, second output column or final pointer-jumping pass.
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use tg_backend::{
    Implementation,
    wcc::{CONTRACT_VERSION, Entry, Kernel, Work},
};
use tg_core::{CancellationToken, CsrChunk, CsrGraph, DiskGraphCatalog, Result, catalog::EdgeScan};

mod paged;

const fn register(name: &'static str, entry: Entry) -> Implementation {
    Implementation::Wcc(Kernel {
        contract_version: CONTRACT_VERSION,
        name,
        entry,
    })
}

pub(super) const RESIDENT: Implementation = register("wcc_cpu_rayon", Entry::Csr(wcc_cpu_rayon));
pub(super) const CHUNKS: Implementation = register("wcc_ooc_stream", Entry::Chunks(wcc_ooc_stream));
pub(super) const PREFETCH: Implementation =
    register("wcc_ooc_prefetch", Entry::Prefetch(wcc_ooc_prefetch));
pub(super) const PAGED: Implementation =
    register("wcc_ooc_paged", Entry::Paged(paged::wcc_ooc_paged));

fn initialize<'a>(labels: &'a mut [u32], cancel: &CancellationToken) -> Result<&'a [AtomicU32]> {
    cancel.check()?;
    labels
        .par_iter_mut()
        .enumerate()
        .for_each(|(u, slot)| *slot = u as u32);
    const {
        assert!(
            size_of::<u32>() == size_of::<AtomicU32>()
                && align_of::<u32>() == align_of::<AtomicU32>()
        )
    }
    // SAFETY: the exclusive borrow is initialized and aligned for AtomicU32.
    // Only same-width atomics access it until Rayon has joined and this borrow ends.
    Ok(unsafe { std::slice::from_raw_parts(labels.as_mut_ptr().cast(), labels.len()) })
}

#[inline]
fn link(parents: &[AtomicU32], u: u32, v: u32) {
    let mut a = parents[u as usize].load(Relaxed);
    let mut b = parents[v as usize].load(Relaxed);
    while a != b {
        let high = a.max(b);
        let low = a.min(b);
        match parents[high as usize].compare_exchange_weak(high, low, Relaxed, Relaxed) {
            Ok(_) => break,
            Err(actual) => {
                a = parents[actual as usize].load(Relaxed);
                b = parents[low as usize].load(Relaxed);
            }
        }
    }
}

use tg_backend::wcc::compact;

pub(super) fn wcc_cpu_rayon(
    graph: &CsrGraph,
    labels: &mut [u32],
    cancel: &CancellationToken,
) -> Result<Work> {
    let parents = initialize(labels, cancel)?;
    let n = graph.num_nodes;
    // Join two neighbors per row first. Compress between rounds so the
    // remaining edges inside large components usually hit equal parents.
    for round in 0..2 {
        cancel.check()?;
        (0..n).into_par_iter().for_each(|u| {
            let pos = graph.indptr[u] as usize + round;
            if pos < graph.indptr[u + 1] as usize {
                link(parents, u as u32, graph.indices[pos]);
            }
        });
        parents.par_iter().for_each(|slot| {
            let mut p = slot.load(Relaxed);
            loop {
                let gp = parents[p as usize].load(Relaxed);
                if gp == p {
                    break;
                }
                slot.store(gp, Relaxed);
                p = gp;
            }
        });
    }
    rows_cpu_rayon(parents, 0, &graph.indptr, &graph.indices, 2, cancel)?;
    Ok(Work {
        components: compact(labels, cancel)?,
        entries: graph.indices.len(),
        chunks_read: 0,
        pages_read: 0,
    })
}

fn rows_cpu_rayon(
    parents: &[AtomicU32],
    first: usize,
    indptr: &[i64],
    indices: &[u32],
    skip: usize,
    cancel: &CancellationToken,
) -> Result<()> {
    (0..indptr.len() - 1).into_par_iter().try_for_each(|row| {
        if row % 1024 == 0 {
            cancel.check()?;
        }
        let end = indptr[row + 1] as usize;
        let start = (indptr[row] as usize + skip).min(end);
        for block in indices[start..end].chunks(65536) {
            if block.len() == 65536 {
                cancel.check()?;
            }
            for &v in block {
                link(parents, (first + row) as u32, v);
            }
        }
        Ok(())
    })
}

fn join_chunk(parents: &[AtomicU32], chunk: &CsrChunk, cancel: &CancellationToken) -> Result<()> {
    rows_cpu_rayon(
        parents,
        chunk.start_node,
        &chunk.indptr,
        &chunk.indices,
        0,
        cancel,
    )
}

fn wcc_ooc_prefetch(
    disk: &DiskGraphCatalog,
    labels: &mut [u32],
    cancel: &CancellationToken,
) -> Result<Work> {
    let parents = initialize(labels, cancel)?;
    disk.stream_chunks_ping_pong(|chunk| join_chunk(parents, &chunk, cancel))?;
    Ok(Work {
        components: compact(labels, cancel)?,
        entries: disk.num_edges,
        chunks_read: disk.num_chunks,
        pages_read: disk.num_chunks,
    })
}

fn wcc_ooc_stream(
    scan: EdgeScan<'_>,
    labels: &mut [u32],
    cancel: &CancellationToken,
) -> Result<Work> {
    let parents = initialize(labels, cancel)?;
    let pages_read = scan.for_each_page(cancel, |page| {
        rows_cpu_rayon(
            parents,
            page.start_node,
            page.indptr,
            page.indices,
            0,
            cancel,
        )
    })?;
    Ok(Work {
        components: compact(labels, cancel)?,
        entries: scan.num_edges(),
        chunks_read: scan.num_chunks(),
        pages_read,
    })
}
