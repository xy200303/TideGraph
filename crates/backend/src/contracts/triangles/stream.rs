//! Keep only one decoded chunk. A bounded window of forward rows is
//! joined to target rows in chunk order, using the paged reverse index
//! for directed graphs. No graph-wide DAG or symmetric CSR is built.
use super::{TriangleResult, forward, simple_edges, summary};
use crate::symmetric::{Incoming, Rows};
use tg_core::workspace::staging::column as staging;
use tg_core::{DiskGraphCatalog, Error, Result, WorkspaceBuffer};

/// A device may defer work until its batch fills. The borrowed rows expire
/// at the end of push. Each match increments all three vertices exactly once.
pub trait Intersection {
    fn push(&mut self, edge: (u32, u32), a: &[u32], b: &[u32], counts: &mut [u64]) -> Result<()>;
    /// Flush pending increments and forget all cached rows. The next batch
    /// may supply a different slice for a previously seen vertex.
    fn finish(&mut self, counts: &mut [u64]) -> Result<()>;
}

fn project(
    row: &mut Vec<u32>,
    u: usize,
    indices: &[u32],
    reverse: Option<&mut Incoming>,
) -> Result<()> {
    row.clear();
    row.extend_from_slice(indices);
    if let Some(r) = reverse {
        r.visit(u, |v, _| row.push(v))?;
    }
    if !row.is_sorted() {
        row.sort_unstable();
    }
    row.dedup();
    row.retain(|&v| v as usize != u);
    Ok(())
}

// A vertex of degree d has at most d forward neighbors and each has
// degree at least d. Their total degree is bounded by twice the edge count.
fn bound(d: u32, edges: usize) -> usize {
    let d = d as usize;
    d.min(edges.saturating_mul(2) / d.max(1))
}

struct Window {
    indptr: WorkspaceBuffer<usize>,
    indices: WorkspaceBuffer<u32>,
    pairs: WorkspaceBuffer<(u32, u32)>,
    limit: usize,
}

impl Window {
    fn new(catalog: &DiskGraphCatalog, edges: usize, largest: usize) -> Result<Self> {
        let rows = catalog.chunk_nodes.min(catalog.num_nodes);
        let mut limit = edges.min(256 * 1024).max(largest);
        let mut quota = loop {
            let bytes = (rows + 1)
                .saturating_mul(size_of::<usize>())
                .saturating_add(limit.saturating_mul(12));
            match catalog.workspace().lease_bytes(bytes) {
                Err(Error::BudgetExceeded { .. }) if limit > largest => {
                    limit = limit.div_ceil(2).max(largest)
                }
                result => break result?,
            }
        };
        Ok(Self {
            indptr: quota.buffer(rows + 1)?,
            indices: quota.buffer(limit)?,
            pairs: quota.buffer(limit)?,
            limit,
        })
    }

    fn collect(
        &mut self,
        source: &mut Rows<'_>,
        chunk: usize,
        start: usize,
        degrees: &[u32],
        scratch: &mut Vec<u32>,
    ) -> Result<usize> {
        self.indptr.clear();
        self.indptr.push(0)?;
        self.indices.clear();
        self.pairs.clear();
        let mut end = start;
        source.visit_chunk(chunk, |u, indices, _, r| {
            if u != end {
                return Ok(());
            }
            project(scratch, u, indices, r)?;
            if scratch.len() != degrees[u] as usize {
                return Err(Error::InvalidArgument(
                    "simple degree changed during join".into(),
                ));
            }
            scratch.retain(|&v| forward(degrees, u, v));
            if self.indices.len() + scratch.len() > self.limit {
                if u == start {
                    return Err(Error::InvalidArgument(
                        "forward degree exceeds window".into(),
                    ));
                }
                return Ok(());
            }
            // Rows with fewer than two forward neighbors cannot start a wedge.
            if scratch.len() >= 2 {
                for &v in scratch.iter() {
                    self.pairs.push((v, u as u32))?;
                }
                self.indices.extend_from_slice(scratch)?;
            }
            self.indptr.push(self.indices.len())?;
            end += 1;
            Ok(())
        })?;
        self.pairs.sort_unstable();
        Ok(end)
    }
}

pub fn stream<K: Intersection>(
    catalog: &DiskGraphCatalog,
    init: impl FnOnce(usize, usize) -> Result<K>,
) -> Result<TriangleResult> {
    let ws = catalog.workspace();
    let n = catalog.num_nodes;
    let mut degrees = ws.alloc_filled(n, 0u32)?;
    let mut counts = ws.alloc_filled(n, 0u64)?;
    let mut source = Rows::new(catalog)?;
    let max_row = source.max_row();
    let _scratch = ws.lease_bytes(max_row * size_of::<u32>())?;
    let mut scratch = staging(max_row)?;
    source.visit(|u, indices, _, r| {
        project(&mut scratch, u, indices, r)?;
        degrees[u] = scratch.len() as u32;
        Ok(())
    })?;
    let edges = simple_edges(&degrees)?;
    let largest = degrees.iter().map(|&d| bound(d, edges)).max().unwrap_or(0);
    if largest < 2 || edges < 3 {
        drop((source, scratch, _scratch));
        return summary(counts.into_result()?, &degrees, &ws);
    }
    let mut window = Window::new(catalog, edges, largest)?;
    let mut kernel = init(edges, largest)?;
    let mut start = 0;
    while start < n {
        let chunk = start / catalog.chunk_nodes;
        let end = window.collect(&mut source, chunk, start, &degrees, &mut scratch)?;
        if end <= start {
            return Err(Error::InvalidArgument("missing triangle source".into()));
        }
        for group in window.pairs.chunk_by(|a, b| {
            a.0 as usize / catalog.chunk_nodes == b.0 as usize / catalog.chunk_nodes
        }) {
            let target = group[0].0 as usize / catalog.chunk_nodes;
            let mut pending = group;
            source.visit_chunk(target, |v, indices, _, r| {
                if pending.first().is_none_or(|p| p.0 as usize != v) {
                    return Ok(());
                }
                project(&mut scratch, v, indices, r)?;
                if scratch.len() != degrees[v] as usize {
                    return Err(Error::InvalidArgument(
                        "target degree changed during join".into(),
                    ));
                }
                scratch.retain(|&w| forward(&degrees, v, w));
                let k = pending.partition_point(|p| p.0 as usize == v);
                if !scratch.is_empty() {
                    for &(_, u) in &pending[..k] {
                        let i = u as usize - start;
                        let a = &window.indices[window.indptr[i]..window.indptr[i + 1]];
                        kernel.push((u, v as u32), a, &scratch, &mut counts)?;
                    }
                }
                pending = &pending[k..];
                Ok(())
            })?;
            if !pending.is_empty() {
                return Err(Error::InvalidArgument("missing triangle target".into()));
            }
        }
        start = end;
    }
    kernel.finish(&mut counts)?;
    drop((kernel, window, source, scratch, _scratch));
    summary(counts.into_result()?, &degrees, &ws)
}
