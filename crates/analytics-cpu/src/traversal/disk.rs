//! Row passes borrow ordered source IDs. Each source may yield multiple
//! consecutive fragments. Empty sources need no callback.
use tg_core::{
    CancellationToken, CsrGraph, Error, Result,
    catalog::{RowSelection, SelectedRows},
};

pub(super) trait RowPass {
    fn visit(
        &mut self,
        nodes: impl Iterator<Item = usize>,
        consume: impl FnMut(&[u32], &[f32]) -> Result<()>,
    ) -> Result<()>;
}

impl RowPass for &CsrGraph {
    fn visit(
        &mut self,
        nodes: impl Iterator<Item = usize>,
        mut consume: impl FnMut(&[u32], &[f32]) -> Result<()>,
    ) -> Result<()> {
        for u in nodes {
            let row = self.indptr[u] as usize..self.indptr[u + 1] as usize;
            consume(&self.indices[row.clone()], &self.weights[row])?;
        }
        Ok(())
    }
}

pub(super) struct Stream<'a, 'b> {
    rows: &'a mut SelectedRows<'b>,
    cancel: CancellationToken,
}

impl<'a, 'b> Stream<'a, 'b> {
    pub(super) fn new(rows: &'a mut SelectedRows<'b>) -> Self {
        Self {
            rows,
            cancel: CancellationToken::default(),
        }
    }
}

struct Sources<I, F> {
    nodes: I,
    consume: F,
}

impl<I, F> RowSelection for Sources<I, F>
where
    I: Iterator<Item = usize>,
    F: FnMut(&[u32], &[f32]) -> Result<()>,
{
    fn next_source(&mut self) -> Result<Option<usize>> {
        Ok(self.nodes.next())
    }
    fn accept(&mut self, _: usize, indices: &[u32], weights: &[f32]) -> Result<()> {
        (self.consume)(indices, weights)
    }
}

impl RowPass for Stream<'_, '_> {
    fn visit(
        &mut self,
        nodes: impl Iterator<Item = usize>,
        consume: impl FnMut(&[u32], &[f32]) -> Result<()>,
    ) -> Result<()> {
        self.rows
            .visit(&mut Sources { nodes, consume }, &self.cancel)
    }
}

pub(super) fn toposort_cpu(graph: &CsrGraph, degrees: &mut [u32], order: &mut [u32]) -> Result<()> {
    kahn(graph, degrees, order)
}

pub(super) fn toposort_ooc_stream(
    rows: &mut SelectedRows<'_>,
    degrees: &mut [u32],
    order: &mut [u32],
) -> Result<()> {
    kahn(Stream::new(rows), degrees, order)
}

fn kahn(mut rows: impl RowPass, degrees: &mut [u32], order: &mut [u32]) -> Result<()> {
    let n = degrees.len();
    rows.visit(0..n, |indices, _| {
        for &v in indices {
            let d = &mut degrees[v as usize];
            *d = d
                .checked_add(1)
                .ok_or_else(|| Error::InvalidArgument("toposort in-degree exceeds u32".into()))?;
        }
        Ok(())
    })?;
    let mut end = 0;
    for (node, &d) in degrees.iter().enumerate() {
        if d == 0 {
            order[end] = node as u32;
            end += 1;
        }
    }
    let mut start = 0;
    while start < end {
        // The output doubles as the ready queue. Sorting within a layer gives
        // both inputs the same order and groups reads by disk block.
        let (ready, tail) = order.split_at_mut(end);
        ready[start..].sort_unstable();
        let mut count = 0;
        rows.visit(ready[start..].iter().map(|&u| u as usize), |indices, _| {
            for &v in indices {
                let d = &mut degrees[v as usize];
                *d = d.checked_sub(1).ok_or_else(|| {
                    Error::InvalidArgument("toposort adjacency changed during traversal".into())
                })?;
                if *d == 0 {
                    tail[count] = v;
                    count += 1;
                }
            }
            Ok(())
        })?;
        start = end;
        end += count;
    }
    if end != n {
        return Err(Error::InvalidArgument(format!(
            "cycle detected in directed graph: only {end} of {n} vertices are acyclic"
        )));
    }
    Ok(())
}
