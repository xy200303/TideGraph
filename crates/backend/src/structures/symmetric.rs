//! One source window, with a paged incoming column for directed inputs.
//! The incoming column preserves original weights and source order. Only
//! its row directory must remain resident throughout the iterations.

use tg_core::{
    DiskGraphCatalog, Error, Headroom, Reservation, Resource, Result,
    workspace::{PAGE_NODES, PageLayout, VertexPages},
};

pub fn column<T: Copy>(n: usize, value: T) -> Result<Vec<T>> {
    tg_core::workspace::staging::filled(n, value)
}

/// Collapse a directed neighborhood by vertex. Only the largest
/// incident weight votes. Already-undirected votes keep multiplicity.
pub fn max_by_neighbor(row: &mut [(u32, f32)]) -> usize {
    row.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    let mut count = 0;
    for i in 0..row.len() {
        if count == 0 || row[i].0 != row[count - 1].0 {
            row[count] = row[i];
            count += 1;
        }
    }
    count
}

pub struct Incoming {
    indptr: Vec<usize>,
    pages: VertexPages<u64>,
    _index: Reservation,
}

fn changed() -> Error {
    Error::InvalidArgument("edge counts changed during projection".into())
}

impl Incoming {
    fn build(catalog: &DiskGraphCatalog) -> Result<Self> {
        let budget = catalog.resource_budget();
        let n = catalog.num_nodes;
        let index = budget.reserve_output::<usize>(n + 1)?;
        let _cursors = budget.reserve_output::<usize>(n)?;
        let mut indptr = column(n + 1, 0usize)?;
        for chunk in 0..catalog.num_chunks {
            let c = catalog.read_chunk(chunk)?;
            for v in c.indices {
                indptr[v as usize + 1] += 1;
            }
        }
        for i in 0..n {
            indptr[i + 1] += indptr[i];
        }
        if indptr[n] != catalog.num_edges {
            return Err(changed());
        }
        let mut cursor = column(n, 0usize)?;
        cursor.copy_from_slice(&indptr[..n]);
        let layout = PageLayout::<u64>::for_entries(catalog.num_edges, 64 << 20)?;
        let root = std::env::temp_dir();
        let mut grant = budget.reserve_measured(
            &[
                (Resource::Host, layout.minimum_bytes()),
                (Resource::Scratch(0), layout.scratch_bytes()),
            ],
            || {
                let now = Headroom::local(Some(&root));
                [
                    (Resource::Host, now.default_host_bytes().unwrap_or(0)),
                    (Resource::Scratch(0), now.scratch_bytes.unwrap_or(0)),
                ]
            },
        )?;
        let mut pages = VertexPages::new(layout, 0, &root, &mut grant)?;
        for chunk in 0..catalog.num_chunks {
            let c = catalog.read_chunk(chunk)?;
            for (i, p) in c.indptr.windows(2).enumerate() {
                let source = ((c.start_node + i) as u64) << 32;
                for j in p[0] as usize..p[1] as usize {
                    let v = c.indices[j] as usize;
                    let pos = cursor[v];
                    if pos >= indptr[v + 1] {
                        return Err(changed());
                    }
                    pages.page_mut(pos / PAGE_NODES)?[pos % PAGE_NODES] =
                        source | u64::from(c.weights[j].to_bits());
                    cursor[v] += 1;
                }
            }
        }
        if cursor != indptr[1..] {
            return Err(changed());
        }
        Ok(Self {
            indptr,
            pages,
            _index: index,
        })
    }

    pub fn visit(&mut self, u: usize, mut f: impl FnMut(u32, f32)) -> Result<()> {
        let mut pos = self.indptr[u];
        let end = self.indptr[u + 1];
        while pos < end {
            let page = self.pages.page(pos / PAGE_NODES)?;
            let count = (end - pos).min(page.len() - pos % PAGE_NODES);
            for &packed in &page[pos % PAGE_NODES..pos % PAGE_NODES + count] {
                let source = (packed >> 32) as u32;
                if source as usize != u {
                    f(source, f32::from_bits(packed as u32));
                }
            }
            pos += count;
        }
        Ok(())
    }
}

pub struct Rows<'a> {
    catalog: &'a DiskGraphCatalog,
    incoming: Option<Incoming>,
    _window: Reservation,
}

impl<'a> Rows<'a> {
    pub fn new(catalog: &'a DiskGraphCatalog) -> Result<Self> {
        let window = catalog
            .resource_budget()
            .reserve_output::<u8>(catalog.single_window_bytes()?)?;
        let incoming = if catalog.directed && catalog.num_edges > 0 {
            Some(Incoming::build(catalog)?)
        } else {
            None
        };
        Ok(Self {
            catalog,
            incoming,
            _window: window,
        })
    }

    pub fn num_nodes(&self) -> usize {
        self.catalog.num_nodes
    }

    pub fn max_row(&self) -> usize {
        let reverse = self
            .incoming
            .as_ref()
            .and_then(|r| r.indptr.windows(2).map(|p| p[1] - p[0]).max())
            .unwrap_or_default();
        self.catalog.max_degree as usize + reverse
    }

    pub fn visit(
        &mut self,
        mut row: impl FnMut(usize, &[u32], &[f32], Option<&mut Incoming>) -> Result<()>,
    ) -> Result<()> {
        for chunk in 0..self.catalog.num_chunks {
            self.visit_chunk(chunk, &mut row)?;
        }
        Ok(())
    }

    pub fn visit_chunk(
        &mut self,
        chunk: usize,
        mut row: impl FnMut(usize, &[u32], &[f32], Option<&mut Incoming>) -> Result<()>,
    ) -> Result<()> {
        let c = self.catalog.read_chunk(chunk)?;
        for (i, p) in c.indptr.windows(2).enumerate() {
            let range = p[0] as usize..p[1] as usize;
            row(
                c.start_node + i,
                &c.indices[range.clone()],
                &c.weights[range],
                self.incoming.as_mut(),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tg_core::{CsrGraph, ResourceBudget, artifact::staging_dir, export_graph_ipc};

    #[test]
    fn one_frame_replays_sources_and_weights_and_releases_after_denial() -> Result<()> {
        let root = staging_dir(&std::env::temp_dir())?;
        let prefix = root.join("star");
        let n = 2 * PAGE_NODES + 7;
        let edges: Vec<_> = (1..n as u32).map(|u| (u, 0, u as f32 + 0.5)).collect();
        export_graph_ipc(&CsrGraph::from_edges(Some(n), &edges, true)?, &prefix)?;
        let layout = PageLayout::<u64>::for_entries(edges.len(), 64 << 20)?;
        let disk = Resource::Scratch(0);
        let needed = 1 + (2 * n + 1) * size_of::<usize>() + layout.minimum_bytes();
        let budget = ResourceBudget::new(
            "projection",
            [
                (Resource::Host, (needed * 5).div_ceil(4)),
                (disk, layout.scratch_bytes() - 1),
            ],
        );
        {
            let catalog = DiskGraphCatalog::scan_ipc(&prefix, 97)?.retain_mount(
                budget.reserve(&[(Resource::Host, 1)])?,
                1,
                Arc::clone(&budget),
            )?;
            assert!(matches!(
                Incoming::build(&catalog),
                Err(Error::BudgetExceeded {
                    resource: Resource::Scratch(0),
                    ..
                })
            ));
            assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 1);
            assert_eq!(budget.usage(disk)?.reserved_bytes, 0);
            budget.set_limit(disk, Some(layout.scratch_bytes()))?;
            let mut incoming = Incoming::build(&catalog)?;
            let mut count = 0usize;
            incoming.visit(0, |v, w| {
                assert_eq!((v, w.to_bits()), (edges[count].0, edges[count].2.to_bits()));
                count += 1;
            })?;
            assert_eq!(count, edges.len());
            let io = incoming.pages.stats();
            assert_eq!(io.peak_frames, 1);
            assert!(io.reads >= 2 && io.writes >= 2);
            drop(incoming);
            assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 1);
            assert_eq!(budget.usage(disk)?.reserved_bytes, 0);
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
