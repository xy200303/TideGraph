//! Bind once per sampler. Incoming scans retain original orientation and
//! use a warm CSC only when it has the original edge positions.
use super::{Graph, SampleDirection, SampleOptions};
use crate::identity::catalog_source as source;
use std::sync::Arc;
use tg_core::{CsrChunk, CsrGraph, DiskGraphCatalog, Error, Result};

#[derive(Clone)]
pub(super) enum Access {
    Partitions(Arc<dyn super::NeighborPartitions>),
    Remote {
        source: Arc<dyn super::RemoteNeighborRows>,
        disk_version: Option<String>,
    },
    Out(Arc<CsrGraph>),
    In(Arc<CsrGraph>),
    Disk {
        catalog: Arc<DiskGraphCatalog>,
        version: String,
        window: usize,
    },
}

#[derive(Clone, Copy, Default)]
pub(super) struct Edge {
    pub src: u32,
    pub dst: u32,
    pub weight: f32,
    pub time_ms: i64,
}

struct Rows<'a> {
    first: usize,
    indptr: &'a [i64],
    indices: &'a [u32],
    weights: &'a [f32],
    times: Option<&'a [i64]>,
}

impl<'a> From<&'a CsrGraph> for Rows<'a> {
    fn from(csr: &'a CsrGraph) -> Self {
        Self {
            first: 0,
            indptr: &csr.indptr,
            indices: &csr.indices,
            weights: &csr.weights,
            times: csr.timestamps_ms.as_deref(),
        }
    }
}

impl<'a> From<&'a CsrChunk> for Rows<'a> {
    fn from(block: &'a CsrChunk) -> Self {
        Self {
            first: block.start_node,
            indptr: &block.indptr,
            indices: &block.indices,
            weights: &block.weights,
            times: block.timestamps_ms.as_deref(),
        }
    }
}

impl Rows<'_> {
    #[inline]
    fn edge(&self, src: u32, pos: usize) -> Edge {
        Edge {
            src,
            dst: self.indices[pos],
            weight: self.weights[pos],
            time_ms: self.times.map_or(0, |ts| ts[pos]),
        }
    }

    fn outgoing(
        &self,
        roots: &[u32],
        start: usize,
        visit: &mut impl FnMut(usize, Edge) -> Result<()>,
    ) -> Result<()> {
        for (i, &src) in roots.iter().enumerate() {
            let row = src as usize - self.first;
            for pos in self.indptr[row] as usize..self.indptr[row + 1] as usize {
                visit(start + i, self.edge(src, pos))?;
            }
        }
        Ok(())
    }

    fn incoming_scan(
        &self,
        roots: &[u32],
        opts: &SampleOptions,
        visit: &mut impl FnMut(usize, Edge) -> Result<()>,
    ) -> Result<()> {
        for (row, span) in self.indptr.windows(2).enumerate() {
            for pos in span[0] as usize..span[1] as usize {
                if pos % 4096 == 0 {
                    opts.cancellation.check()?;
                }
                if let Ok(i) = roots.binary_search(&self.indices[pos]) {
                    visit(i, self.edge((row + self.first) as u32, pos))?;
                }
            }
        }
        Ok(())
    }
}

impl Access {
    pub fn bind(graph: &Graph, direction: SampleDirection) -> Result<Self> {
        if let Some(catalog) = graph.as_disk_catalog_arc() {
            return Ok(Self::Disk {
                version: source(&catalog).version()?,
                window: catalog.single_window_bytes()?,
                catalog,
            });
        }
        graph.view()?.dispatch(
            |fragment| {
                if !fragment.is_single_partition()
                    || fragment.global_num_nodes != fragment.csr.num_nodes
                {
                    return Err(Error::InvalidArgument(
                        "local sampling requires a whole graph".into(),
                    ));
                }
                let csr = fragment.csr.clone();
                if csr
                    .timestamps_ms
                    .as_ref()
                    .is_some_and(|ts| ts.len() != csr.num_edges())
                {
                    return Err(Error::InvalidArgument(
                        "sample timestamp length mismatch".into(),
                    ));
                }
                Ok(match direction {
                    SampleDirection::Outgoing => Self::Out(csr),
                    SampleDirection::Incoming => Self::In(csr),
                })
            },
            |_| Err(Error::Internal("unexpected disk graph".into())),
        )
    }

    pub fn verify(&self) -> Result<()> {
        if let Self::Disk {
            catalog, version, ..
        } = self
        {
            source(catalog).verify(version)?;
        }
        Ok(())
    }

    pub fn window_bytes(&self) -> usize {
        match self {
            Self::Disk { window, .. } => *window,
            _ => 0,
        }
    }
}

impl super::NeighborSampler {
    /// All paths visit a root's eligible edges in stable CSR order. Input
    /// rows and edge attributes stay borrowed for a single pass only.
    pub(super) fn visit(
        &self,
        roots: &[u32],
        reads: &mut usize,
        mut emit: impl FnMut(usize, Edge) -> Result<()>,
    ) -> Result<()> {
        if roots.is_empty() {
            return Ok(());
        }
        let opts = &self.options;
        let mut visited = 0usize;
        let mut visit = |i, edge: Edge| {
            visited += 1;
            if visited.is_multiple_of(4096) {
                opts.cancellation.check()?;
            }
            // Count and draw use the same filtered population, including CSC
            // rows and partition mirrors. Edges retain their original direction.
            if opts.cutoff_ms.is_none_or(|cutoff| edge.time_ms <= cutoff)
                && self
                    .excluded
                    .as_ref()
                    .is_none_or(|keys| keys.binary_search(&(edge.src, edge.dst)).is_err())
            {
                emit(i, edge)?;
            }
            Ok(())
        };
        match &self.access {
            Access::Remote { source, .. } => {
                source.visit(roots, opts, &mut |i, src, dst, weight| {
                    visit(
                        i,
                        Edge {
                            src,
                            dst,
                            weight,
                            time_ms: 0,
                        },
                    )
                })
            }
            Access::Partitions(parts) => {
                super::partitions::visit(parts.as_ref(), roots, opts, &mut visit)
            }
            Access::Out(csr) => Rows::from(csr.as_ref()).outgoing(roots, 0, &mut visit),
            Access::In(csr) => {
                let rows = Rows::from(csr.as_ref());
                // A long-lived sampler must not pin an idle reverse index between batches.
                let Some(index) = csr.cached_incoming_csc() else {
                    return rows.incoming_scan(roots, opts, &mut visit);
                };
                for (i, &dst) in roots.iter().enumerate() {
                    let row = dst as usize;
                    for pos in index.indptr[row]..index.indptr[row + 1] {
                        visit(i, rows.edge(index.srcs[pos], index.edge_ids[pos]))?;
                    }
                }
                Ok(())
            }
            Access::Disk { catalog, .. } => {
                let mut read = |block| {
                    opts.cancellation.check()?;
                    *reads += 1;
                    catalog.read_chunk(block)
                };
                match opts.direction {
                    SampleDirection::Outgoing => {
                        let part = |u: u32| u as usize / catalog.chunk_nodes;
                        let mut start = 0;
                        for group in roots.chunk_by(|a, b| part(*a) == part(*b)) {
                            let block = read(part(group[0]))?;
                            Rows::from(&block).outgoing(group, start, &mut visit)?;
                            start += group.len();
                        }
                    }
                    SampleDirection::Incoming => {
                        for i in 0..catalog.num_chunks {
                            let block = read(i)?;
                            Rows::from(&block).incoming_scan(roots, opts, &mut visit)?;
                        }
                    }
                }
                Ok(())
            }
        }
    }
}
