//! The disk reader owns projection and gather. The shader sees one
//! complete neighborhood per row and never addresses the whole graph.
//! A batch can span source windows. Only the most recent window is pinned.
use super::{Columns, Kind, Topology, kernel::Workspace, memory};
use crate::compute::buffer;
use tg_backend::{CommunityResult, lpa, symmetric::Rows};
use tg_core::{DiskGraphCatalog, Error, ExecutionWork, Result, ResultBuffer};
use tg_kernels_gpu::wgpu::{WgpuSharedContext, shared_wgpu_context};
use wgpu::BufferUsages as Usage;

struct Projection<'a> {
    source: Rows<'a>,
    row: Vec<(u32, f32)>,
    project: fn(usize, &mut Vec<(u32, f32)>),
    _quota: tg_core::Reservation,
}

impl<'a> Projection<'a> {
    fn new(catalog: &'a DiskGraphCatalog, kind: Kind) -> Result<Self> {
        let source = Rows::new(catalog)?;
        let capacity = source.max_row();
        let quota = catalog
            .resource_budget()
            .reserve_output::<(u32, f32)>(capacity)?;
        Ok(Self {
            source,
            row: memory::staging(capacity)?,
            project: kind.projection(catalog.directed),
            _quota: quota,
        })
    }

    fn scan(&mut self, mut visit: impl FnMut(usize, &[(u32, f32)]) -> Result<()>) -> Result<()> {
        let row = &mut self.row;
        self.source.visit(|u, indices, weights, incoming| {
            row.clear();
            row.extend(indices.iter().copied().zip(weights.iter().copied()));
            if let Some(r) = incoming {
                r.visit(u, |v, w| row.push((v, w)))?;
            }
            (self.project)(u, row);
            visit(u, row)
        })
    }
}

struct Tile<'a> {
    ctx: &'a WgpuSharedContext,
    pipeline: &'static wgpu::ComputePipeline,
    layout: Topology,
    work: Workspace,
    group: wgpu::BindGroup,
    columns: Columns,
    max_rows: usize,
    max_entries: usize,
    _quota: memory::Upload,
}

impl<'a> Tile<'a> {
    fn new(
        ctx: &'a WgpuSharedContext,
        catalog: &DiskGraphCatalog,
        kind: Kind,
        entries: usize,
        largest: usize,
    ) -> Result<Self> {
        let budget = catalog.resource_budget();
        let mut m = catalog.num_nodes.min(16 * 1024);
        let min_entries = largest.max(1);
        if min_entries > u32::MAX as usize {
            return Err(kind.unsupported("one projected row exceeds u32 range"));
        }
        let mut e = entries.min(256 * 1024).max(min_entries);
        let weighted = kind == Kind::Labels;
        // Always reserve enough space for a complete row. A rejected
        // preferred size can be halved without changing algorithms.
        let quota = loop {
            let sizes = [m + 1, e, m, m, m + 1, 4, 1, e, e, e];
            let host = m + 1 + e * if weighted { 2 } else { 1 };
            let grant = memory::neighbor_buffers(
                ctx,
                budget,
                kind.op(),
                &sizes[..if weighted { 10 } else { 7 }],
                m + 1,
                host * 2 + m + 5,
            );
            match grant {
                Ok(q) => break q,
                Err(Error::BackendUnsupported { .. } | Error::BudgetExceeded { .. })
                    if m > 1 || e > min_entries =>
                {
                    m = m.div_ceil(2);
                    e = e.div_ceil(2).max(min_entries);
                }
                Err(err) => return Err(err),
            }
        };
        let columns = Columns::new(kind, m, e)?;
        let d = &ctx.device;
        let data = Usage::STORAGE | Usage::COPY_DST;
        let layout = Topology {
            indptr: buffer(d, "row pointers", m + 1, data),
            neighbors: buffer(d, "neighbor values", e, data),
            weights: weighted.then(|| buffer(d, "weights", e, data)),
        };
        let pipeline = kind.gathered(d);
        let work = Workspace::new(d, kind, m, e);
        let group = work.bind(d, pipeline, &layout, false)?;
        Ok(Self {
            ctx,
            pipeline,
            layout,
            work,
            group,
            columns,
            max_rows: m,
            max_entries: e,
            _quota: quota,
        })
    }

    fn flush(
        &mut self,
        start: usize,
        iter: u32,
        current: &[u32],
        next: &mut [u32],
    ) -> Result<bool> {
        let cols = &mut self.columns;
        let rows = cols.indptr.len() - 1;
        if rows == 0 {
            return Ok(false);
        }
        let span = start..start + rows;
        let write = |target: &wgpu::Buffer, bytes: &[u8]| {
            if !bytes.is_empty() {
                self.ctx.queue.write_buffer(target, 0, bytes);
                ExecutionWork::record_gpu_upload(bytes.len());
            }
        };
        write(&self.layout.indptr, bytemuck::cast_slice(&cols.indptr));
        write(
            &self.layout.neighbors,
            bytemuck::cast_slice(&cols.neighbors),
        );
        if let (Some(target), Some(w)) = (&self.layout.weights, &mut cols.weights) {
            write(target, bytemuck::cast_slice(w));
            w.clear();
        }
        // Per-row current state is separate from the adjacency upload counter.
        self.ctx.queue.write_buffer(
            &self.work.input,
            0,
            bytemuck::cast_slice(&current[span.clone()]),
        );
        let changed = self.work.dispatch(
            self.ctx,
            self.pipeline,
            &self.group,
            [rows as u32, start as u32, iter, 0],
            &mut next[span],
        )?;
        cols.indptr.truncate(1);
        cols.neighbors.clear();
        Ok(changed)
    }

    fn step(
        &mut self,
        projection: &mut Projection<'_>,
        iter: u32,
        current: &[u32],
        next: &mut [u32],
    ) -> Result<bool> {
        let mut start = 0;
        let mut changed = false;
        projection.scan(|u, row| {
            if row.len() > self.max_entries {
                return Err(Error::InvalidArgument(
                    "projected row grew during iteration".into(),
                ));
            }
            if u - start == self.max_rows
                || self.columns.neighbors.len() + row.len() > self.max_entries
            {
                changed |= self.flush(start, iter, current, next)?;
                start = u;
            }
            self.columns.append(row, |id| current[id as usize]);
            Ok(())
        })?;
        changed |= self.flush(start, iter, current, next)?;
        Ok(changed)
    }
}

fn iterate(
    catalog: &DiskGraphCatalog,
    kind: Kind,
    rounds: u32,
    current: &mut Vec<u32>,
    next: &mut Vec<u32>,
) -> Result<()> {
    let ctx = shared_wgpu_context()?;
    if catalog.num_nodes == 0 {
        return Ok(());
    }
    let mut projection = Projection::new(catalog, kind)?;
    let (mut entries, mut largest) = (0usize, 0usize);
    if kind == Kind::Labels && !catalog.directed {
        entries = catalog.num_edges;
        largest = catalog.max_degree as usize;
    } else {
        // Use projected lengths. The sum of raw in-degree and out-degree
        // can overestimate a hub by orders of magnitude on a multigraph.
        projection.scan(|u, row| {
            entries = entries.saturating_add(row.len());
            largest = largest.max(row.len());
            if kind == Kind::Core {
                current[u] = row.len() as u32;
            }
            Ok(())
        })?;
    }
    let mut tile = Tile::new(&ctx, catalog, kind, entries, largest)?;
    for iter in 0..rounds.max(1) {
        let changed = tile.step(&mut projection, iter, current, next)?;
        std::mem::swap(current, next);
        if !changed {
            break;
        }
    }
    Ok(())
}

pub(crate) fn k_core_ooc_gpu_wgpu(catalog: &DiskGraphCatalog) -> Result<ResultBuffer<u32>> {
    let n = catalog.num_nodes;
    let output = catalog.resource_budget().reserve_output::<u32>(n)?;
    let _next = catalog.resource_budget().reserve_output::<u32>(n)?;
    let mut current = tg_backend::symmetric::column(n, 0)?;
    let mut next = tg_backend::symmetric::column(n, 0)?;
    iterate(catalog, Kind::Core, u32::MAX, &mut current, &mut next)?;
    drop((next, _next));
    output.into_buffer(current)
}

pub(crate) fn lpa_ooc_gpu_wgpu(catalog: &DiskGraphCatalog, rounds: u32) -> Result<CommunityResult> {
    let n = catalog.num_nodes;
    let output = catalog.resource_budget().reserve_output::<u32>(n)?;
    let grant = catalog.resource_budget().reserve_output::<u32>(n)?;
    let (mut current, mut next) = lpa::initial(n)?;
    iterate(catalog, Kind::Labels, rounds, &mut current, &mut next)?;
    let groups = lpa::compact(&mut current, &mut next);
    drop(next);
    drop(grant);
    lpa::score_disk(catalog, output.into_buffer(current)?, groups)
}
