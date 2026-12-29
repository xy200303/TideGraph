use super::{BATCH, Counters, compute, memory};
use std::sync::{Arc, OnceLock};
use tg_backend::{
    TriangleResult,
    symmetric::column,
    triangles::{Intersection, stream},
};
use tg_core::{DiskGraphCatalog, Error, ExecutionWork, Result};
use tg_kernels_gpu::gpu_wgpu::{WgpuSharedContext, shared_wgpu_context};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

pub(crate) fn triangles_ooc_gpu_wgpu(catalog: &DiskGraphCatalog) -> Result<TriangleResult> {
    let ctx = shared_wgpu_context()?;
    stream(catalog, |edges, largest| {
        Batch::new(
            ctx,
            catalog.resource_budget(),
            catalog.num_nodes,
            edges,
            edges.min(largest.saturating_mul(2)),
        )
    })
}

#[derive(Clone, Copy, Default)]
struct Slot {
    node: u32,
    start: u32,
    end: u32,
}

pub(crate) fn triangle_batches_gpu_wgpu(
    slots: usize,
    edges: usize,
    largest_row: usize,
) -> Result<Box<dyn Intersection>> {
    if slots == 0 || edges == 0 || largest_row == 0 || largest_row > slots {
        return Err(Error::InvalidArgument(
            "invalid triangle batch dimensions".into(),
        ));
    }
    // A remote right row may be longer than the entire owned DAG.
    Ok(Box::new(Batch::new(
        shared_wgpu_context()?,
        tg_core::process_budget(),
        slots,
        edges,
        largest_row.saturating_mul(2),
    )?))
}

struct Batch {
    ctx: Arc<WgpuSharedContext>,
    indices: Vec<u32>,
    spans: Vec<[u32; 4]>,
    endpoints: Vec<(u32, u32)>,
    slots: Vec<Slot>,
    max_entries: usize,
    max_pairs: usize,
    rows_buf: Buffer,
    spans_buf: Buffer,
    counters: Counters,
    group: wgpu::BindGroup,
    pipe: &'static ComputePipeline,
    _quota: memory::Upload,
}

impl Batch {
    fn new(
        ctx: Arc<WgpuSharedContext>,
        budget: &Arc<tg_core::ResourceBudget>,
        num_nodes: usize,
        edges: usize,
        min_entries: usize,
    ) -> Result<Self> {
        let mut e = edges.min(256 * 1024).max(min_entries);
        let mut p = edges.min(64 * 1024);
        let (quota, slots) = loop {
            let slots = num_nodes.min(2 * p);
            let host = 2 * e + 10 * p + 3 * slots + 4; // rows and spans incl. staging, endpoints, dictionary, params
            let grant = memory::neighbor_buffers(
                &ctx,
                budget,
                "triangles",
                &[4, e, 4 * p, e + p, e + p],
                e + p,
                host,
            );
            match grant {
                Ok(q) => break (q, slots),
                Err(Error::BackendUnsupported { .. } | Error::BudgetExceeded { .. })
                    if p > 1 || e > min_entries =>
                {
                    p = p.div_ceil(2);
                    e = e.div_ceil(2).max(min_entries);
                }
                Err(err) => return Err(err),
            }
        };
        let d = &ctx.device;
        static PIPE: OnceLock<ComputePipeline> = OnceLock::new();
        let pipe = PIPE.get_or_init(|| compute::compile(d, "triangles streamed", BATCH));
        let data = Usage::STORAGE | Usage::COPY_DST;
        let rows_buf = compute::buffer(d, "forward rows", e, data);
        let spans_buf = compute::buffer(d, "row spans", 4 * p, data);
        let counters = Counters::new(d, e + p);
        let group = compute::bind(
            d,
            pipe,
            [&counters.params, &rows_buf, &counters.values, &spans_buf],
        );
        Ok(Self {
            ctx,
            indices: memory::staging(e)?,
            spans: memory::staging(p)?,
            endpoints: memory::staging(p)?,
            slots: column(slots, Slot::default())?,
            max_entries: e,
            max_pairs: p,
            rows_buf,
            spans_buf,
            counters,
            group,
            pipe,
            _quota: quota,
        })
    }

    // Direct-mapped dictionary. A collision only evicts a lookup. The
    // span already sent to another edge is immutable until this batch ends.
    fn lookup(&self, node: u32) -> Option<Slot> {
        let s = self.slots[node as usize % self.slots.len()];
        (s.node == node && s.end != 0).then_some(s)
    }
    fn append(&mut self, node: u32, row: &[u32]) -> Slot {
        let start = self.indices.len() as u32;
        self.indices.extend_from_slice(row);
        let s = Slot {
            node,
            start,
            end: self.indices.len() as u32,
        };
        let i = node as usize % self.slots.len();
        self.slots[i] = s;
        s
    }

    fn flush(&mut self, counts: &mut [u64]) -> Result<()> {
        let pairs = self.spans.len();
        if pairs == 0 {
            return Ok(());
        }
        for (target, data) in [
            (&self.rows_buf, bytemuck::cast_slice(&self.indices)),
            (&self.spans_buf, bytemuck::cast_slice(&self.spans)),
        ] {
            self.ctx.queue.write_buffer(target, 0, data);
            ExecutionWork::record_gpu_upload(data.len());
        }
        self.counters.run(
            &self.ctx,
            self.pipe,
            &self.group,
            pairs,
            pairs + self.indices.len(),
            |raw| {
                let (shared, terminal) = raw.split_at(pairs);
                for (&(u, v), &hits) in self.endpoints.iter().zip(shared) {
                    counts[u as usize] += u64::from(hits);
                    counts[v as usize] += u64::from(hits);
                }
                for (&w, &hits) in self.indices.iter().zip(terminal) {
                    counts[w as usize] += u64::from(hits);
                }
            },
        )?;
        for &(u, v) in &self.endpoints {
            let n = self.slots.len();
            self.slots[u as usize % n].end = 0;
            self.slots[v as usize % n].end = 0;
        }
        self.spans.clear();
        self.indices.clear();
        self.endpoints.clear();
        Ok(())
    }
}

impl Intersection for Batch {
    fn push(&mut self, (u, v): (u32, u32), a: &[u32], b: &[u32], counts: &mut [u64]) -> Result<()> {
        if a.len() + b.len() > self.max_entries {
            return Err(Error::InvalidArgument(
                "DAG pair exceeds forward degree bound".into(),
            ));
        }
        let (mut x, mut y) = (self.lookup(u), self.lookup(v));
        let added = usize::from(x.is_none()) * a.len() + usize::from(y.is_none()) * b.len();
        if self.spans.len() == self.max_pairs || self.indices.len() + added > self.max_entries {
            self.flush(counts)?;
            (x, y) = (None, None);
        }
        let l = x.unwrap_or_else(|| self.append(u, a));
        let r = y.unwrap_or_else(|| self.append(v, b));
        self.spans.push([l.start, l.end, r.start, r.end]);
        self.endpoints.push((u, v));
        Ok(())
    }

    fn finish(&mut self, counts: &mut [u64]) -> Result<()> {
        self.flush(counts)
    }
}
