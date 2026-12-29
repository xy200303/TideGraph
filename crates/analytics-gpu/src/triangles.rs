//! Device-resident queries keep only a degree-ordered DAG. Streamed
//! queries reuse a bounded row dictionary and return sparse increments.
mod stream;
pub(super) use stream::{triangle_batches_gpu_wgpu, triangles_ooc_gpu_wgpu};

use crate::{compute, gpu_analytics::memory, upload_topology};
use std::sync::{Arc, OnceLock};
use tg_backend::{
    TriangleResult,
    symmetric::column,
    triangles::{Dag, summary},
};
use tg_core::{CsrGraph, Error, ResourceBudget, Result, ResultBuffer};
use tg_kernels_gpu::gpu_wgpu::{WgpuSharedContext, shared_wgpu_context};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

const RESIDENT: &str = concat!(
    include_str!("triangles/join.wgsl"),
    include_str!("triangles/resident.wgsl")
);
const BATCH: &str = concat!(
    include_str!("triangles/join.wgsl"),
    include_str!("triangles/batch.wgsl")
);

struct Counters {
    params: Buffer,
    values: Buffer,
    stage: Buffer,
}

impl Counters {
    fn new(d: &wgpu::Device, words: usize) -> Self {
        Self {
            params: compute::buffer(
                d,
                "triangle parameters",
                4,
                Usage::UNIFORM | Usage::COPY_DST,
            ),
            values: compute::buffer(
                d,
                "triangle counts",
                words,
                Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            ),
            stage: compute::buffer(
                d,
                "triangle staging",
                words,
                Usage::MAP_READ | Usage::COPY_DST,
            ),
        }
    }
    fn run(
        &self,
        ctx: &WgpuSharedContext,
        pipe: &ComputePipeline,
        group: &wgpu::BindGroup,
        pairs: usize,
        words: usize,
        consume: impl FnOnce(&[u32]),
    ) -> Result<()> {
        ctx.queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&[pairs as u32, 0, 0, 0]),
        );
        let bytes = (words * 4) as u64;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&self.values, 0, Some(bytes));
        compute::dispatch(&mut encoder, pipe, group, pairs);
        encoder.copy_buffer_to_buffer(&self.values, 0, &self.stage, 0, bytes);
        ctx.queue.submit(Some(encoder.finish()));
        compute::read(&ctx.device, &self.stage, words, consume)
    }
}

pub(super) struct GpuTriangleHandle {
    ctx: Arc<WgpuSharedContext>,
    budget: Arc<ResourceBudget>,
    degrees: ResultBuffer<u32>,
    edges: usize,
    indptr: Buffer,
    indices: Buffer,
    sources: Buffer,
    _quota: memory::Cached,
}

impl GpuTriangleHandle {
    pub fn upload(graph: &CsrGraph) -> Result<Arc<Self>> {
        let ctx = shared_wgpu_context()?;
        let dag = Dag::new(graph)?;
        let n = graph.num_nodes;
        let edges = dag.indices.len();
        if edges > u32::MAX as usize {
            return Err(Error::BackendUnsupported {
                backend: "wgpu".into(),
                algorithm: "triangles".into(),
                reason: "DAG exceeds u32 index range".into(),
            });
        }
        let budget = graph.resource_budget();
        let _staging = budget.reserve_output::<u32>(n + 1 + edges)?;
        let quota =
            memory::neighbor_buffers(&ctx, budget, "triangles", &[n + 1, edges, edges], 0, 0)?;
        let mut indptr = memory::staging(n + 1)?;
        indptr.extend(dag.indptr.iter().map(|&v| v as u32));
        let mut sources = memory::staging(edges)?;
        for (u, &end) in dag.indptr.iter().skip(1).enumerate() {
            sources.resize(end, u as u32);
        }
        let d = &ctx.device;
        Ok(Arc::new(Self {
            indptr: upload_topology(d, "triangle pointers", &indptr),
            indices: upload_topology(d, "triangle targets", &dag.indices),
            sources: upload_topology(d, "triangle sources", &sources),
            ctx,
            budget: budget.clone(),
            degrees: dag.degrees,
            edges,
            _quota: quota.finish()?,
        }))
    }

    pub fn triangles_gpu_wgpu(&self) -> Result<TriangleResult> {
        let n = self.degrees.len();
        let output = self.budget.reserve_output::<[u32; 3]>(n)?;
        let mut counts = column(n, 0u64)?;
        if self.edges > 0 {
            let words = 2 * n;
            let _work = memory::neighbor_buffers(
                &self.ctx,
                &self.budget,
                "triangles",
                &[4, words, words],
                words,
                4,
            )?;
            let d = &self.ctx.device;
            static PIPE: OnceLock<ComputePipeline> = OnceLock::new();
            let pipe = PIPE.get_or_init(|| compute::compile(d, "triangles resident", RESIDENT));
            let counters = Counters::new(d, words);
            let group = compute::bind(
                d,
                pipe,
                [
                    &counters.params,
                    &self.indices,
                    &counters.values,
                    &self.indptr,
                    &self.sources,
                ],
            );
            counters.run(&self.ctx, pipe, &group, self.edges, words, |raw| {
                for (count, p) in counts.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *count = u64::from(p[0]) | (u64::from(p[1]) << 32);
                }
            })?;
        }
        summary(counts, &self.degrees, output)
    }
}

#[cfg(test)]
#[test]
fn triangle_bindings() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::shard::wgpu::contracts::verify;
    let fields = [("pairs", 0), ("pad0", 4), ("pad1", 8), ("pad2", 12)];
    verify(
        RESIDENT,
        16,
        &fields,
        &["params", "indices", "counters", "indptr", "sources"],
    )?;
    verify(
        BATCH,
        16,
        &fields,
        &["params", "indices", "counters", "spans"],
    )
}
