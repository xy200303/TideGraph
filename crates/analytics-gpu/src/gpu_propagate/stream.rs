//! Integer node columns are immutable for one propagation. A temporal rule
//! also owns a suffix sized to the largest decoded chunk, overwritten only
//! after the previous submission has been read back.
use super::{OocChunkEdgeParams, PropagateGpuParams};
use crate::{
    compute,
    gpu_analytics::{HUB_DEGREE_THRESHOLD, memory},
};
use tg_backend::{PropagateDirection, PropagateSpec};
use tg_core::{CsrChunk, DiskGraphCatalog, Error, ExecutionWork, Result};
use tg_kernels_gpu::gpu_wgpu::WgpuSharedContext;
use tg_kernels_gpu::rules::PackedGpuNodeColumns;
use wgpu::BufferUsages as Usage;

pub(super) struct StreamColumns {
    pub integers: wgpu::Buffer,
    prefix_words: usize,
    times: Option<Vec<u32>>,
    max_edges: usize,
    _quota: memory::Upload,
}

impl StreamColumns {
    pub fn new(
        ctx: &WgpuSharedContext,
        catalog: &DiskGraphCatalog,
        spec: &PropagateSpec,
        packed: &PackedGpuNodeColumns,
        max_edges: usize,
        temporal: bool,
    ) -> Result<Self> {
        let prefix = packed.edge_ts_offset as usize;
        let suffix = if temporal {
            max_edges.saturating_mul(2)
        } else {
            0
        };
        let words = prefix.saturating_add(suffix).max(2);
        let rows = catalog.chunk_nodes.min(catalog.num_nodes);
        let states = spec.init_state.len();
        if max_edges > u32::MAX as usize || words > u32::MAX as usize || states > u32::MAX as usize
        {
            return Err(Error::BackendUnsupported {
                backend: "wgpu".into(),
                algorithm: "propagate".into(),
                reason: "state or edge column exceeds u32 addressing".into(),
            });
        }
        // The device holds node data, initial and current states across
        // steps. Push and pull have different temporary and mapped buffers.
        let f = packed.flat_f32.len();
        let host = f + packed.flat_i64_u32x2.len() + 2 * suffix;
        let budget = catalog.resource_budget();
        let quota = if spec.direction == PropagateDirection::OutToIn {
            let messages = max_edges.saturating_mul(spec.channels).saturating_mul(2);
            if messages > u32::MAX as usize {
                return Err(Error::BackendUnsupported {
                    backend: "wgpu".into(),
                    algorithm: "propagate".into(),
                    reason: "message count exceeds u32 addressing".into(),
                });
            }
            let params = size_of::<OocChunkEdgeParams>() / 4;
            let mut sizes = [f, words, states, states, states, states, params, 0, 0, 0, 0];
            // The per-edge output and its readback are released before
            // the update step binds the dense (has_message, value) column.
            let edge_peak = 3 * max_edges as u128 + 2 * messages as u128;
            let count = if edge_peak >= 2 * states as u128 {
                sizes[7..].copy_from_slice(&[2 * max_edges, max_edges, messages, messages]);
                11
            } else {
                sizes[7] = 2 * states;
                8
            };
            let peak = 6 * states + 2 * max_edges + messages;
            let work = memory::neighbor_buffers(
                ctx,
                budget,
                "propagate",
                &sizes[..count],
                states + messages,
                host + peak,
            )?;
            // Check the other transient binding even when its total is smaller.
            let largest = (2 * states).max(messages).max(2 * max_edges);
            let limits = ctx.device.limits();
            if largest as u64
                > limits
                    .max_buffer_size
                    .min(u64::from(limits.max_storage_buffer_binding_size))
                    / 4
            {
                return Err(Error::BackendUnsupported {
                    backend: "wgpu".into(),
                    algorithm: "propagate".into(),
                    reason: "message binding exceeds device capacity".into(),
                });
            }
            work
        } else {
            let params = size_of::<PropagateGpuParams>() / 4;
            let out = rows * spec.channels;
            let adj = rows + 1 + max_edges + rows.min(max_edges / HUB_DEGREE_THRESHOLD as usize);
            let sizes = [f, words, states, states, params, adj, max_edges, out, out];
            memory::neighbor_buffers(
                ctx,
                budget,
                "propagate",
                &sizes,
                out,
                host + 2 * states + adj + 2 * rows + 1 + out,
            )?
        };
        let integers = compute::buffer(
            &ctx.device,
            "node integers and edge times",
            words,
            Usage::STORAGE | Usage::COPY_DST,
        );
        if prefix != 0 {
            ctx.queue.write_buffer(
                &integers,
                0,
                bytemuck::cast_slice(&packed.flat_i64_u32x2[..prefix]),
            );
        }
        Ok(Self {
            integers,
            prefix_words: prefix,
            times: temporal.then(|| memory::staging(suffix)).transpose()?,
            max_edges,
            _quota: quota,
        })
    }

    pub fn prepare(&mut self, queue: &wgpu::Queue, chunk: &CsrChunk) -> Result<()> {
        let n = chunk.indices.len();
        if n > self.max_edges {
            return Err(Error::InvalidArgument(
                "propagation chunk grew after planning".into(),
            ));
        }
        let Some(words) = &mut self.times else {
            return Ok(());
        };
        if n == 0 {
            return Ok(());
        }
        let times = chunk
            .timestamps_ms
            .as_deref()
            .filter(|ts| ts.len() == n)
            .ok_or_else(|| {
                Error::InvalidArgument("missing or misaligned edge timestamps".into())
            })?;
        words.clear();
        PackedGpuNodeColumns::append_i64(words, times);
        let data = bytemuck::cast_slice(words);
        queue.write_buffer(&self.integers, (self.prefix_words * 4) as u64, data);
        ExecutionWork::record_gpu_upload(data.len());
        Ok(())
    }
}
