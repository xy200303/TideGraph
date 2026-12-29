//! Shared GPU candidate buffer dispatch, staging readback, and host Top-K min-heap merge.

use bytemuck::{Pod, Zeroable};
use tg_backend::{TopKHeapWorkspace, update_row_topk_heap_inplace};
use tg_core::{Error, Result};

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(super) struct GpuCandidateSlot {
    pub(super) dst_node_id: u32,
    pub(super) weight_bits: u32,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_and_merge_topk(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    param_buf: &wgpu::Buffer,
    anchor_buf: &wgpu::Buffer,
    incoming_buf: &wgpu::Buffer,
    anchor_flag_buf: &wgpu::Buffer,
    incoming_flag_buf: &wgpu::Buffer,
    num_anchor: usize,
    anchor_start_id: u32,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    let total_slots = num_anchor * workspace.top_k;
    let out_cand_bytes = (total_slots * std::mem::size_of::<GpuCandidateSlot>()) as u64;
    let out_len_bytes = (num_anchor * std::mem::size_of::<u32>()) as u64;

    let out_cand_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out_candidates"),
        size: out_cand_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let out_len_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out_lengths"),
        size: out_len_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_cand_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage_candidates"),
        size: out_cand_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let stage_len_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage_lengths"),
        size: out_len_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("topk_bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: anchor_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: incoming_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: anchor_flag_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: incoming_flag_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_cand_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: out_len_buf.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("topk_encoder"),
    });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("topk_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups((num_anchor as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out_cand_buf, 0, &stage_cand_buf, 0, out_cand_bytes);
    encoder.copy_buffer_to_buffer(&out_len_buf, 0, &stage_len_buf, 0, out_len_bytes);
    queue.submit(Some(encoder.finish()));

    let cand_slice = stage_cand_buf.slice(..);
    let len_slice = stage_len_buf.slice(..);
    let (tx1, rx1) = std::sync::mpsc::channel();
    let (tx2, rx2) = std::sync::mpsc::channel();
    cand_slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx1.send(res);
    });
    len_slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx2.send(res);
    });
    device.poll(wgpu::Maintain::Wait);

    rx1.recv()
        .map_err(|e| Error::Internal(format!("GPU map channel failed: {}", e)))?
        .map_err(|e| Error::Internal(format!("GPU candidate buffer map failed: {}", e)))?;
    rx2.recv()
        .map_err(|e| Error::Internal(format!("GPU map channel failed: {}", e)))?
        .map_err(|e| Error::Internal(format!("GPU length buffer map failed: {}", e)))?;

    {
        let cand_data = cand_slice.get_mapped_range();
        let len_data = len_slice.get_mapped_range();
        let gpu_cands: &[GpuCandidateSlot] = bytemuck::cast_slice(&cand_data);
        let gpu_lens: &[u32] = bytemuck::cast_slice(&len_data);

        let top_k = workspace.top_k;
        let (entries, lengths) = workspace.row_slices_mut();

        for local_a in 0..num_anchor {
            let count = (gpu_lens[local_a] as usize).min(top_k);
            let row_heap = &mut entries[(local_a * top_k)..((local_a + 1) * top_k)];
            let row_len = &mut lengths[local_a];
            let global_src = anchor_start_id + (local_a as u32);
            let base = local_a * top_k;
            for item in &gpu_cands[base..(base + count)] {
                let w = f32::from_bits(item.weight_bits);
                update_row_topk_heap_inplace(
                    top_k,
                    row_heap,
                    row_len,
                    global_src,
                    item.dst_node_id,
                    w,
                    threshold_tau,
                );
            }
        }
    }

    stage_cand_buf.unmap();
    stage_len_buf.unmap();
    Ok(())
}
