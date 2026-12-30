//! Exact IDF-weighted sparse Jaccard Top-K tile kernel with prefix-filtered inverted index.

use super::buffers::GpuCandidateSlot;
use super::context::{MAX_GPU_TOPK, shared_wgpu_context};
use bytemuck::{Pod, Zeroable};
use tg_backend::{TopKHeapWorkspace, update_row_topk_heap_inplace};
use tg_core::{EntityTileShard, Error, Result};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuJaccardParams {
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    top_k: u32,
    threshold_bits: u32,
    postings_offset: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct GpuRowMeta {
    pub(crate) start: u32,
    pub(crate) end: u32,
    pub(crate) prefix_end: u32,
    pub(crate) weight_bits: u32,
}

pub(crate) struct PreparedJaccardBuffers {
    pub(crate) anchor_meta: tg_core::workspace::WorkspaceBuffer<GpuRowMeta>,
    pub(crate) incoming_meta: tg_core::workspace::WorkspaceBuffer<GpuRowMeta>,
    pub(crate) inv_flat: tg_core::workspace::WorkspaceBuffer<u32>,
    pub(crate) postings_offset: u32,
}

/// Compute lossless PPJoin rarity prefix length matching `tg-kernels-cpu::compute_prefix_len`.
#[inline]
pub(crate) fn compute_jaccard_prefix_len(
    row: &[u32],
    total_weight: f32,
    idf_weights: &[f32],
    threshold_tau: f32,
) -> usize {
    if row.is_empty() || total_weight <= 0.0 {
        return 0;
    }
    if threshold_tau <= 0.0 {
        return row.len();
    }
    let max_droppable_tail = (threshold_tau * total_weight) - 1e-5_f32 * total_weight;
    if max_droppable_tail <= 0.0 {
        return row.len();
    }
    let mut dropped_tail_w = 0.0_f32;
    let mut prefix_len = row.len();
    while prefix_len > 1 {
        let tail_eid = row[prefix_len - 1] as usize;
        let next_sum = dropped_tail_w + idf_weights[tail_eid];
        if next_sum <= max_droppable_tail {
            dropped_tail_w = next_sum;
            prefix_len -= 1;
        } else {
            break;
        }
    }
    prefix_len
}

pub(crate) fn prepare_jaccard_gpu_buffers(
    anchor: &EntityTileShard,
    incoming: &EntityTileShard,
    idf_weights: &[f32],
    threshold_tau: f32,
) -> Result<PreparedJaccardBuffers> {
    if anchor.num_entities != incoming.num_entities || idf_weights.len() != anchor.num_entities {
        return Err(Error::InvalidArgument(format!(
            "Jaccard tile entity vocabulary mismatch: anchor={}, incoming={}, idf={}",
            anchor.num_entities,
            incoming.num_entities,
            idf_weights.len()
        )));
    }
    let ws = tg_core::Workspace::local();
    let mut anchor_meta = ws.with_capacity(anchor.num_nodes)?;
    for r in 0..anchor.num_nodes {
        let s = anchor.indptr[r] as usize;
        let e = anchor.indptr[r + 1] as usize;
        let w = anchor.node_weight_sums[r];
        let p_len =
            compute_jaccard_prefix_len(&anchor.indices[s..e], w, idf_weights, threshold_tau);
        anchor_meta.push(GpuRowMeta {
            start: s as u32,
            end: e as u32,
            prefix_end: (s + p_len) as u32,
            weight_bits: w.to_bits(),
        })?;
    }

    let num_entities = incoming.num_entities;
    let mut counts = ws.alloc_filled(num_entities, 0_u32)?;
    let mut incoming_meta = ws.with_capacity(incoming.num_nodes)?;
    for r in 0..incoming.num_nodes {
        let s = incoming.indptr[r] as usize;
        let e = incoming.indptr[r + 1] as usize;
        let w = incoming.node_weight_sums[r];
        let p_len =
            compute_jaccard_prefix_len(&incoming.indices[s..e], w, idf_weights, threshold_tau);
        for &eid in &incoming.indices[s..(s + p_len)] {
            counts[eid as usize] += 1;
        }
        incoming_meta.push(GpuRowMeta {
            start: s as u32,
            end: e as u32,
            prefix_end: (s + p_len) as u32,
            weight_bits: w.to_bits(),
        })?;
    }

    let postings_offset = (num_entities + 1) as u32;
    let total_postings: usize = counts.iter().map(|&c| c as usize).sum();
    let mut inv_flat = ws.alloc_filled((num_entities + 1) + total_postings, 0_u32)?;
    let mut running = 0_u32;
    for (e_idx, &c) in counts.iter().enumerate() {
        inv_flat[e_idx] = running;
        running += c;
    }
    inv_flat[num_entities] = running;

    let mut cursor = ws.copy(&inv_flat[..num_entities])?;
    for (r, meta) in incoming_meta.iter().enumerate() {
        let s = meta.start as usize;
        let p_end = meta.prefix_end as usize;
        for &eid in &incoming.indices[s..p_end] {
            let slot = (postings_offset + cursor[eid as usize]) as usize;
            inv_flat[slot] = r as u32;
            cursor[eid as usize] += 1;
        }
    }

    Ok(PreparedJaccardBuffers {
        anchor_meta,
        incoming_meta,
        inv_flat,
        postings_offset,
    })
}

/// Execute lossless PPJoin rarity-prefix filtered exact Jaccard Top-K on `wgpu` (`*_gpu_wgpu`).
pub fn jaccard_topk_gpu_wgpu_inplace(
    anchor: &EntityTileShard,
    incoming: &EntityTileShard,
    idf_weights: &[f32],
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if workspace.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "build_jaccard".into(),
            reason: format!(
                "GPU Top-K kernel supports top_k <= {}, got {}",
                MAX_GPU_TOPK, workspace.top_k
            ),
        });
    }
    if !(0.0..=1.0).contains(&threshold_tau) {
        return Err(Error::InvalidArgument(format!(
            "Jaccard threshold_tau {} must lie in [0.0, 1.0]",
            threshold_tau
        )));
    }
    if anchor.num_nodes == 0 || incoming.num_nodes == 0 {
        return Ok(());
    }

    let PreparedJaccardBuffers {
        anchor_meta,
        incoming_meta,
        inv_flat,
        postings_offset,
    } = prepare_jaccard_gpu_buffers(anchor, incoming, idf_weights, threshold_tau)?;

    let ctx = shared_wgpu_context()?;
    let device = &ctx.device;
    let queue = &ctx.queue;

    let params = GpuJaccardParams {
        num_anchor: anchor.num_nodes as u32,
        num_incoming: incoming.num_nodes as u32,
        anchor_start_id: anchor.start_node_id,
        incoming_start_id: incoming.start_node_id,
        top_k: workspace.top_k as u32,
        threshold_bits: threshold_tau.to_bits(),
        postings_offset,
        _pad0: 0,
    };

    let dummy_u32 = [0_u32];
    let dummy_f32 = [0.0_f32];
    let a_idx_slice: &[u32] = if anchor.indices.is_empty() {
        &dummy_u32
    } else {
        &anchor.indices
    };
    let b_idx_slice: &[u32] = if incoming.indices.is_empty() {
        &dummy_u32
    } else {
        &incoming.indices
    };
    let idf_slice: &[f32] = if idf_weights.is_empty() {
        &dummy_f32
    } else {
        idf_weights
    };
    let inv_slice: &[u32] = if inv_flat.is_empty() {
        &dummy_u32
    } else {
        &inv_flat
    };

    let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("jaccard_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let a_meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("jaccard_anchor_meta"),
        contents: bytemuck::cast_slice(&anchor_meta),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let a_idx_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("jaccard_anchor_idx"),
        contents: bytemuck::cast_slice(a_idx_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let b_meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("jaccard_incoming_meta"),
        contents: bytemuck::cast_slice(&incoming_meta),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let b_idx_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("jaccard_incoming_idx"),
        contents: bytemuck::cast_slice(b_idx_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let idf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("jaccard_idf"),
        contents: bytemuck::cast_slice(idf_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let inv_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("jaccard_inv_flat"),
        contents: bytemuck::cast_slice(inv_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let total_slots = anchor.num_nodes * workspace.top_k;
    let out_cand_bytes = (total_slots * std::mem::size_of::<GpuCandidateSlot>()) as u64;
    let out_len_bytes = (anchor.num_nodes * std::mem::size_of::<u32>()) as u64;

    let out_cand_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jaccard_out_cands"),
        size: out_cand_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let out_len_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jaccard_out_lens"),
        size: out_len_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_cand_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jaccard_stage_cands"),
        size: out_cand_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let stage_len_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jaccard_stage_lens"),
        size: out_len_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("jaccard_bg"),
        layout: &ctx.jaccard_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: a_meta_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: a_idx_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: b_meta_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: b_idx_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: idf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: inv_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: out_cand_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: out_len_buf.as_entire_binding(),
            },
        ],
    });

    let total_wgs = (anchor.num_nodes.div_ceil(64)) as u32;
    let (wx, wy) = if total_wgs <= 65_535 {
        (total_wgs.max(1), 1)
    } else {
        (65_535, total_wgs.div_ceil(65_535))
    };

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("jaccard_encoder"),
    });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("jaccard_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&ctx.jaccard_pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups(wx, wy, 1);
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

        for local_a in 0..anchor.num_nodes {
            let count = (gpu_lens[local_a] as usize).min(top_k);
            let row_heap = &mut entries[(local_a * top_k)..((local_a + 1) * top_k)];
            let row_len = &mut lengths[local_a];
            let global_src = anchor.start_node_id + (local_a as u32);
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
