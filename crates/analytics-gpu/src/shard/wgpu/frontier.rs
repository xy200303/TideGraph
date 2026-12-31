//! Degree and local forests on partition shards. Traversal uses compact CSR slots.
use super::super::layout::GpuCompactShard;
use super::super::upload::downcast_partition;
use super::buffers::{rw_out_buf, storage_f32_buf, storage_u32_buf};
use super::pipeline::shared_shard_pipelines;
use crate::resident::{dispatch_threads_2d, dispatch_workgroups_2d, read_back_f32, read_back_u32};
use bytemuck::{Pod, Zeroable};
use tg_backend::OpaqueDeviceShard;
use tg_core::Result;
use wgpu::util::DeviceExt;

const POS_INF_BITS: u32 = 0x7F80_0000;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DegreeParams {
    num_local_nodes: u32,
    weighted: u32,
    scale_bits: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WccEdgeParams {
    num_local_nodes: u32,
    reserved_word: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ActiveFrontierParams {
    num_active: u32,
    reserved_word: u32,
    num_local_nodes: u32,
    _pad: u32,
}

pub(in crate::shard) fn degree_shard_gpu_wgpu(
    handle: &OpaqueDeviceShard,
    weighted: bool,
    global_n: usize,
) -> Result<Vec<f32>> {
    let sh = downcast_partition(handle)?;
    let m = sh.matrix.num_local_nodes;
    if m == 0 {
        return Ok(Default::default());
    }
    if global_n <= 1 {
        return tg_core::workspace::staging::filled(m, 0.0);
    }

    let d = &sh.matrix.ctx.device;
    let q = &sh.matrix.ctx.queue;
    let pipes = shared_shard_pipelines(&sh.matrix.ctx);

    let scale = 1.0_f32 / ((global_n - 1) as f32);
    let params = DegreeParams {
        num_local_nodes: m as u32,
        weighted: u32::from(weighted),
        scale_bits: scale.to_bits(),
        _pad: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_deg_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let byte_len = (m * 4) as u64;
    let (out_buf, stage_buf) = rw_out_buf(d, "sh_deg_out", byte_len);

    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_deg_bg"),
        layout: &pipes.degree.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sh.matrix.out_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sh.out_weight_sums_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_deg_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipes.degree);
        pass.set_bind_group(0, &bg, &[]);
        let (dx, dy) = dispatch_threads_2d(m, 64);
        pass.dispatch_workgroups(dx, dy, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
    q.submit(Some(enc.finish()));

    let mut scores = read_back_f32(d, &stage_buf)?;
    scores.truncate(m);
    Ok(scores)
}

/// One local spanning forest over the same compact CSC as pull. Initialize
/// slot IDs on the device so no full or partition-sized upload is needed.
pub(in crate::shard) fn wcc_forest_gpu_wgpu(handle: &OpaqueDeviceShard) -> Result<Vec<u32>> {
    let sh = &downcast_partition(handle)?.matrix;
    let slots = sh.num_local_nodes + sh.in_mirrors;
    if slots == 0 {
        return Ok(Default::default());
    }
    static WCC: std::sync::OnceLock<wgpu::ComputePipeline> = std::sync::OnceLock::new();
    let pipeline = crate::compute::cas_pipeline(
        &sh.ctx,
        &WCC,
        "shard_wcc_edge",
        include_str!("shaders/wcc_edge.wgsl"),
    )?;
    let _grant = crate::resident::memory::shard_wcc(&sh.ctx, slots, size_of::<WccEdgeParams>())?;
    let d = &sh.ctx.device;
    let q = &sh.ctx.queue;
    // Zero represents an unlinked root. Encode linked parents as slot + 1.
    let byte_len = (slots * 4) as u64;
    let parents = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_wcc_parents"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_wcc_stage"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let params = WccEdgeParams {
        num_local_nodes: sh.num_local_nodes as u32,
        reserved_word: 0,
        _pad0: 0,
        _pad1: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_wcc_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_wcc_bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sh.in_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sh.in_srcs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: parents.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_wcc_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        let (dx, dy) = dispatch_workgroups_2d((sh.num_local_nodes as u32).div_ceil(8));
        pass.dispatch_workgroups(dx, dy, 1);
    }
    enc.copy_buffer_to_buffer(&parents, 0, &stage_buf, 0, byte_len);
    q.submit(Some(enc.finish()));
    let mut parents = read_back_u32(d, &stage_buf)?;
    for (slot, word) in parents.iter_mut().enumerate() {
        *word = word.checked_sub(1).unwrap_or(slot as u32);
    }
    Ok(parents)
}

fn compact<'a>(handle: &'a OpaqueDeviceShard, active: &[u32]) -> Result<&'a GpuCompactShard> {
    let sh = handle
        .downcast_ref::<GpuCompactShard>()
        .ok_or_else(|| tg_core::Error::InvalidArgument("expected compact outgoing CSR".into()))?;
    if active.len() > sh.matrix.num_local_nodes
        || active
            .iter()
            .any(|&i| i as usize >= sh.matrix.num_local_nodes)
    {
        return Err(tg_core::Error::InvalidArgument(
            "invalid active rows".into(),
        ));
    }
    Ok(sh)
}

pub(in crate::shard) fn bfs_expand_gpu_wgpu(
    handle: &OpaqueDeviceShard,
    active: &[u32],
) -> Result<Vec<u32>> {
    let sh = compact(handle, active)?;
    let num_words = (sh.matrix.num_local_nodes + sh.out_mirrors).div_ceil(32);
    let _grant = crate::resident::memory::neighbor_buffers(
        &sh.matrix.ctx,
        tg_core::process_budget(),
        "shard_bfs",
        &[4, active.len(), num_words, num_words],
        num_words,
        num_words,
    )?;
    if active.is_empty() {
        return tg_core::workspace::staging::filled(num_words, 0);
    }
    let d = &sh.matrix.ctx.device;
    let q = &sh.matrix.ctx.queue;
    let pipes = shared_shard_pipelines(&sh.matrix.ctx);

    let byte_len = (num_words * 4) as u64;
    let visited_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_bfs_bits"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_bfs_stage"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let frontier_buf = storage_u32_buf(d, "sh_bfs_frontier", active);

    let params = ActiveFrontierParams {
        num_active: active.len() as u32,
        reserved_word: 0,
        num_local_nodes: sh.matrix.num_local_nodes as u32,
        _pad: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_bfs_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_bfs_bg"),
        layout: &pipes.bfs_coop.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sh.matrix.out_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sh.matrix.out_indices_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: frontier_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: visited_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_bfs_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipes.bfs_coop);
        pass.set_bind_group(0, &bg, &[]);
        let (wx, wy) = dispatch_workgroups_2d(active.len() as u32);
        pass.dispatch_workgroups(wx, wy, 1);
    }
    enc.copy_buffer_to_buffer(&visited_buf, 0, &stage_buf, 0, byte_len);
    q.submit(Some(enc.finish()));

    read_back_u32(d, &stage_buf)
}

pub(in crate::shard) fn sssp_relax_gpu_wgpu(
    handle: &OpaqueDeviceShard,
    active: &[u32],
    costs: &[f32],
) -> Result<Vec<f32>> {
    let sh = compact(handle, active)?;
    if costs.len() != active.len() || costs.iter().any(|d| !d.is_finite() || d.is_sign_negative()) {
        return Err(tg_core::Error::InvalidArgument(
            "invalid active distances".into(),
        ));
    }
    let slots = sh.matrix.num_local_nodes + sh.out_mirrors;
    let _grant = crate::resident::memory::neighbor_buffers(
        &sh.matrix.ctx,
        tg_core::process_budget(),
        "shard_sssp",
        &[4, active.len(), costs.len(), slots, slots],
        slots,
        slots,
    )?;
    if active.is_empty() {
        return tg_core::workspace::staging::filled(slots, f32::INFINITY);
    }
    let d = &sh.matrix.ctx.device;
    let q = &sh.matrix.ctx.queue;
    let pipes = shared_shard_pipelines(&sh.matrix.ctx);

    let active_buf = storage_u32_buf(d, "sh_sssp_rows", active);
    let dists_buf = storage_f32_buf(d, "sh_sssp_dists", costs);

    let init_inf = tg_core::workspace::staging::filled(slots, POS_INF_BITS)?;
    let best_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_sssp_best"),
        contents: bytemuck::cast_slice(&init_inf),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    drop(init_inf);
    let byte_len = (slots * 4) as u64;
    let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_sssp_stage"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let params = ActiveFrontierParams {
        num_active: active.len() as u32,
        reserved_word: 0,
        num_local_nodes: sh.matrix.num_local_nodes as u32,
        _pad: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_sssp_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_sssp_bg"),
        layout: &pipes.sssp_coop.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sh.matrix.out_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sh.matrix.out_indices_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sh.matrix.out_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: active_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: dists_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: best_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_sssp_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipes.sssp_coop);
        pass.set_bind_group(0, &bg, &[]);
        let (wx, wy) = dispatch_workgroups_2d(active.len() as u32);
        pass.dispatch_workgroups(wx, wy, 1);
    }
    enc.copy_buffer_to_buffer(&best_buf, 0, &stage_buf, 0, byte_len);
    q.submit(Some(enc.finish()));

    read_back_f32(d, &stage_buf)
}

#[cfg(test)]
shader_contract!(
    degree,
    DegreeParams {
        num_local_nodes,
        weighted,
        scale_bits,
        _pad
    },
    [params, out_indptr, weight_sums, out_scores]
);

#[cfg(test)]
shader_contract!(
    wcc_edge,
    WccEdgeParams {
        num_local_nodes,
        reserved_word,
        _pad0,
        _pad1
    },
    [params, in_indptr, in_sources, parents]
);

#[cfg(test)]
shader_contract!(
    bfs_coop,
    ActiveFrontierParams {
        num_active,
        reserved_word,
        num_local_nodes,
        _pad
    },
    [params, out_indptr, out_indices, frontier, visited_bits]
);

#[cfg(test)]
shader_contract!(
    sssp_coop,
    ActiveFrontierParams {
        num_active,
        reserved_word,
        num_local_nodes,
        _pad
    },
    [
        params,
        out_indptr,
        out_indices,
        out_weights,
        active_rows,
        active_dists,
        best_bits
    ]
);
