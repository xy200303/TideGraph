//! K-core, label propagation and modularity on symmetric shards.
use super::super::upload::downcast_sym;
use super::buffers::{rw_out_buf, storage_u32_buf};
use super::pipeline::shared_shard_pipelines;
use crate::resident::{dispatch_threads_2d, read_back_f32, read_back_u32};
use bytemuck::{Pod, Zeroable};
use tg_backend::OpaqueDeviceShard;
use tg_core::Result;
use wgpu::util::DeviceExt;

fn step_quota(
    sym: &super::super::layout::GpuSymShard,
    values: &[u32],
    weighted: bool,
) -> Result<tg_core::Reservation> {
    if sym.weighted != weighted || values.len() != sym.num_slots {
        return Err(tg_core::Error::InvalidArgument(
            "wrong symmetric worker column".into(),
        ));
    }
    crate::resident::memory::symmetric(
        &sym.ctx,
        &[
            values.len(),
            sym.num_local_nodes,
            sym.num_local_nodes,
            1,
            1,
            4,
        ],
    )
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShardSymParams {
    num_local_nodes: u32,
    start_node: u32,
    iter: u32,
    _pad: u32,
}

pub(in crate::shard) fn kcore_hindex_step_gpu_wgpu(
    sym_handle: &OpaqueDeviceShard,
    slot_core: &[u32],
) -> Result<(Vec<u32>, u64)> {
    let sym = downcast_sym(sym_handle)?;
    let _quota = step_quota(sym, slot_core, false)?;
    let m = sym.num_local_nodes;
    if m == 0 {
        return Ok((Default::default(), 0));
    }

    let d = &sym.ctx.device;
    let q = &sym.ctx.queue;
    let pipeline = crate::neighbors::Kind::Core.indexed(d);

    let core_buf = storage_u32_buf(d, "sh_kc_in", slot_core);
    let byte_len = (m * 4) as u64;
    let (out_buf, stage_buf) = rw_out_buf(d, "sh_kc_out", byte_len);
    let changed_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_kc_chg"),
        contents: bytemuck::cast_slice(&[0_u32]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let chg_stage = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_kc_chg_st"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let params = ShardSymParams {
        num_local_nodes: m as u32,
        start_node: sym.start_node as u32,
        iter: 0,
        _pad: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_kc_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_kc_bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sym.sym_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sym.sym_indices_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: core_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: changed_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_kc_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        let (dx, dy) = dispatch_threads_2d(m, 64);
        pass.dispatch_workgroups(dx, dy, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
    enc.copy_buffer_to_buffer(&changed_buf, 0, &chg_stage, 0, 4);
    q.submit(Some(enc.finish()));

    let mut next_owned = read_back_u32(d, &stage_buf)?;
    next_owned.truncate(m);
    let chg = read_back_u32(d, &chg_stage)?;
    Ok((next_owned, chg[0] as u64))
}

pub(in crate::shard) fn lpa_step_gpu_wgpu(
    sym_handle: &OpaqueDeviceShard,
    iter: u32,
    cur_labels: &[u32],
) -> Result<(Vec<u32>, u64)> {
    let sym = downcast_sym(sym_handle)?;
    let _quota = step_quota(sym, cur_labels, true)?;
    let m = sym.num_local_nodes;
    if m == 0 {
        return Ok((Default::default(), 0));
    }

    let d = &sym.ctx.device;
    let q = &sym.ctx.queue;
    let pipeline = crate::neighbors::Kind::Labels.indexed(d);

    let lbl_buf = storage_u32_buf(d, "sh_lpa_cur", cur_labels);
    let byte_len = (m * 4) as u64;
    let (out_buf, stage_buf) = rw_out_buf(d, "sh_lpa_out", byte_len);
    let changed_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_lpa_chg"),
        contents: bytemuck::cast_slice(&[0_u32]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let chg_stage = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_lpa_chg_st"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let params = ShardSymParams {
        num_local_nodes: m as u32,
        start_node: sym.start_node as u32,
        iter,
        _pad: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_lpa_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_lpa_bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sym.sym_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sym.sym_indices_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sym.sym_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: lbl_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: sym.scratch_lbls_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: sym.scratch_ws_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: changed_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_lpa_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        let (dx, dy) = dispatch_threads_2d(m, 64);
        pass.dispatch_workgroups(dx, dy, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
    enc.copy_buffer_to_buffer(&changed_buf, 0, &chg_stage, 0, 4);
    q.submit(Some(enc.finish()));

    let mut next_owned = read_back_u32(d, &stage_buf)?;
    next_owned.truncate(m);
    let chg = read_back_u32(d, &chg_stage)?;
    Ok((next_owned, chg[0] as u64))
}

pub(in crate::shard) fn modularity_shard_gpu_wgpu(
    sym_handle: &OpaqueDeviceShard,
    comm_labels: &[u32],
) -> Result<f64> {
    let sym = downcast_sym(sym_handle)?;
    let _quota = step_quota(sym, comm_labels, true)?;
    let m = sym.num_local_nodes;
    if m == 0 {
        return Ok(0.);
    }
    let d = &sym.ctx.device;
    let q = &sym.ctx.queue;
    let pipes = shared_shard_pipelines(&sym.ctx);

    let lbl_buf = storage_u32_buf(d, "sh_mod_lbl", comm_labels);
    let byte_len = (m * 4) as u64;
    let (out_buf, stage_buf) = rw_out_buf(d, "sh_mod_out", byte_len);

    let params = ShardSymParams {
        num_local_nodes: m as u32,
        start_node: sym.start_node as u32,
        iter: 0,
        _pad: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_mod_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_mod_bg"),
        layout: &pipes.modularity.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sym.mod_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sym.mod_indices_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sym.mod_weights_f32_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: lbl_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_mod_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipes.modularity);
        pass.set_bind_group(0, &bg, &[]);
        let (dx, dy) = dispatch_threads_2d(m, 64);
        pass.dispatch_workgroups(dx, dy, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
    q.submit(Some(enc.finish()));

    let vertex_iw = read_back_f32(d, &stage_buf)?;
    Ok(vertex_iw.iter().map(|&w| f64::from(w)).sum())
}

#[cfg(test)]
shader_contract!(
    modularity,
    ShardSymParams {
        num_local_nodes,
        start_node,
        iter,
        _pad
    },
    [
        params,
        mod_indptr,
        mod_indices,
        mod_weights,
        comm_labels,
        out_internal_w
    ]
);
