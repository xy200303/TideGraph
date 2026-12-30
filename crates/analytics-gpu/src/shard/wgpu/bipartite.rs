//! Separate entity-scatter and node-gather layouts for implicit PageRank.
use super::super::upload::downcast_bip;
use super::buffers::{rw_out_buf, storage_f32_buf};
use super::pipeline::shared_shard_pipelines;
use crate::resident::{dispatch_threads_2d, read_back_f32};
use bytemuck::{Pod, Zeroable};
use tg_backend::OpaqueDeviceShard;
use tg_core::Result;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScatterParams {
    num_entities: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GatherParams {
    num_nodes: u32,
    restart_bits: u32,
    alpha_bits: u32,
    _pad: u32,
}

pub(in crate::shard) fn bipartite_scatter_gpu_wgpu(
    bip_handle: &OpaqueDeviceShard,
    cur_x_owned: &[f32],
) -> Result<(Vec<f32>, f32)> {
    let bsh = downcast_bip(bip_handle)?;
    let num_entities = bsh.num_entities;
    if cur_x_owned.len() != bsh.num_nodes {
        return Err(tg_core::Error::InvalidArgument(
            "invalid bipartite node column".into(),
        ));
    }
    if num_entities == 0 {
        // A partition with no incident feature contributes all its mass
        // to restart. Its gather still runs on the bound device.
        return Ok((Default::default(), cur_x_owned.iter().sum()));
    }

    let _step = crate::resident::memory::neighbor_buffers(
        &bsh.ctx,
        tg_core::process_budget(),
        "implicit_ppr_scatter",
        &[
            bsh.num_nodes,
            num_entities,
            num_entities,
            size_of::<ScatterParams>() / 4,
        ],
        num_entities,
        bsh.num_nodes,
    )?;
    let mut dangling_mass = 0.0_f32;
    let mut scaled_x = tg_core::workspace::staging::filled(bsh.num_nodes, 0.0_f32)?;
    for (u, &xu) in cur_x_owned.iter().enumerate().take(bsh.num_nodes) {
        if xu == 0.0 {
            continue;
        }
        let du = bsh.node_weight_sums[u];
        if du <= 0.0 {
            dangling_mass += xu;
        } else {
            scaled_x[u] = xu / du;
        }
    }

    let d = &bsh.ctx.device;
    let q = &bsh.ctx.queue;
    let pipes = shared_shard_pipelines(&bsh.ctx);

    let scaled_buf = storage_f32_buf(d, "sh_bip_scx", &scaled_x);
    let byte_len = (num_entities * 4) as u64;
    let (out_buf, stage_buf) = rw_out_buf(d, "sh_bip_z", byte_len);

    let params = ScatterParams {
        num_entities: num_entities as u32,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_bip_sc_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_bip_sc_bg"),
        layout: &pipes.bip_scatter.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: bsh.ent_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bsh.ent_nodes_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: scaled_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: bsh.idf_w_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_bip_sc_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipes.bip_scatter);
        pass.set_bind_group(0, &bg, &[]);
        let (dx, dy) = dispatch_threads_2d(num_entities, 64);
        pass.dispatch_workgroups(dx, dy, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
    q.submit(Some(enc.finish()));

    let mut entity_z = read_back_f32(d, &stage_buf)?;
    entity_z.truncate(num_entities);
    Ok((entity_z, dangling_mass))
}

pub(in crate::shard) fn bipartite_gather_gpu_wgpu(
    bip_handle: &OpaqueDeviceShard,
    restart_coeff: f32,
    alpha: f32,
    cur_x_owned: &[f32],
    z_scaled: &[f32],
) -> Result<(Vec<f32>, f32)> {
    let bsh = downcast_bip(bip_handle)?;
    let m = bsh.num_nodes;
    if cur_x_owned.len() != m || z_scaled.len() != bsh.num_entities {
        return Err(tg_core::Error::InvalidArgument(
            "invalid bipartite gather columns".into(),
        ));
    }
    if m == 0 {
        return Ok((Default::default(), 0.0));
    }

    let d = &bsh.ctx.device;
    let q = &bsh.ctx.queue;
    let pipes = shared_shard_pipelines(&bsh.ctx);

    let _step = crate::resident::memory::neighbor_buffers(
        &bsh.ctx,
        tg_core::process_budget(),
        "implicit_ppr_gather",
        &[z_scaled.len(), m, m, size_of::<GatherParams>() / 4],
        m,
        0,
    )?;
    let z_buf = storage_f32_buf(d, "sh_bip_zs", z_scaled);
    let byte_len = (m * 4) as u64;
    let (out_buf, stage_buf) = rw_out_buf(d, "sh_bip_nx", byte_len);

    let params = GatherParams {
        num_nodes: m as u32,
        restart_bits: restart_coeff.to_bits(),
        alpha_bits: alpha.to_bits(),
        _pad: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_bip_ga_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_bip_ga_bg"),
        layout: &pipes.bip_gather.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: bsh.node_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bsh.node_entities_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: bsh.seed_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: z_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_bip_ga_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipes.bip_gather);
        pass.set_bind_group(0, &bg, &[]);
        let (dx, dy) = dispatch_threads_2d(m, 64);
        pass.dispatch_workgroups(dx, dy, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
    q.submit(Some(enc.finish()));

    let mut next_x = read_back_f32(d, &stage_buf)?;
    next_x.truncate(m);
    let diff_sum: f32 = next_x
        .iter()
        .zip(cur_x_owned.iter())
        .map(|(&nx, &cx)| (nx - cx).abs())
        .sum();
    Ok((next_x, diff_sum))
}

#[cfg(test)]
shader_contract!(
    bip_scatter,
    ScatterParams {
        num_entities,
        _pad0,
        _pad1,
        _pad2
    },
    [params, ent_indptr, ent_nodes, scaled_x, idf_w, out_entity_z]
);

#[cfg(test)]
shader_contract!(
    bip_gather,
    GatherParams {
        num_nodes,
        restart_bits,
        alpha_bits,
        _pad
    },
    [
        params,
        node_indptr,
        node_entities,
        seed_slice,
        z_scaled,
        out_next_x
    ]
);
