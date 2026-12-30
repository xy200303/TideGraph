//! CSC pull and CSR forward passes, including separate high-degree dispatch.
use super::super::layout::{GpuCompactShard, GpuPartitionShard};
use super::buffers::{rw_out_buf, shard_scores, storage_f32_buf};
use super::pipeline::shared_shard_pipelines;
use crate::resident::{dispatch_threads_2d, dispatch_workgroups_2d, read_back_f32};
use bytemuck::{Pod, Zeroable};
use tg_backend::{OpaqueDeviceShard, ShardPullMode, ShardPullOutput};
use tg_core::{Error, Result};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PullSpmvParams {
    num_local_nodes: u32,
    mode_tag: u32, // 0 = PageRank, 1 = Eigenvector, 2 = Katz
    alpha_bits: u32,
    beta_bits: u32,
    use_teleport: u32,
    hub_count: u32,
    split_hubs: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FwdSpmvParams {
    num_local_nodes: u32,
    hub_count: u32,
    split_hubs: u32,
    _pad: u32,
}

pub(in crate::shard) fn pull_step_gpu_wgpu(
    handle: &OpaqueDeviceShard,
    mode: ShardPullMode,
    alpha: f32,
    beta_base: f32,
    owned_values: &[f32],
    mirror_values: &[f32],
    owned_teleport: Option<&[f32]>,
) -> Result<ShardPullOutput> {
    let general = handle.downcast_ref::<GpuPartitionShard>();
    let sh = match general {
        Some(partition) => &partition.matrix,
        None if mode == ShardPullMode::Eigenvector => {
            &handle
                .downcast_ref::<GpuCompactShard>()
                .ok_or_else(|| Error::Internal("invalid HITS authority handle".into()))?
                .matrix
        }
        None => return Err(Error::Internal("expected general pull handle".into())),
    };
    if owned_values.len() != sh.num_local_nodes
        || mirror_values.len() != sh.in_mirrors
        || owned_teleport
            .is_some_and(|v| v.len() != sh.num_local_nodes || mode != ShardPullMode::PageRank)
    {
        return Err(Error::InvalidArgument(
            "GPU pull input size mismatch".into(),
        ));
    }
    let m = sh.num_local_nodes;
    if m == 0 {
        return Ok(ShardPullOutput {
            next_owned: Default::default(),
            local_l1_diff: 0.0,
            local_l2_sq: 0.0,
            local_dangling_sum: 0.0,
        });
    }

    let d = &sh.ctx.device;
    let q = &sh.ctx.queue;
    let pipes = shared_shard_pipelines(&sh.ctx);

    let src_buf = shard_scores(d, q, owned_values, mirror_values)?;
    let tp_buf = storage_f32_buf(d, "sh_pull_tp", owned_teleport.unwrap_or(&[]));
    let byte_len = (m * 4) as u64;
    let (out_buf, stage_buf) = rw_out_buf(d, "sh_pull_out", byte_len);

    let mode_tag = match mode {
        ShardPullMode::PageRank => 0,
        ShardPullMode::Eigenvector => 1,
        ShardPullMode::Katz => 2,
    };
    let params = PullSpmvParams {
        num_local_nodes: m as u32,
        mode_tag,
        alpha_bits: alpha.to_bits(),
        beta_bits: beta_base.to_bits(),
        use_teleport: u32::from(owned_teleport.is_some()),
        hub_count: sh.in_hub_count,
        split_hubs: u32::from(sh.in_hub_count > 0),
        _pad: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_pull_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let w_buf = match mode {
        ShardPullMode::PageRank => {
            &general
                .ok_or_else(|| Error::Internal("missing PageRank weights".into()))?
                .in_norm_w_buf
        }
        ShardPullMode::Eigenvector | ShardPullMode::Katz => &sh.in_raw_w_buf,
    };

    let bg_reg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_pull_bg"),
        layout: &pipes.pull_spmv.get_bind_group_layout(0),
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
                resource: w_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: src_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: tp_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_pull_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipes.pull_spmv);
        pass.set_bind_group(0, &bg_reg, &[]);
        let (dx, dy) = dispatch_threads_2d(m, 64);
        pass.dispatch_workgroups(dx, dy, 1);

        if sh.in_hub_count > 0 {
            let bg_hub = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sh_pull_hub_bg"),
                layout: &pipes.pull_spmv_hub.get_bind_group_layout(0),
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
                        resource: w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: tp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: sh.in_hub_vids_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            pass.set_pipeline(&pipes.pull_spmv_hub);
            pass.set_bind_group(0, &bg_hub, &[]);
            let (hx, hy) = dispatch_workgroups_2d(sh.in_hub_count);
            pass.dispatch_workgroups(hx, hy, 1);
        }
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
    q.submit(Some(enc.finish()));

    let mut next_owned = read_back_f32(d, &stage_buf)?;
    next_owned.truncate(m);

    let mut local_l1_diff = 0.0_f64;
    let mut local_l2_sq = 0.0_f64;
    let mut local_dangling_sum = 0.0_f64;
    for i in 0..m {
        local_l1_diff += (next_owned[i] - owned_values[i]).abs() as f64;
        local_l2_sq += (next_owned[i] as f64) * (next_owned[i] as f64);
        if general.is_some_and(|part| part.local_out_weight_sums[i] <= 0.) {
            local_dangling_sum += next_owned[i] as f64;
        }
    }

    Ok(ShardPullOutput {
        next_owned,
        local_l1_diff,
        local_l2_sq,
        local_dangling_sum,
    })
}

pub(in crate::shard) fn forward_spmv_step_gpu_wgpu(
    handle: &OpaqueDeviceShard,
    owned: &[f32],
    mirrors: &[f32],
) -> Result<(Vec<f32>, f64)> {
    let hits = handle
        .downcast_ref::<GpuCompactShard>()
        .ok_or_else(|| Error::Internal("expected HITS hub handle".into()))?;
    let sh = &hits.matrix;
    if owned.len() != sh.num_local_nodes || hits.out_mirrors != mirrors.len() {
        return Err(Error::InvalidArgument(
            "wrong HITS handle or score domain".into(),
        ));
    }
    let m = sh.num_local_nodes;
    if m == 0 {
        return Ok((Default::default(), 0.0));
    }

    let d = &sh.ctx.device;
    let q = &sh.ctx.queue;
    let pipes = shared_shard_pipelines(&sh.ctx);

    let auth_buf = shard_scores(d, q, owned, mirrors)?;
    let byte_len = (m * 4) as u64;
    let (out_buf, stage_buf) = rw_out_buf(d, "sh_fwd_out", byte_len);

    let params = FwdSpmvParams {
        num_local_nodes: m as u32,
        hub_count: sh.out_hub_count,
        split_hubs: u32::from(sh.out_hub_count > 0),
        _pad: 0,
    };
    let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_fwd_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bg_reg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sh_fwd_bg"),
        layout: &pipes.fwd_spmv.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sh.out_indptr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: sh.out_indices_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sh.out_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: auth_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sh_fwd_enc"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipes.fwd_spmv);
        pass.set_bind_group(0, &bg_reg, &[]);
        let (dx, dy) = dispatch_threads_2d(m, 64);
        pass.dispatch_workgroups(dx, dy, 1);

        if sh.out_hub_count > 0 {
            let bg_hub = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sh_fwd_hub_bg"),
                layout: &pipes.fwd_spmv_hub.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: sh.out_indptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sh.out_indices_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sh.out_weights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: auth_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: sh.out_hub_vids_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            pass.set_pipeline(&pipes.fwd_spmv_hub);
            pass.set_bind_group(0, &bg_hub, &[]);
            let (hx, hy) = dispatch_workgroups_2d(sh.out_hub_count);
            pass.dispatch_workgroups(hx, hy, 1);
        }
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
    q.submit(Some(enc.finish()));

    let mut next_hub = read_back_f32(d, &stage_buf)?;
    next_hub.truncate(m);
    let local_l2_sq: f64 = next_hub.iter().map(|&x| (x as f64) * (x as f64)).sum();
    Ok((next_hub, local_l2_sq))
}

#[cfg(test)]
shader_contract!(
    pull_spmv,
    PullSpmvParams {
        num_local_nodes,
        mode_tag,
        alpha_bits,
        beta_bits,
        use_teleport,
        hub_count,
        split_hubs,
        _pad
    },
    [
        params, in_indptr, in_srcs, in_w, src_vals, teleport, out_vals
    ]
);

#[cfg(test)]
shader_contract!(
    pull_spmv_hub,
    PullSpmvParams {
        num_local_nodes,
        mode_tag,
        alpha_bits,
        beta_bits,
        use_teleport,
        hub_count,
        split_hubs,
        _pad
    },
    [
        params, in_indptr, in_srcs, in_w, src_vals, teleport, hub_vids, out_vals
    ]
);

#[cfg(test)]
shader_contract!(
    fwd_spmv,
    FwdSpmvParams {
        num_local_nodes,
        hub_count,
        split_hubs,
        _pad
    },
    [
        params,
        out_indptr,
        out_indices,
        out_weights,
        auth_vec,
        out_hub
    ]
);

#[cfg(test)]
shader_contract!(
    fwd_spmv_hub,
    FwdSpmvParams {
        num_local_nodes,
        hub_count,
        split_hubs,
        _pad
    },
    [
        params,
        out_indptr,
        out_indices,
        out_weights,
        auth_vec,
        hub_vids,
        out_hub
    ]
);
