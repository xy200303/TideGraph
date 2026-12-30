//! Single-step launcher and resident `InMemory` GPU execution for `PropagateSpec`.

use super::layout::{PropagateGpuParams, PropagatePipelines, pack_adj_and_hubs, state_l1_diff};
use super::pipeline::get_or_compile_propagate_pipelines;
use crate::resident::{dispatch_threads_2d, dispatch_workgroups_2d, read_back_f32};
use tg_backend::{
    EdgeFeatureTable, NodeFeatureTable, PropagateDirection, PropagateResult, PropagateSpec,
};
use tg_core::{CsrGraph, Error, Result};
use tg_kernels_gpu::rules::PackedGpuNodeColumns;
use tg_kernels_gpu::wgpu::shared_wgpu_context;
use wgpu::util::DeviceExt;

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_propagate_step_on_buffers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipelines: &PropagatePipelines,
    params: &PropagateGpuParams,
    adj_buf: &wgpu::Buffer,
    edge_f32_buf: &wgpu::Buffer,
    node_f32_buf: &wgpu::Buffer,
    node_i64_buf: &wgpu::Buffer,
    cur_state_buf: &wgpu::Buffer,
    init_state_buf: &wgpu::Buffer,
    out_state_buf: &wgpu::Buffer,
    stage_buf: &wgpu::Buffer,
    out_bytes: u64,
) -> Result<Vec<f32>> {
    let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_params"),
        contents: bytemuck::bytes_of(params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let mk_entries = || {
        [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: adj_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: edge_f32_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: node_f32_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: node_i64_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: cur_state_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: init_state_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: out_state_buf.as_entire_binding(),
            },
        ]
    };

    let bg_reg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("prop_bg_reg"),
        layout: &pipelines.regular.get_bind_group_layout(0),
        entries: &mk_entries(),
    });
    let bg_hub = (params.split_hubs != 0 && params.hub_count > 0).then(|| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prop_bg_hub"),
            layout: &pipelines.hub.get_bind_group_layout(0),
            entries: &mk_entries(),
        })
    });

    let (dx, dy) = dispatch_threads_2d(params.num_local_nodes as usize, 64);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("prop_step_enc"),
    });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("prop_step_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipelines.regular);
        cpass.set_bind_group(0, &bg_reg, &[]);
        cpass.dispatch_workgroups(dx, dy, 1);

        if let Some(ref bgh) = bg_hub {
            let (hx, hy) = dispatch_workgroups_2d(params.hub_count);
            cpass.set_pipeline(&pipelines.hub);
            cpass.set_bind_group(0, bgh, &[]);
            cpass.dispatch_workgroups(hx, hy, 1);
        }
    }
    enc.copy_buffer_to_buffer(out_state_buf, 0, stage_buf, 0, out_bytes);
    queue.submit(Some(enc.finish()));

    read_back_f32(device, stage_buf)
}

/// Single-GPU `InMemory` execution of [`PropagateSpec`] (`*_gpu_wgpu`).
pub fn propagate_in_memory_gpu_wgpu(
    csr: &CsrGraph,
    spec: &PropagateSpec,
) -> Result<PropagateResult> {
    let n = csr.num_nodes;
    spec.graph_inputs(n, csr.timestamps_ms.is_some(), csr.directed)?;
    let channels = spec.channels.max(1);
    if n == 0 {
        return Ok(PropagateResult {
            states: Default::default(),
            channels,
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    if spec.init_state.len() != n * channels {
        return Err(Error::InvalidArgument(format!(
            "PropagateSpec init_state length {} != num_nodes ({}) * channels ({})",
            spec.init_state.len(),
            n,
            channels
        )));
    }

    let owned_nodes = spec
        .node_features
        .as_ref()
        .map(NodeFeatureTable::prepared)
        .transpose()?;
    let nodes_ref = owned_nodes.as_deref();

    let undir_holder = if spec.direction == PropagateDirection::Undirected && csr.directed {
        Some(csr.to_undirected()?)
    } else {
        None
    };
    let work_csr = undir_holder.as_ref().unwrap_or(csr);
    let m = work_csr.num_edges();

    let raw_edge_table = EdgeFeatureTable::from_arrow_and_timestamps(
        m,
        work_csr.timestamps_ms.as_deref(),
        work_csr.edge_properties.as_ref(),
    )?;

    let csc = work_csr.incoming_csc()?;
    let out_degs = &work_csr.degrees;
    let in_degs = &csc.in_degrees;
    let mut out_wsums = tg_core::workspace::staging::filled(n, 0.0_f32)?;
    for u in 0..n {
        let s = work_csr.indptr[u] as usize;
        let e = work_csr.indptr[u + 1] as usize;
        out_wsums[u] = work_csr.weights[s..e].iter().copied().sum();
    }

    // Build pull-oriented topology + aligned edge weights/columns/timestamps:
    let (adj_words, hub_count, edge_f32_flat, reordered_ts): (
        Vec<u32>,
        u32,
        Vec<f32>,
        Option<Vec<i64>>,
    ) = match spec.direction {
        PropagateDirection::OutToIn => {
            let ip_u32: Vec<u32> =
                tg_core::workspace::staging::map(csc.indptr.iter().map(|&p| p as u32))?;
            let (adj, hc) = pack_adj_and_hubs(&ip_u32, &csc.srcs)?;
            let num_extra = raw_edge_table.f32_cols.len();
            let mut e_f32 = tg_core::workspace::staging::column(((1 + num_extra) * m).max(1))?;
            for &eid in &csc.edge_ids {
                e_f32.push(work_csr.weights[eid]);
            }
            for (_, col) in &raw_edge_table.f32_cols {
                for &eid in &csc.edge_ids {
                    e_f32.push(col[eid]);
                }
            }
            if e_f32.is_empty() {
                e_f32.push(0.0);
            }
            let ts_opt = raw_edge_table
                .timestamps_ms
                .as_ref()
                .map(|ts| tg_core::workspace::staging::map(csc.edge_ids.iter().map(|&eid| ts[eid])))
                .transpose()?;
            (adj, hc, e_f32, ts_opt)
        }
        PropagateDirection::InToOut | PropagateDirection::Undirected => {
            let ip_u32: Vec<u32> =
                tg_core::workspace::staging::map(work_csr.indptr.iter().map(|&p| p as u32))?;
            let (adj, hc) = pack_adj_and_hubs(&ip_u32, &work_csr.indices)?;
            let num_extra = raw_edge_table.f32_cols.len();
            let mut e_f32 = tg_core::workspace::staging::column(((1 + num_extra) * m).max(1))?;
            e_f32.extend_from_slice(&work_csr.weights);
            for (_, col) in &raw_edge_table.f32_cols {
                e_f32.extend_from_slice(col);
            }
            if e_f32.is_empty() {
                e_f32.push(0.0);
            }
            (adj, hc, e_f32, None)
        }
    };

    let packed_nodes = PackedGpuNodeColumns::pack(
        nodes_ref,
        n,
        Some((out_degs, in_degs, &out_wsums)),
        reordered_ts
            .as_deref()
            .or(raw_edge_table.timestamps_ms.as_deref()),
    )?;

    let ctx = shared_wgpu_context()?;
    let pipelines =
        get_or_compile_propagate_pipelines(&ctx.device, spec, nodes_ref, &raw_edge_table)?;
    let d = &ctx.device;
    let q = &ctx.queue;

    let adj_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_adj"),
        contents: bytemuck::cast_slice(&adj_words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let edge_f32_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_edge_f32"),
        contents: bytemuck::cast_slice(&edge_f32_flat),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let node_f32_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_node_f32"),
        contents: bytemuck::cast_slice(&packed_nodes.flat_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let node_i64_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_node_i64"),
        contents: bytemuck::cast_slice(&packed_nodes.flat_i64_u32x2),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let init_state_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_init_state"),
        contents: bytemuck::cast_slice(&spec.init_state),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let state_bytes = ((n * channels * std::mem::size_of::<f32>()) as u64).max(4);
    let cur_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_cur_state"),
        size: state_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_out_state"),
        size: state_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_stage"),
        size: state_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut cur_states = tg_core::workspace::staging::copy(&spec.init_state)?;
    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..spec.max_iters.max(1) {
        q.write_buffer(&cur_state_buf, 0, bytemuck::cast_slice(&cur_states));
        let params = PropagateGpuParams {
            num_nodes: n as u32,
            start_node: 0,
            num_local_nodes: n as u32,
            num_edges: m as u32,
            channels: channels as u32,
            iter,
            deg_offset: packed_nodes.deg_offset,
            vec_offset: packed_nodes.vec_offset,
            vec_dim: packed_nodes.vec_dim,
            edge_ts_offset: packed_nodes.edge_ts_offset,
            hub_count,
            split_hubs: u32::from(hub_count > 0),
        };
        let next_states = run_propagate_step_on_buffers(
            d,
            q,
            &pipelines,
            &params,
            &adj_buf,
            &edge_f32_buf,
            &node_f32_buf,
            &node_i64_buf,
            &cur_state_buf,
            &init_state_buf,
            &out_state_buf,
            &stage_buf,
            state_bytes,
        )?;

        let diff_sum: f64 = next_states
            .iter()
            .zip(cur_states.iter())
            .map(|(&a, &b)| state_l1_diff(a, b))
            .sum();
        residual = diff_sum as f32;
        cur_states = next_states;
        executed_iters = iter + 1;
        if residual <= spec.tol_l1 {
            break;
        }
    }

    Ok(PropagateResult {
        states: cur_states,
        channels,
        iterations: executed_iters,
        residual_l1: residual,
    })
}
