//! Out-of-Core Ping-Pong chunked GPU execution of `PropagateSpec` on `DiskScanned` graphs.

use super::layout::{OocChunkEdgeParams, PropagateGpuParams, pack_adj_and_hubs, state_l1_diff};
use super::pipeline::{get_or_compile_ooc_out_pipelines, get_or_compile_propagate_pipelines};
use super::resident::{propagate_in_memory_gpu_wgpu, run_propagate_step_on_buffers};
use super::stream;
use crate::resident::{dispatch_threads_2d, read_back_f32};
use tg_backend::{
    EdgeFeatureTable, NodeFeatureTable, PropagateDirection, PropagateReduceOp, PropagateResult,
    PropagateSpec,
};
use tg_core::{DiskGraphCatalog, Error, Result};
use tg_kernels_gpu::rules::PackedGpuNodeColumns;
use tg_kernels_gpu::wgpu::shared_wgpu_context;
use wgpu::util::DeviceExt;

/// Out-of-Core Ping-Pong chunked GPU execution of [`PropagateSpec`] on `DiskScanned` graphs.
pub fn propagate_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
    spec: &PropagateSpec,
) -> Result<PropagateResult> {
    let n = catalog.num_nodes;
    let inputs = spec.graph_inputs(n, catalog.has_timestamps, catalog.directed)?;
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
    if spec.direction == PropagateDirection::Undirected && catalog.directed {
        let mem = catalog.materialize_for("wgpu", "propagate")?;
        return propagate_in_memory_gpu_wgpu(&mem, spec);
    }

    let owned_nodes = spec
        .node_features
        .as_ref()
        .map(NodeFeatureTable::prepared)
        .transpose()?;
    let nodes_ref = owned_nodes.as_deref();

    let ctx = shared_wgpu_context()?;
    let budget = catalog.resource_budget();
    let _window = budget.reserve_output::<u8>(catalog.chunk_window_bytes()?)?;
    let _degrees = budget.reserve_output::<[u32; 3]>(n)?;
    let mut max_edges = 0usize;
    let mut out_degs = tg_core::workspace::staging::filled(n, 0_u32)?;
    let mut in_degs = tg_core::workspace::staging::filled(n, 0_u32)?;
    let mut out_wsums = tg_core::workspace::staging::filled(n, 0.0_f32)?;
    catalog.stream_chunks_ping_pong(|chunk| {
        max_edges = max_edges.max(chunk.indices.len());
        for local_u in 0..chunk.num_nodes {
            let u = chunk.start_node + local_u;
            let s = chunk.indptr[local_u] as usize;
            let e = chunk.indptr[local_u + 1] as usize;
            out_degs[u] = (e - s) as u32;
            let mut ws = 0.0_f32;
            for pos in s..e {
                let degree = &mut in_degs[chunk.indices[pos] as usize];
                *degree = degree
                    .checked_add(1)
                    .ok_or_else(|| Error::InvalidArgument("in-degree exceeds u32".into()))?;
                ws += chunk.weights[pos];
            }
            out_wsums[u] = ws;
        }
        Ok(())
    })?;

    let packed_nodes =
        PackedGpuNodeColumns::pack(nodes_ref, n, Some((&out_degs, &in_degs, &out_wsums)), None)?;
    let mut columns = stream::StreamColumns::new(
        &ctx,
        catalog,
        spec,
        &packed_nodes,
        max_edges,
        inputs.timestamp,
    )?;
    let d = &ctx.device;
    let q = &ctx.queue;

    let node_f32_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_ooc_node_f32"),
        contents: bytemuck::cast_slice(&packed_nodes.flat_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let init_state_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_ooc_init"),
        contents: bytemuck::cast_slice(&spec.init_state),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let state_bytes = ((n * channels * std::mem::size_of::<f32>()) as u64).max(4);
    let cur_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_ooc_cur"),
        size: state_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Case A: `InToOut` or undirected `catalog.directed == false` -> each chunk owns its full pull neighborhood!
    if matches!(
        spec.direction,
        PropagateDirection::InToOut | PropagateDirection::Undirected
    ) {
        let empty_edges = EdgeFeatureTable::default();
        let pipelines = get_or_compile_propagate_pipelines(d, spec, nodes_ref, &empty_edges)?;
        let mut cur_states = tg_core::workspace::staging::copy(&spec.init_state)?;
        let mut next_states = tg_core::workspace::staging::filled(n * channels, 0.0_f32)?;
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        for iter in 0..spec.max_iters.max(1) {
            q.write_buffer(&cur_state_buf, 0, bytemuck::cast_slice(&cur_states));
            catalog.stream_chunks_ping_pong(|chunk| {
                if chunk.num_nodes == 0 {
                    return Ok(());
                }
                columns.prepare(q, &chunk)?;
                let ip_u32: Vec<u32> =
                    tg_core::workspace::staging::map(chunk.indptr.iter().map(|&p| p as u32))?;
                let (adj_words, hub_count) = pack_adj_and_hubs(&ip_u32, &chunk.indices)?;
                let adj_buf = crate::upload_topology(d, "prop_ooc_chunk_adj", &adj_words);
                let edge_buf = crate::upload_topology(d, "prop_ooc_chunk_w", &chunk.weights);
                let chunk_bytes =
                    ((chunk.num_nodes * channels * std::mem::size_of::<f32>()) as u64).max(4);
                let out_buf = d.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("prop_ooc_chunk_out"),
                    size: chunk_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("prop_ooc_chunk_stage"),
                    size: chunk_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let params = PropagateGpuParams {
                    num_nodes: n as u32,
                    start_node: chunk.start_node as u32,
                    num_local_nodes: chunk.num_nodes as u32,
                    num_edges: chunk.indices.len() as u32,
                    channels: channels as u32,
                    iter,
                    deg_offset: packed_nodes.deg_offset,
                    vec_offset: packed_nodes.vec_offset,
                    vec_dim: packed_nodes.vec_dim,
                    edge_ts_offset: packed_nodes.edge_ts_offset,
                    hub_count,
                    split_hubs: u32::from(hub_count > 0),
                };
                let part = run_propagate_step_on_buffers(
                    d,
                    q,
                    &pipelines,
                    &params,
                    &adj_buf,
                    &edge_buf,
                    &node_f32_buf,
                    &columns.integers,
                    &cur_state_buf,
                    &init_state_buf,
                    &out_buf,
                    &stage_buf,
                    chunk_bytes,
                )?;
                let dst_s = chunk.start_node * channels;
                next_states[dst_s..(dst_s + chunk.num_nodes * channels)]
                    .copy_from_slice(&part[..(chunk.num_nodes * channels)]);
                Ok(())
            })?;

            let diff_sum: f64 = next_states
                .iter()
                .zip(cur_states.iter())
                .map(|(&a, &b)| state_l1_diff(a, b))
                .sum();
            residual = diff_sum as f32;
            std::mem::swap(&mut cur_states, &mut next_states);
            executed_iters = iter + 1;
            if residual <= spec.tol_l1 {
                break;
            }
        }

        return Ok(PropagateResult {
            states: cur_states,
            channels,
            iterations: executed_iters,
            residual_l1: residual,
        });
    }

    // Case B: Directed `OutToIn` on source-partitioned `DiskGraphCatalog` chunks:
    let ooc_pipes = get_or_compile_ooc_out_pipelines(d, spec, nodes_ref)?;
    let out_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_ooc_out_states"),
        size: state_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_ooc_stage_states"),
        size: state_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut cur_states = tg_core::workspace::staging::copy(&spec.init_state)?;
    let mut acc_buf = tg_core::workspace::staging::filled(n * channels, spec.reduce_op.identity())?;
    let mut cnt_buf = tg_core::workspace::staging::filled(n * channels, 0_u32)?;
    let mut agg_and_has = tg_core::workspace::staging::filled(n * channels * 2, 0.0_f32)?;
    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..spec.max_iters.max(1) {
        q.write_buffer(&cur_state_buf, 0, bytemuck::cast_slice(&cur_states));
        acc_buf.fill(spec.reduce_op.identity());
        cnt_buf.fill(0);

        catalog.stream_chunks_ping_pong(|chunk| {
            let m_chunk = chunk.indices.len();
            if m_chunk == 0 {
                return Ok(());
            }
            columns.prepare(q, &chunk)?;
            let mut edge_pairs = tg_core::workspace::staging::column(m_chunk.saturating_mul(2))?;
            for local_u in 0..chunk.num_nodes {
                let u_gid = (chunk.start_node + local_u) as u32;
                let s = chunk.indptr[local_u] as usize;
                let e = chunk.indptr[local_u + 1] as usize;
                for &v_gid in &chunk.indices[s..e] {
                    edge_pairs.push(u_gid);
                    edge_pairs.push(v_gid);
                }
            }

            let params = OocChunkEdgeParams {
                num_nodes: n as u32,
                num_edges: m_chunk as u32,
                channels: channels as u32,
                iter,
                deg_offset: packed_nodes.deg_offset,
                vec_offset: packed_nodes.vec_offset,
                vec_dim: packed_nodes.vec_dim,
                edge_ts_offset: packed_nodes.edge_ts_offset,
            };
            let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("prop_ooc_ep_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let pairs_buf = crate::upload_topology(d, "prop_ooc_ep_pairs", &edge_pairs);
            let w_buf = crate::upload_topology(d, "prop_ooc_ep_w", &chunk.weights);
            let res_bytes = ((m_chunk * channels * 2 * std::mem::size_of::<f32>()) as u64).max(4);
            let res_buf = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("prop_ooc_ep_res"),
                size: res_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let stage_res = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("prop_ooc_ep_stage"),
                size: res_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("prop_ooc_ep_bg"),
                layout: &ooc_pipes.edge_eval.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pairs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: node_f32_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: columns.integers.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: cur_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: res_buf.as_entire_binding(),
                    },
                ],
            });
            let (dx, dy) = dispatch_threads_2d(m_chunk, 64);
            let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("prop_ooc_ep_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("prop_ooc_ep_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&ooc_pipes.edge_eval);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(dx, dy, 1);
            }
            enc.copy_buffer_to_buffer(&res_buf, 0, &stage_res, 0, res_bytes);
            q.submit(Some(enc.finish()));

            let edge_out = read_back_f32(d, &stage_res)?;
            for e_idx in 0..m_chunk {
                let v_gid = edge_pairs[e_idx * 2 + 1] as usize;
                for c in 0..channels {
                    let base = (e_idx * channels + c) * 2;
                    if edge_out[base] != 0.0 {
                        let m = edge_out[base + 1];
                        let slot = v_gid * channels + c;
                        acc_buf[slot] = spec.reduce_op.combine(acc_buf[slot], m);
                        cnt_buf[slot] += 1;
                    }
                }
            }
            Ok(())
        })?;

        for slot in 0..(n * channels) {
            let cnt = cnt_buf[slot];
            if cnt == 0 {
                agg_and_has[slot * 2] = 0.0;
                agg_and_has[slot * 2 + 1] = 0.0;
            } else {
                agg_and_has[slot * 2] = 1.0;
                agg_and_has[slot * 2 + 1] = if spec.reduce_op == PropagateReduceOp::Mean {
                    acc_buf[slot] / (cnt as f32)
                } else {
                    acc_buf[slot]
                };
            }
        }

        let upd_params = OocChunkEdgeParams {
            num_nodes: n as u32,
            num_edges: 0,
            channels: channels as u32,
            iter,
            deg_offset: packed_nodes.deg_offset,
            vec_offset: packed_nodes.vec_offset,
            vec_dim: packed_nodes.vec_dim,
            edge_ts_offset: packed_nodes.edge_ts_offset,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prop_ooc_upd_params"),
            contents: bytemuck::bytes_of(&upd_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let agg_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prop_ooc_agg"),
            contents: bytemuck::cast_slice(&agg_and_has),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg_upd = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prop_ooc_upd_bg"),
            layout: &ooc_pipes.vertex_upd.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: agg_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: node_f32_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: columns.integers.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cur_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: init_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_state_buf.as_entire_binding(),
                },
            ],
        });
        let (ux, uy) = dispatch_threads_2d(n, 64);
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("prop_ooc_upd_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("prop_ooc_upd_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&ooc_pipes.vertex_upd);
            cpass.set_bind_group(0, &bg_upd, &[]);
            cpass.dispatch_workgroups(ux, uy, 1);
        }
        enc.copy_buffer_to_buffer(&out_state_buf, 0, &stage_state_buf, 0, state_bytes);
        q.submit(Some(enc.finish()));

        let next_states = read_back_f32(d, &stage_state_buf)?;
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
