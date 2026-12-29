//! A propagation job uses one direction, one shader pair and immutable node
//! columns. Only the current state and iteration change between launches.
use std::sync::{Arc, Mutex};

use super::buffers::{storage_f32_buf, storage_u32_buf};
use crate::gpu_analytics::memory;
use crate::gpu_propagate::{
    PropagateGpuParams, PropagatePipelines, get_or_compile_propagate_pipelines, pack_adj_and_hubs,
    run_propagate_step_on_buffers, state_l1_diff,
};
use crate::shard::upload::pointers;
use tg_backend::{EdgeFeatureTable, OpaqueDeviceShard, PropagationShardView};
use tg_core::{Error, Result};
use tg_kernels_gpu::gpu_wgpu::{WgpuSharedContext, shared_wgpu_context};
use tg_kernels_gpu::rules::PackedGpuNodeColumns;
use wgpu::BufferUsages as Usage;

struct Job {
    ctx: Arc<WgpuSharedContext>,
    pipelines: Arc<PropagatePipelines>,
    params: PropagateGpuParams,
    adj: wgpu::Buffer,
    weights: wgpu::Buffer,
    features: wgpu::Buffer,
    integers: wgpu::Buffer,
    init: wgpu::Buffer,
    state: wgpu::Buffer,
    output: wgpu::Buffer,
    stage: wgpu::Buffer,
    launch: Mutex<()>,
    _buffers: memory::Cached,
}

pub(in crate::shard) fn upload(view: &PropagationShardView<'_>) -> Result<OpaqueDeviceShard> {
    let m = view.num_local_nodes;
    let c = view.spec.channels.max(1);
    let n = view.spec.init_state.len() / c;
    let needs = view.spec.inputs(n, false)?;
    let stats = needs.out_degree || needs.in_degree || needs.out_weight_sum;
    let features = view.spec.node_features.as_ref();
    if m == 0
        || view.start_node > n
        || m > n - view.start_node
        || n > u32::MAX as usize
        || view.out_degrees.len() != usize::from(needs.out_degree) * n
        || view.in_degrees.len() != usize::from(needs.in_degree) * n
        || view.out_weight_sums.len() != usize::from(needs.out_weight_sum) * n
        || n.checked_mul(c) != Some(view.spec.init_state.len())
        || view.weights.len() != view.indices.len()
        || view.indices.iter().any(|&i| i as usize >= n)
        || features.is_some_and(|t| {
            t.num_nodes != n
                || t.f32_cols.iter().any(|(_, v)| v.len() != n)
                || t.i64_cols.iter().any(|(_, v)| v.len() != n)
                || t.raw_vectors
                    .as_ref()
                    .is_some_and(|(d, v)| *d == 0 || n.checked_mul(*d) != Some(v.len()))
        })
    {
        return Err(Error::InvalidArgument(
            "invalid propagation shard columns".into(),
        ));
    }
    let ctx = shared_wgpu_context()?;
    let device = &ctx.device;
    let limit = u64::from(device.limits().max_storage_buffer_binding_size)
        .min(device.limits().max_buffer_size)
        / 4;
    let dim = features.map_or(0, |t| {
        t.raw_vectors
            .as_ref()
            .map(|(d, _)| *d)
            .or_else(|| t.norm_vectors.as_ref().map(|v| v.dim))
            .unwrap_or(0)
    });
    let floats = (3 * usize::from(stats))
        .saturating_add(dim)
        .saturating_add(features.map_or(0, |t| t.f32_cols.len()));
    let integers = features.map_or(0, |t| t.i64_cols.len()).saturating_mul(2);
    // Pointer conversion, packed adjacency, the temporary hub list and
    // interleaved node attributes coexist during upload.
    let staging_words = (m + 1)
        .saturating_mul(5)
        .saturating_add(view.indices.len())
        .saturating_add(n.saturating_mul(floats).max(1))
        .saturating_add(n.saturating_mul(integers).max(2));
    let _staging = memory::upload_staging(staging_words)?;
    let indptr = pointers(view.indptr, m, view.indices.len())?;
    let (adj, hub_count) = pack_adj_and_hubs(&indptr, view.indices);
    if [
        view.spec.init_state.len(),
        adj.len(),
        n.saturating_mul(floats),
        n.saturating_mul(integers),
    ]
    .iter()
    .any(|&len| len as u64 > limit)
    {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "propagate".into(),
            reason: "propagation column exceeds device storage binding".into(),
        });
    }
    let quota = memory::neighbor_buffers(
        &ctx,
        tg_core::process_budget(),
        "propagate_shard",
        &[
            adj.len(),
            view.weights.len(),
            n.saturating_mul(floats).max(1),
            n.saturating_mul(integers).max(2),
            n * c,
            n * c,
            m * c,
            m * c,
        ],
        0,
        0,
    )?;
    let pipelines = get_or_compile_propagate_pipelines(
        device,
        view.spec,
        features,
        &EdgeFeatureTable::default(),
    )?;
    let packed = PackedGpuNodeColumns::pack(
        features,
        n,
        stats.then_some((view.out_degrees, view.in_degrees, view.out_weight_sums)),
        None,
    );
    let buffer = |label, elements: usize, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: elements as u64 * 4,
            usage,
            mapped_at_creation: false,
        })
    };
    Ok(Arc::new(Job {
        params: PropagateGpuParams {
            num_nodes: n as u32,
            start_node: view.start_node as u32,
            num_local_nodes: m as u32,
            num_edges: view.indices.len() as u32,
            channels: c as u32,
            iter: 0,
            deg_offset: packed.deg_offset,
            vec_offset: packed.vec_offset,
            vec_dim: packed.vec_dim,
            edge_ts_offset: packed.edge_ts_offset,
            hub_count,
            split_hubs: u32::from(hub_count > 0),
        },
        pipelines,
        adj: storage_u32_buf(device, "prop_adj", &adj),
        weights: storage_f32_buf(device, "prop_weights", view.weights),
        features: storage_f32_buf(device, "prop_features", &packed.flat_f32),
        integers: storage_u32_buf(device, "prop_integers", &packed.flat_i64_u32x2),
        init: storage_f32_buf(device, "prop_init", &view.spec.init_state),
        state: buffer("prop_state", n * c, Usage::STORAGE | Usage::COPY_DST),
        output: buffer("prop_output", m * c, Usage::STORAGE | Usage::COPY_SRC),
        stage: buffer("prop_stage", m * c, Usage::MAP_READ | Usage::COPY_DST),
        launch: Mutex::new(()),
        _buffers: quota.finish()?,
        ctx,
    }))
}

pub(in crate::shard) fn propagate_partition_gpu_wgpu(
    handle: &OpaqueDeviceShard,
    iter: u32,
    states: &[f32],
) -> Result<(Vec<f32>, f64)> {
    let job = handle
        .downcast_ref::<Job>()
        .ok_or_else(|| Error::InvalidArgument("expected a propagation job".into()))?;
    let params = PropagateGpuParams { iter, ..job.params };
    let channels = params.channels as usize;
    if states.len() != params.num_nodes as usize * channels {
        return Err(Error::InvalidArgument("wrong device state shape".into()));
    }
    let start = params.start_node as usize * channels;
    let count = params.num_local_nodes as usize * channels;
    let _launch = job
        .launch
        .lock()
        .map_err(|_| Error::Internal("propagation launch lock".into()))?;
    let _step = memory::neighbor_buffers(
        &job.ctx,
        tg_core::process_budget(),
        "propagate_step",
        &[size_of::<PropagateGpuParams>() / 4],
        count,
        0,
    )?;
    job.ctx
        .queue
        .write_buffer(&job.state, 0, bytemuck::cast_slice(states));
    let next = run_propagate_step_on_buffers(
        &job.ctx.device,
        &job.ctx.queue,
        &job.pipelines,
        &params,
        &job.adj,
        &job.weights,
        &job.features,
        &job.integers,
        &job.state,
        &job.init,
        &job.output,
        &job.stage,
        count as u64 * 4,
    )?;
    let diff = next
        .iter()
        .zip(&states[start..start + count])
        .map(|(&a, &b)| state_l1_diff(a, b))
        .sum();
    Ok((next, diff))
}
