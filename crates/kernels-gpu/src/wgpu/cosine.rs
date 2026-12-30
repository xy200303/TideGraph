//! Dense FP32 and packed FP16x2 Cosine KNN Top-K tile kernels.

use super::buffers::dispatch_and_merge_topk;
use super::context::{MAX_GPU_TOPK, shared_wgpu_context};
use bytemuck::{Pod, Zeroable};
use tg_backend::{TopKHeapWorkspace, pack_f16x2_rows};
use tg_core::{Error, Result, VectorTileShard};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCosineParams {
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    dim: u32,
    top_k: u32,
    threshold_bits: u32,
    _pad0: u32,
}

/// Execute fused Cosine KNN + Top-K selection on `wgpu` (`*_gpu_wgpu`).
pub fn cosine_knn_topk_gpu_wgpu_inplace(
    anchor: &VectorTileShard,
    incoming: &VectorTileShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if workspace.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "build_cosine_knn".into(),
            reason: format!(
                "GPU Top-K kernel supports top_k <= {}, got {}",
                MAX_GPU_TOPK, workspace.top_k
            ),
        });
    }
    if anchor.dim == 0 || anchor.dim != incoming.dim {
        return Err(Error::InvalidArgument(format!(
            "vector dimension mismatch: {} vs {}",
            anchor.dim, incoming.dim
        )));
    }
    if anchor.num_nodes == 0 || incoming.num_nodes == 0 {
        return Ok(());
    }

    let ctx = shared_wgpu_context()?;
    let device = &ctx.device;
    let queue = &ctx.queue;

    let anchor_zero_u32 =
        tg_core::Workspace::local().collect(anchor.is_zero_vec.iter().map(|&b| u32::from(b)))?;
    let incoming_zero_u32 =
        tg_core::Workspace::local().collect(incoming.is_zero_vec.iter().map(|&b| u32::from(b)))?;

    let params = GpuCosineParams {
        num_anchor: anchor.num_nodes as u32,
        num_incoming: incoming.num_nodes as u32,
        anchor_start_id: anchor.start_node_id,
        incoming_start_id: incoming.start_node_id,
        dim: anchor.dim as u32,
        top_k: workspace.top_k as u32,
        threshold_bits: threshold_tau.to_bits(),
        _pad0: 0,
    };

    let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cosine_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let anchor_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_vecs"),
        contents: bytemuck::cast_slice(&anchor.normalized_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_vecs"),
        contents: bytemuck::cast_slice(&incoming.normalized_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let anchor_zero_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_zero"),
        contents: bytemuck::cast_slice(&anchor_zero_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_zero_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_zero"),
        contents: bytemuck::cast_slice(&incoming_zero_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    dispatch_and_merge_topk(
        device,
        queue,
        &ctx.cosine_pipeline,
        &param_buf,
        &anchor_buf,
        &incoming_buf,
        &anchor_zero_buf,
        &incoming_zero_buf,
        anchor.num_nodes,
        anchor.start_node_id,
        threshold_tau,
        workspace,
    )
}

/// Execute half-precision (`f16x2` packed storage, `f32` dot accumulation) Cosine KNN Top-K on `wgpu` (`*_gpu_wgpu`).
pub fn cosine_knn_f16_topk_gpu_wgpu_inplace(
    anchor: &VectorTileShard,
    incoming: &VectorTileShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if workspace.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "build_cosine_knn".into(),
            reason: format!(
                "GPU Top-K kernel supports top_k <= {}, got {}",
                MAX_GPU_TOPK, workspace.top_k
            ),
        });
    }
    if anchor.dim == 0 || anchor.dim != incoming.dim {
        return Err(Error::InvalidArgument(format!(
            "vector dimension mismatch: {} vs {}",
            anchor.dim, incoming.dim
        )));
    }
    if anchor.num_nodes == 0 || incoming.num_nodes == 0 {
        return Ok(());
    }

    let ctx = shared_wgpu_context()?;
    let device = &ctx.device;
    let queue = &ctx.queue;

    let words_per_vec = anchor.dim.div_ceil(2);
    let anchor_packed = pack_f16x2_rows(&anchor.normalized_data, anchor.num_nodes, anchor.dim)?;
    let incoming_packed =
        pack_f16x2_rows(&incoming.normalized_data, incoming.num_nodes, incoming.dim)?;
    let anchor_zero_u32 =
        tg_core::Workspace::local().collect(anchor.is_zero_vec.iter().map(|&b| u32::from(b)))?;
    let incoming_zero_u32 =
        tg_core::Workspace::local().collect(incoming.is_zero_vec.iter().map(|&b| u32::from(b)))?;

    let params = GpuCosineParams {
        num_anchor: anchor.num_nodes as u32,
        num_incoming: incoming.num_nodes as u32,
        anchor_start_id: anchor.start_node_id,
        incoming_start_id: incoming.start_node_id,
        dim: words_per_vec as u32,
        top_k: workspace.top_k as u32,
        threshold_bits: threshold_tau.to_bits(),
        _pad0: 0,
    };

    let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cosine_f16_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let anchor_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_f16x2"),
        contents: bytemuck::cast_slice(&anchor_packed),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_f16x2"),
        contents: bytemuck::cast_slice(&incoming_packed),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let anchor_zero_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_zero_f16"),
        contents: bytemuck::cast_slice(&anchor_zero_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_zero_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_zero_f16"),
        contents: bytemuck::cast_slice(&incoming_zero_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    dispatch_and_merge_topk(
        device,
        queue,
        &ctx.cosine_f16_pipeline,
        &param_buf,
        &anchor_buf,
        &incoming_buf,
        &anchor_zero_buf,
        &incoming_zero_buf,
        anchor.num_nodes,
        anchor.start_node_id,
        threshold_tau,
        workspace,
    )
}
