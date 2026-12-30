//! DOPH 4-bit MinHash Top-K tile kernel (`minhash_topk_gpu_wgpu_inplace`).

use super::buffers::dispatch_and_merge_topk;
use super::context::{MAX_GPU_TOPK, shared_wgpu_context};
use bytemuck::{Pod, Zeroable};
use tg_backend::{DophSignatureShard, SIG_WORDS, TopKHeapWorkspace};
use tg_core::{Error, Result};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDophParams {
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    top_k: u32,
    threshold_bits: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Execute fused DOPH 4-bit MinHash Jaccard + Top-K selection on `wgpu` (`*_gpu_wgpu`).
pub fn minhash_topk_gpu_wgpu_inplace(
    anchor_sigs: &DophSignatureShard,
    incoming_sigs: &DophSignatureShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if workspace.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "build_minhash".into(),
            reason: format!(
                "GPU Top-K kernel supports top_k <= {}, got {}",
                MAX_GPU_TOPK, workspace.top_k
            ),
        });
    }
    if anchor_sigs.num_nodes == 0 || incoming_sigs.num_nodes == 0 {
        return Ok(());
    }

    let ctx = shared_wgpu_context()?;
    let device = &ctx.device;
    let queue = &ctx.queue;

    let anchor_u32 = pack_sigs_to_u32(&anchor_sigs.signatures)?;
    let incoming_u32 = pack_sigs_to_u32(&incoming_sigs.signatures)?;
    let anchor_empty_u32 = tg_core::Workspace::local()
        .collect(anchor_sigs.is_empty_node.iter().map(|&b| u32::from(b)))?;
    let incoming_empty_u32 = tg_core::Workspace::local()
        .collect(incoming_sigs.is_empty_node.iter().map(|&b| u32::from(b)))?;

    let params = GpuDophParams {
        num_anchor: anchor_sigs.num_nodes as u32,
        num_incoming: incoming_sigs.num_nodes as u32,
        anchor_start_id: anchor_sigs.start_node_id,
        incoming_start_id: incoming_sigs.start_node_id,
        top_k: workspace.top_k as u32,
        threshold_bits: threshold_tau.to_bits(),
        _pad0: 0,
        _pad1: 0,
    };

    let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("doph_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let anchor_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_sigs"),
        contents: bytemuck::cast_slice(&anchor_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_sigs"),
        contents: bytemuck::cast_slice(&incoming_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let anchor_empty_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_empty"),
        contents: bytemuck::cast_slice(&anchor_empty_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_empty_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_empty"),
        contents: bytemuck::cast_slice(&incoming_empty_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    dispatch_and_merge_topk(
        device,
        queue,
        &ctx.doph_pipeline,
        &param_buf,
        &anchor_buf,
        &incoming_buf,
        &anchor_empty_buf,
        &incoming_empty_buf,
        anchor_sigs.num_nodes,
        anchor_sigs.start_node_id,
        threshold_tau,
        workspace,
    )
}

fn pack_sigs_to_u32(sigs_u64: &[u64]) -> Result<tg_core::WorkspaceBuffer<u32>> {
    debug_assert_eq!(sigs_u64.len() % SIG_WORDS, 0);
    let mut out = tg_core::Workspace::local().with_capacity(sigs_u64.len() * 2)?;
    for &word in sigs_u64 {
        out.push(word as u32)?;
        out.push((word >> 32) as u32)?;
    }
    Ok(out)
}
