//! Per-chunk CSR storage buffer upload and out-degree weight pre-scan.

use bytemuck::{Pod, Zeroable};
use tg_core::{CsrChunk, DiskGraphCatalog, Error, Result};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct OocChunkParams {
    pub(super) start_node: u32,
    pub(super) chunk_nodes: u32,
    pub(super) param_a: u32,
    pub(super) param_b: u32,
}

pub(super) fn upload_chunk_buffers(
    device: &wgpu::Device,
    chunk: &CsrChunk,
    with_weights: bool,
) -> Result<(wgpu::Buffer, wgpu::Buffer, Option<wgpu::Buffer>)> {
    if chunk.indices.len() > (u32::MAX as usize) {
        return Err(Error::BackendUnsupported {
            backend: "gpu".into(),
            algorithm: "ooc_stream_chunk".into(),
            reason: "single disk chunk exceeds 4B edges; reduce chunk_nodes".into(),
        });
    }
    let indptr_u32: Vec<u32> =
        tg_core::workspace::staging::map(chunk.indptr.iter().map(|&x| x as u32))?;
    let ip_buf = crate::upload_topology(device, "ooc_chunk_indptr", &indptr_u32);
    let idx_buf = crate::upload_topology(device, "ooc_chunk_indices", &chunk.indices);
    let w_buf =
        with_weights.then(|| crate::upload_topology(device, "ooc_chunk_weights", &chunk.weights));
    Ok((ip_buf, idx_buf, w_buf))
}

pub(super) fn scan_out_weight_sums(
    catalog: &DiskGraphCatalog,
) -> Result<(tg_core::WorkspaceBuffer<f32>, tg_core::WorkspaceBuffer<f32>)> {
    let n = catalog.num_nodes;
    let ws = catalog.workspace();
    let mut out_sums = ws.alloc_filled(n, 0.0_f32)?;
    catalog.stream_chunks_ping_pong(|c| {
        for local_u in 0..c.num_nodes {
            let s = c.indptr[local_u] as usize;
            let e = c.indptr[local_u + 1] as usize;
            out_sums[c.start_node + local_u] = c.weights[s..e].iter().copied().sum();
        }
        Ok(())
    })?;
    let inv_out = ws.collect(
        out_sums
            .iter()
            .map(|&ow| if ow > 0.0 { 1.0 / ow } else { 0.0 }),
    )?;
    Ok((out_sums, inv_out))
}
