//! Uniform parameter layouts, pipeline caches, L1 residual helper, and hub adjacency packing.

use crate::resident::HUB_DEGREE_THRESHOLD;
use bytemuck::{Pod, Zeroable};
use std::sync::OnceLock;
use tg_core::workspace::PipelineCache;

pub(crate) struct PropagatePipelines {
    pub(super) regular: wgpu::ComputePipeline,
    pub(super) hub: wgpu::ComputePipeline,
}

pub(super) struct OocOutToInPipelines {
    pub(super) edge_eval: wgpu::ComputePipeline,
    pub(super) vertex_upd: wgpu::ComputePipeline,
}

pub(super) static PROPAGATE_CACHE: OnceLock<PipelineCache<PropagatePipelines>> = OnceLock::new();
pub(super) static OOC_OUT_CACHE: OnceLock<PipelineCache<OocOutToInPipelines>> = OnceLock::new();

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PropagateGpuParams {
    pub num_nodes: u32,
    pub start_node: u32,
    pub num_local_nodes: u32,
    pub num_edges: u32,
    pub channels: u32,
    pub iter: u32,
    pub deg_offset: u32,
    pub vec_offset: u32,
    pub vec_dim: u32,
    pub edge_ts_offset: u32,
    pub hub_count: u32,
    pub split_hubs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct OocChunkEdgeParams {
    pub(super) num_nodes: u32,
    pub(super) num_edges: u32,
    pub(super) channels: u32,
    pub(super) iter: u32,
    pub(super) deg_offset: u32,
    pub(super) vec_offset: u32,
    pub(super) vec_dim: u32,
    pub(super) edge_ts_offset: u32,
}

#[inline]
pub(crate) fn state_l1_diff(a: f32, b: f32) -> f64 {
    if a.to_bits() == b.to_bits() {
        return 0.0;
    }
    let d = (a as f64) - (b as f64);
    if d.is_nan() { 0.0 } else { d.abs() }
}

pub(super) fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Build packed `[indptr (rows + 1), nbr_gids (edges), hub_local_vids (hubs)]` buffer words.
pub(crate) fn pack_adj_and_hubs(
    indptr_u32: &[u32],
    nbr_gids: &[u32],
) -> tg_core::Result<(Vec<u32>, u32)> {
    let hubs = indptr_u32
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| pair[1] - pair[0] >= HUB_DEGREE_THRESHOLD)
        .map(|(node, _)| node as u32);
    let hub_count = hubs.clone().count();
    let len = indptr_u32
        .len()
        .saturating_add(nbr_gids.len())
        .saturating_add(hub_count);
    let mut adj = tg_core::workspace::staging::column(len.max(1))?;
    adj.extend_from_slice(indptr_u32);
    adj.extend_from_slice(nbr_gids);
    adj.extend(hubs);
    if adj.is_empty() {
        adj.push(0);
    }
    Ok((adj, hub_count as u32))
}
