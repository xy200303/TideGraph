//! Uniform parameter layouts, pipeline caches, L1 residual helper, and hub adjacency packing.

use crate::gpu_analytics::HUB_DEGREE_THRESHOLD;
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) struct PropagatePipelines {
    pub(super) regular: wgpu::ComputePipeline,
    pub(super) hub: wgpu::ComputePipeline,
}

pub(super) struct OocOutToInPipelines {
    pub(super) edge_eval: wgpu::ComputePipeline,
    pub(super) vertex_upd: wgpu::ComputePipeline,
}

pub(super) static PROPAGATE_CACHE: OnceLock<Mutex<HashMap<u64, Arc<PropagatePipelines>>>> =
    OnceLock::new();
pub(super) static OOC_OUT_CACHE: OnceLock<Mutex<HashMap<u64, Arc<OocOutToInPipelines>>>> =
    OnceLock::new();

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
pub(crate) fn pack_adj_and_hubs(indptr_u32: &[u32], nbr_gids: &[u32]) -> (Vec<u32>, u32) {
    let rows = indptr_u32.len().saturating_sub(1);
    let mut hubs = Vec::new();
    for v in 0..rows {
        if indptr_u32[v + 1] - indptr_u32[v] >= HUB_DEGREE_THRESHOLD {
            hubs.push(v as u32);
        }
    }
    let hub_count = hubs.len() as u32;
    let mut adj = Vec::with_capacity(indptr_u32.len() + nbr_gids.len() + hubs.len());
    adj.extend_from_slice(indptr_u32);
    adj.extend_from_slice(nbr_gids);
    adj.extend_from_slice(&hubs);
    if adj.is_empty() {
        adj.push(0);
    }
    (adj, hub_count)
}
