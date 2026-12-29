//! Device layouts. Only the compact matrix (HITS and paths) interprets outgoing IDs as compact mirror slots.
use std::sync::Arc;
use tg_kernels_gpu::gpu_wgpu::WgpuSharedContext;

pub(super) struct Matrix {
    pub _quota: crate::gpu_analytics::memory::Cached,
    pub ctx: Arc<WgpuSharedContext>,
    pub num_local_nodes: usize,
    pub in_mirrors: usize,
    pub in_hub_count: u32,
    pub out_hub_count: u32,
    pub out_indptr_buf: wgpu::Buffer,
    pub out_indices_buf: wgpu::Buffer,
    pub out_weights_buf: wgpu::Buffer,
    pub out_hub_vids_buf: wgpu::Buffer,
    pub in_indptr_buf: wgpu::Buffer,
    pub in_srcs_buf: wgpu::Buffer,
    pub in_raw_w_buf: wgpu::Buffer,
    pub in_hub_vids_buf: wgpu::Buffer,
}

pub(super) struct GpuCompactShard {
    pub matrix: Matrix,
    pub out_mirrors: usize,
}

pub(super) struct GpuPartitionShard {
    pub matrix: Matrix,
    pub local_out_weight_sums: Vec<f32>,
    pub out_weight_sums_buf: wgpu::Buffer,
    pub in_norm_w_buf: wgpu::Buffer,
}

pub(super) struct GpuSymShard {
    pub ctx: Arc<WgpuSharedContext>,
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub sym_indptr_buf: wgpu::Buffer,
    pub sym_indices_buf: wgpu::Buffer,
    pub sym_weights_buf: wgpu::Buffer,
    pub scratch_lbls_buf: wgpu::Buffer,
    pub scratch_ws_buf: wgpu::Buffer,
    pub mod_indptr_buf: wgpu::Buffer,
    pub mod_indices_buf: wgpu::Buffer,
    pub mod_weights_f32_buf: wgpu::Buffer,
    pub num_slots: usize,
    pub weighted: bool,
    pub _quota: tg_core::Reservation,
}

pub(super) struct GpuBipartiteShard {
    pub ctx: Arc<WgpuSharedContext>,
    pub num_nodes: usize,
    pub num_entities: usize,
    pub node_weight_sums: Vec<f32>,
    pub node_indptr_buf: wgpu::Buffer,
    pub node_entities_buf: wgpu::Buffer,
    pub ent_indptr_buf: wgpu::Buffer,
    pub ent_nodes_buf: wgpu::Buffer,
    pub idf_w_buf: wgpu::Buffer,
    pub seed_buf: wgpu::Buffer,
    pub _buffers: crate::gpu_analytics::memory::Cached,
}
