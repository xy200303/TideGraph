//! The registered wgpu executor binds the shard ABI to concrete kernels.
use super::layout::{GpuBipartiteShard, GpuCompactShard, GpuPartitionShard, GpuSymShard};
use super::wgpu::{bipartite, community, frontier, propagate, spmv};
use std::sync::Arc;
use tg_backend::{
    BipartiteShardView, OpaqueDeviceShard, PartitionShardView, PropagationShardView,
    ShardComputePlugin, ShardPullMode, ShardPullOutput, SymShardView,
};
use tg_core::Result;
use tg_kernels_gpu::gpu_wgpu::shared_wgpu_context;

/// Cross-vendor physical `wgpu` worker shard executor (`"wgpu"`).
#[derive(Debug, Default)]
pub struct WgpuShardComputePlugin;

impl ShardComputePlugin for WgpuShardComputePlugin {
    fn name(&self) -> &str {
        "wgpu"
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        shared_wgpu_context().map(|_| ()).map_err(|e| e.to_string())
    }

    fn upload_partition_shard(&self, shard: &PartitionShardView<'_>) -> Result<OpaqueDeviceShard> {
        Ok(Arc::new(GpuPartitionShard::upload(shard)?))
    }

    fn upload_compact_shard(
        &self,
        shard: &PartitionShardView<'_>,
        out_slots: &[u32],
        out_mirror_gids: &[u32],
    ) -> Result<OpaqueDeviceShard> {
        Ok(Arc::new(GpuCompactShard::upload(
            shard,
            out_slots,
            out_mirror_gids,
        )?))
    }

    fn upload_sym_shard(&self, sym: &SymShardView<'_>) -> Result<OpaqueDeviceShard> {
        Ok(Arc::new(GpuSymShard::upload(sym)?))
    }

    fn upload_bipartite_shard(&self, bsh: &BipartiteShardView<'_>) -> Result<OpaqueDeviceShard> {
        Ok(Arc::new(GpuBipartiteShard::upload(bsh)?))
    }

    fn pull_step(
        &self,
        handle: &OpaqueDeviceShard,
        mode: ShardPullMode,
        alpha: f32,
        beta_base: f32,
        owned_values: &[f32],
        mirror_values: &[f32],
        owned_teleport: Option<&[f32]>,
    ) -> Result<ShardPullOutput> {
        spmv::pull_step_gpu_wgpu(
            handle,
            mode,
            alpha,
            beta_base,
            owned_values,
            mirror_values,
            owned_teleport,
        )
    }

    fn forward_spmv_step(
        &self,
        handle: &OpaqueDeviceShard,
        owned: &[f32],
        mirrors: &[f32],
    ) -> Result<(Vec<f32>, f64)> {
        spmv::forward_spmv_step_gpu_wgpu(handle, owned, mirrors)
    }

    fn degree_shard(
        &self,
        handle: &OpaqueDeviceShard,
        weighted: bool,
        global_n: usize,
    ) -> Result<Vec<f32>> {
        frontier::degree_shard_gpu_wgpu(handle, weighted, global_n)
    }

    fn wcc_forest(&self, handle: &OpaqueDeviceShard) -> Result<Vec<u32>> {
        frontier::wcc_forest_gpu_wgpu(handle)
    }

    fn bfs_expand(&self, handle: &OpaqueDeviceShard, active: &[u32]) -> Result<Vec<u32>> {
        frontier::bfs_expand_gpu_wgpu(handle, active)
    }

    fn sssp_relax(
        &self,
        handle: &OpaqueDeviceShard,
        active: &[u32],
        costs: &[f32],
    ) -> Result<Vec<f32>> {
        frontier::sssp_relax_gpu_wgpu(handle, active, costs)
    }

    fn kcore_hindex_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        slot_core: &[u32],
    ) -> Result<(Vec<u32>, u64)> {
        community::kcore_hindex_step_gpu_wgpu(sym_handle, slot_core)
    }

    fn lpa_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        iter: u32,
        cur_labels: &[u32],
    ) -> Result<(Vec<u32>, u64)> {
        community::lpa_step_gpu_wgpu(sym_handle, iter, cur_labels)
    }

    fn modularity_shard(&self, sym_handle: &OpaqueDeviceShard, comm_labels: &[u32]) -> Result<f64> {
        community::modularity_shard_gpu_wgpu(sym_handle, comm_labels)
    }

    fn triangle_batches(
        &self,
        slots: usize,
        edges: usize,
        largest_row: usize,
    ) -> Result<Box<dyn tg_backend::triangles::Intersection>> {
        crate::triangles::triangle_batches_gpu_wgpu(slots, edges, largest_row)
    }

    fn bipartite_scatter(
        &self,
        bip_handle: &OpaqueDeviceShard,
        cur_x_owned: &[f32],
    ) -> Result<(Vec<f32>, f32)> {
        bipartite::bipartite_scatter_gpu_wgpu(bip_handle, cur_x_owned)
    }

    fn bipartite_gather(
        &self,
        bip_handle: &OpaqueDeviceShard,
        restart_coeff: f32,
        alpha: f32,
        cur_x_owned: &[f32],
        z_scaled: &[f32],
    ) -> Result<(Vec<f32>, f32)> {
        bipartite::bipartite_gather_gpu_wgpu(
            bip_handle,
            restart_coeff,
            alpha,
            cur_x_owned,
            z_scaled,
        )
    }

    fn upload_propagation_shard(
        &self,
        view: &PropagationShardView<'_>,
    ) -> Result<OpaqueDeviceShard> {
        propagate::upload(view)
    }

    fn propagate_step(
        &self,
        handle: &OpaqueDeviceShard,
        iter: u32,
        states: &[f32],
    ) -> Result<(Vec<f32>, f64)> {
        propagate::propagate_partition_gpu_wgpu(handle, iter, states)
    }
}
