//! The registered wgpu executor binds the shard ABI to concrete kernels.
use super::layout::{GpuBipartiteShard, GpuCompactShard, GpuPartitionShard, GpuSymShard};
use super::wgpu::{bipartite, community, frontier, propagate, spmv};
use std::sync::Arc;
use tg_backend::{ShardComputePlugin, ShardKernels};
use tg_kernels_gpu::wgpu::shared_wgpu_context;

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

    fn kernels(&self) -> &ShardKernels {
        static KERNELS: ShardKernels = ShardKernels {
            upload_partition_shard: Some(|view| Ok(Arc::new(GpuPartitionShard::upload(view)?))),
            upload_compact_shard: Some(|view, slots, mirrors| {
                Ok(Arc::new(GpuCompactShard::upload(view, slots, mirrors)?))
            }),
            upload_sym_shard: Some(|view| Ok(Arc::new(GpuSymShard::upload(view)?))),
            upload_bipartite_shard: Some(|view| Ok(Arc::new(GpuBipartiteShard::upload(view)?))),
            pull_step: Some(spmv::pull_step_gpu_wgpu),
            forward_spmv_step: Some(spmv::forward_spmv_step_gpu_wgpu),
            degree_shard: Some(frontier::degree_shard_gpu_wgpu),
            wcc_forest: Some(frontier::wcc_forest_gpu_wgpu),
            bfs_expand: Some(frontier::bfs_expand_gpu_wgpu),
            sssp_relax: Some(frontier::sssp_relax_gpu_wgpu),
            kcore_hindex_step: Some(community::kcore_hindex_step_gpu_wgpu),
            lpa_step: Some(community::lpa_step_gpu_wgpu),
            modularity_shard: Some(community::modularity_shard_gpu_wgpu),
            triangle_batches: Some(crate::triangles::triangle_batches_gpu_wgpu),
            bipartite_scatter: Some(bipartite::bipartite_scatter_gpu_wgpu),
            bipartite_gather: Some(bipartite::bipartite_gather_gpu_wgpu),
            upload_propagation_shard: Some(propagate::upload),
            propagate_step: Some(propagate::propagate_partition_gpu_wgpu),
        };
        &KERNELS
    }
}
