//! `tg-kernels-gpu`: Physical GPU similarity & embedding construction kernel plugins
//! (`WgpuKernelPlugin` and `CudaKernelPlugin`), compiled only when `--features gpu` is enabled.

pub mod gpu_cuda;
pub mod gpu_custom;
pub mod gpu_wgpu;

use tg_backend::{
    BackendTier, DophSignatureShard, EdgeKernelSpec, KernelOp, KernelPlugin, NodeFeatureTable,
    Support, TopKHeapWorkspace,
};
use tg_core::{EntityTileShard, Result, VectorTileShard};

pub use gpu_cuda::{
    CudaSharedContext, cosine_knn_f16_topk_gpu_cuda_ptx_inplace,
    cosine_knn_topk_gpu_cuda_ptx_inplace, has_cuda_device, jaccard_topk_gpu_cuda_ptx_inplace,
    minhash_topk_gpu_cuda_ptx_inplace, shared_cuda_context,
};
pub use gpu_custom::{
    custom_edge_kernel_tile_gpu_cuda_inplace, custom_edge_kernel_tile_gpu_wgpu_inplace,
};
pub use gpu_wgpu::{
    MAX_GPU_TOPK, WgpuSharedContext, cosine_knn_f16_topk_gpu_wgpu_inplace,
    cosine_knn_topk_gpu_wgpu_inplace, has_gpu_wgpu_adapter, jaccard_topk_gpu_wgpu_inplace,
    minhash_topk_gpu_wgpu_inplace, shared_wgpu_context,
};

/// Cross-vendor physical `wgpu` (`Vulkan / DirectX 12 / Metal`) construction kernel plugin (`"wgpu"`).
#[derive(Debug, Default)]
pub struct WgpuKernelPlugin;

impl KernelPlugin for WgpuKernelPlugin {
    fn name(&self) -> &str {
        "wgpu"
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalGpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        shared_wgpu_context().map(|_| ()).map_err(|e| e.to_string())
    }

    fn supports_kernel(&self, _op: KernelOp) -> Support {
        Support::Full
    }

    fn max_top_k(&self) -> usize {
        MAX_GPU_TOPK
    }

    fn jaccard_tile(
        &self,
        anchor_shard: &EntityTileShard,
        incoming_shard: &EntityTileShard,
        idf_weights: &[f32],
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        jaccard_topk_gpu_wgpu_inplace(
            anchor_shard,
            incoming_shard,
            idf_weights,
            threshold_tau,
            workspace,
        )
    }

    fn minhash_tile(
        &self,
        anchor_sigs: &DophSignatureShard,
        incoming_sigs: &DophSignatureShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        minhash_topk_gpu_wgpu_inplace(anchor_sigs, incoming_sigs, threshold_tau, workspace)
    }

    fn cosine_knn_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        cosine_knn_topk_gpu_wgpu_inplace(anchor_vecs, incoming_vecs, threshold_tau, workspace)
    }

    fn cosine_knn_f16_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        cosine_knn_f16_topk_gpu_wgpu_inplace(anchor_vecs, incoming_vecs, threshold_tau, workspace)
    }

    fn custom_edge_kernel_tile(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
        anchor_start: usize,
        anchor_count: usize,
        incoming_start: usize,
        incoming_count: usize,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        custom_edge_kernel_tile_gpu_wgpu_inplace(
            nodes,
            spec,
            anchor_start,
            anchor_count,
            incoming_start,
            incoming_count,
            workspace,
        )
    }
}

/// Native NVIDIA dynamic CUDA PTX (`cudarc` + `nvrtc`) construction kernel plugin (`"cuda"`).
#[derive(Debug, Default)]
pub struct CudaKernelPlugin;

impl KernelPlugin for CudaKernelPlugin {
    fn name(&self) -> &str {
        "cuda"
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalGpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        shared_cuda_context().map(|_| ()).map_err(|e| e.to_string())
    }

    fn supports_kernel(&self, _op: KernelOp) -> Support {
        Support::Full
    }

    fn max_top_k(&self) -> usize {
        MAX_GPU_TOPK
    }

    fn jaccard_tile(
        &self,
        anchor_shard: &EntityTileShard,
        incoming_shard: &EntityTileShard,
        idf_weights: &[f32],
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        jaccard_topk_gpu_cuda_ptx_inplace(
            anchor_shard,
            incoming_shard,
            idf_weights,
            threshold_tau,
            workspace,
        )
    }

    fn minhash_tile(
        &self,
        anchor_sigs: &DophSignatureShard,
        incoming_sigs: &DophSignatureShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        minhash_topk_gpu_cuda_ptx_inplace(anchor_sigs, incoming_sigs, threshold_tau, workspace)
    }

    fn cosine_knn_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        cosine_knn_topk_gpu_cuda_ptx_inplace(anchor_vecs, incoming_vecs, threshold_tau, workspace)
    }

    fn cosine_knn_f16_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        cosine_knn_f16_topk_gpu_cuda_ptx_inplace(
            anchor_vecs,
            incoming_vecs,
            threshold_tau,
            workspace,
        )
    }

    fn custom_edge_kernel_tile(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
        anchor_start: usize,
        anchor_count: usize,
        incoming_start: usize,
        incoming_count: usize,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        custom_edge_kernel_tile_gpu_cuda_inplace(
            nodes,
            spec,
            anchor_start,
            anchor_count,
            incoming_start,
            incoming_count,
            workspace,
        )
    }
}
