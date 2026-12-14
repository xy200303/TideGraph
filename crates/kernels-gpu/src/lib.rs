//! `tg-kernels-gpu`: Physical GPU similarity & embedding construction kernel plugins
//! (`WgpuKernelPlugin` and `CudaKernelPlugin`), compiled only when `--features gpu` is enabled.

pub mod gpu_cuda;
pub mod gpu_wgpu;

use tg_backend::{
    BackendTier, DophSignatureShard, KernelOp, KernelPlugin, Support, TopKHeapWorkspace,
};
use tg_core::{Result, VectorTileShard};

pub use gpu_cuda::{
    CudaSharedContext, cosine_knn_topk_gpu_cuda_ptx_inplace, has_cuda_device,
    minhash_topk_gpu_cuda_ptx_inplace, shared_cuda_context,
};
pub use gpu_wgpu::{
    MAX_GPU_TOPK, WgpuSharedContext, cosine_knn_topk_gpu_wgpu_inplace, has_gpu_wgpu_adapter,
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

    fn supports_kernel(&self, op: KernelOp) -> Support {
        match op {
            KernelOp::MinHash | KernelOp::CosineKnn => Support::Full,
            KernelOp::Jaccard => Support::None(
                "exact rarity-prefix filtered Jaccard (build_jaccard) is a CPU-only algorithm; use build_minhash or build_cosine_knn for GPU execution, or set engine to Auto/Cpu",
            ),
        }
    }

    fn max_top_k(&self) -> usize {
        MAX_GPU_TOPK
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

    fn supports_kernel(&self, op: KernelOp) -> Support {
        match op {
            KernelOp::MinHash | KernelOp::CosineKnn => Support::Full,
            KernelOp::Jaccard => Support::None(
                "exact rarity-prefix filtered Jaccard (build_jaccard) is a CPU-only algorithm; use build_minhash or build_cosine_knn for GPU execution, or set engine to Auto/Cpu",
            ),
        }
    }

    fn max_top_k(&self) -> usize {
        MAX_GPU_TOPK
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
}
