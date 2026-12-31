//! `WgpuKernelPlugin` and `CudaKernelPlugin` registrations.

use tg_backend::{BackendTier, CosineTiles, JaccardTile, KernelPlugin, MinHashTile, PrepareTile};

use crate::cuda::{
    cosine_knn_f16_topk_gpu_cuda_ptx_inplace, cosine_knn_topk_gpu_cuda_ptx_inplace,
    jaccard_topk_gpu_cuda_ptx_inplace, minhash_topk_gpu_cuda_ptx_inplace, shared_cuda_context,
};
use crate::custom::prepare_edge_tile_gpu_wgpu;
use crate::wgpu::{
    MAX_GPU_TOPK, cosine_knn_f16_topk_gpu_wgpu_inplace, cosine_knn_topk_gpu_wgpu_inplace,
    jaccard_topk_gpu_wgpu_inplace, minhash_topk_gpu_wgpu_inplace, shared_wgpu_context,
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

    fn jaccard_entry(&self) -> Option<JaccardTile> {
        Some(jaccard_topk_gpu_wgpu_inplace)
    }
    fn minhash_entry(&self) -> Option<MinHashTile> {
        Some(minhash_topk_gpu_wgpu_inplace)
    }
    fn cosine_entry(&self) -> Option<CosineTiles> {
        Some(CosineTiles {
            f32: cosine_knn_topk_gpu_wgpu_inplace,
            f16: cosine_knn_f16_topk_gpu_wgpu_inplace,
        })
    }
    fn max_top_k(&self) -> usize {
        MAX_GPU_TOPK
    }
    fn edge_tile_entry(&self) -> Option<PrepareTile> {
        Some(prepare_edge_tile_gpu_wgpu)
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

    fn jaccard_entry(&self) -> Option<JaccardTile> {
        Some(jaccard_topk_gpu_cuda_ptx_inplace)
    }
    fn minhash_entry(&self) -> Option<MinHashTile> {
        Some(minhash_topk_gpu_cuda_ptx_inplace)
    }
    fn cosine_entry(&self) -> Option<CosineTiles> {
        Some(CosineTiles {
            f32: cosine_knn_topk_gpu_cuda_ptx_inplace,
            f16: cosine_knn_f16_topk_gpu_cuda_ptx_inplace,
        })
    }
    fn max_top_k(&self) -> usize {
        MAX_GPU_TOPK
    }
}
