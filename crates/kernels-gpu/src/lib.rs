//! `tg-kernels-gpu`: Physical GPU similarity, embedding, and rule-based construction plugins.

pub mod cuda;
pub mod custom;
mod plugin;
pub mod rules;
pub mod wgpu;

pub use cuda::{
    CudaSharedContext, cosine_knn_f16_topk_gpu_cuda_ptx_inplace,
    cosine_knn_topk_gpu_cuda_ptx_inplace, has_cuda_device, jaccard_topk_gpu_cuda_ptx_inplace,
    minhash_topk_gpu_cuda_ptx_inplace, shared_cuda_context,
};
pub use custom::prepare_edge_tile_gpu_wgpu;
pub use plugin::{CudaKernelPlugin, WgpuKernelPlugin};
pub use rules::{PackedGpuNodeColumns, WGSL_KERNEL_PREAMBLE, WgslTargetKind, emit_wgsl_expr_block};
pub use wgpu::{
    MAX_GPU_TOPK, WgpuSharedContext, cosine_knn_f16_topk_gpu_wgpu_inplace,
    cosine_knn_topk_gpu_wgpu_inplace, has_gpu_wgpu_adapter, jaccard_topk_gpu_wgpu_inplace,
    minhash_topk_gpu_wgpu_inplace, shared_wgpu_context,
};
