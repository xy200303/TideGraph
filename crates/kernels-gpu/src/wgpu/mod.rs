//! Cross-vendor physical `wgpu` (`Vulkan / DirectX 12 / Metal`) graph construction kernels.

mod buffers;
mod context;
mod cosine;
mod jaccard;
mod minhash;

pub use context::{MAX_GPU_TOPK, WgpuSharedContext, has_gpu_wgpu_adapter, shared_wgpu_context};
pub use cosine::{cosine_knn_f16_topk_gpu_wgpu_inplace, cosine_knn_topk_gpu_wgpu_inplace};
pub use jaccard::jaccard_topk_gpu_wgpu_inplace;
pub(crate) use jaccard::{PreparedJaccardBuffers, prepare_jaccard_gpu_buffers};
pub use minhash::minhash_topk_gpu_wgpu_inplace;

mod layout;
pub use layout::rule_pipeline_layout;
