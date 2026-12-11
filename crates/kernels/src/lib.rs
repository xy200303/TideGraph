//! `tg-kernels`: Pure in-memory/VRAM similarity & embedding graph construction kernels.
//!
//! Strictly isolated from filesystem, environment variables, and network access.

pub mod approx_minhash;
pub mod cosine_knn;
pub mod exact_join;
#[cfg(feature = "gpu")]
pub mod gpu_cuda;
#[cfg(feature = "gpu")]
pub mod gpu_wgpu;
pub mod topk_heap;

use tg_core::{EntityTileShard, Error, Result, VectorTileShard};

pub use approx_minhash::{
    DOPH_BINS, DophSignatureShard, SIG_WORDS, encode_doph_signatures, estimate_doph_jaccard_simd,
    minhash_topk_cpu_simd_inplace,
};
pub use cosine_knn::cosine_knn_topk_cpu_simd_inplace;
pub use exact_join::{
    compute_prefix_len, jaccard_topk_cpu_roaring_inplace, jaccard_topk_cpu_simd_inplace,
    sorted_weighted_intersection,
};
pub use topk_heap::{
    NeighborCandidate, TopKHeapWorkspace, is_better_candidate, update_row_topk_heap_inplace,
};

/// Hardware execution backend selector for graph construction kernels.
///
/// Enforces the strict explicit-GPU fail-fast contract:
/// - `Auto` may fall back `CUDA PTX -> physical wgpu -> CPU SIMD`.
/// - `Gpu`, `GpuCuda`, and `GpuWgpu` **never** silently downgrade to CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeDevice {
    /// Smart cost router (`CUDA PTX > physical wgpu > CPU SIMD`).
    Auto,
    /// Multi-core CPU with flat CSR prefix filtering / `pulp` AVX-512/AVX2/NEON / SWAR POPCNT.
    CpuSimd,
    /// Multi-core CPU with CRoaring compressed prefix postings.
    CpuRoaring,
    /// Explicit physical GPU (`CUDA PTX > physical wgpu`; errors immediately if no physical GPU exists).
    Gpu,
    /// Explicit NVIDIA CUDA PTX (`cudarc`; refuses fallback to `wgpu` or `CPU`).
    GpuCuda,
    /// Explicit cross-vendor physical `wgpu` (`Vulkan / DX12 / Metal`; refuses fallback to `CPU`).
    GpuWgpu,
}

impl ComputeDevice {
    /// True if caller explicitly demanded a GPU track (`Gpu`, `GpuCuda`, or `GpuWgpu`).
    #[inline]
    pub fn is_explicit_gpu(self) -> bool {
        matches!(self, Self::Gpu | Self::GpuCuda | Self::GpuWgpu)
    }

    /// Canonical backend name string for error diagnostics.
    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::CpuSimd => "cpu_simd",
            Self::CpuRoaring => "cpu_roaring",
            Self::Gpu => "gpu",
            Self::GpuCuda => "cuda",
            Self::GpuWgpu => "wgpu",
        }
    }
}

/// Similarity join precision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimilarityMode {
    /// Lossless exact weighted/unweighted Jaccard via PPJoin rarity prefix filtering (`CPU` only).
    Exact,
    /// High-throughput approximate Jaccard via 64-byte DOPH 4-bit MinHash signatures (`CPU` & `GPU`).
    ApproxDoph,
}

/// Probe whether any physical GPU backend (`CUDA` or physical `wgpu`) is compiled in and detected.
pub fn has_gpu_backend() -> bool {
    has_cuda_backend() || has_wgpu_backend()
}

/// Probe whether NVIDIA dynamic CUDA PTX execution is compiled in and physically detected.
pub fn has_cuda_backend() -> bool {
    #[cfg(feature = "gpu")]
    {
        gpu_cuda::has_cuda_device()
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// Probe whether a physical cross-vendor `wgpu` adapter (excluding `WARP`/`llvmpipe`) is compiled in and detected.
pub fn has_wgpu_backend() -> bool {
    #[cfg(feature = "gpu")]
    {
        gpu_wgpu::has_gpu_wgpu_adapter()
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// Evaluate `(anchor_shard, incoming_shard)` sparse feature similarity (`Exact` or `ApproxDoph`)
/// and fuse-update `workspace` Top-K neighbors in-place.
pub fn fused_jaccard_topk_inplace(
    anchor_shard: &EntityTileShard,
    incoming_shard: &EntityTileShard,
    idf_weights: &[f32],
    threshold_tau: f32,
    mode: SimilarityMode,
    device: ComputeDevice,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    match mode {
        SimilarityMode::Exact => {
            if device.is_explicit_gpu() {
                return Err(Error::BackendUnsupported {
                    backend: device.label().into(),
                    algorithm: "build_jaccard".into(),
                    reason: "exact rarity-prefix filtered Jaccard (build_jaccard) is a CPU-only algorithm; use build_minhash or build_cosine_knn for GPU execution, or set engine to Auto/Cpu".into(),
                });
            }
            match device {
                ComputeDevice::CpuRoaring => jaccard_topk_cpu_roaring_inplace(
                    anchor_shard,
                    incoming_shard,
                    idf_weights,
                    threshold_tau,
                    workspace,
                ),
                _ => jaccard_topk_cpu_simd_inplace(
                    anchor_shard,
                    incoming_shard,
                    idf_weights,
                    threshold_tau,
                    workspace,
                ),
            }
        }
        SimilarityMode::ApproxDoph => {
            let anchor_sigs =
                encode_doph_signatures(anchor_shard, idf_weights, 0x517C_C1B7_2722_0A95)?;
            let incoming_sigs =
                encode_doph_signatures(incoming_shard, idf_weights, 0x517C_C1B7_2722_0A95)?;

            match device {
                ComputeDevice::CpuSimd | ComputeDevice::CpuRoaring => {
                    minhash_topk_cpu_simd_inplace(
                        &anchor_sigs,
                        &incoming_sigs,
                        threshold_tau,
                        workspace,
                    )
                }
                ComputeDevice::GpuCuda => {
                    #[cfg(feature = "gpu")]
                    {
                        gpu_cuda::minhash_topk_gpu_cuda_ptx_inplace(
                            &anchor_sigs,
                            &incoming_sigs,
                            threshold_tau,
                            workspace,
                        )
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        Err(gpu_feature_disabled_err("cuda"))
                    }
                }
                ComputeDevice::GpuWgpu => {
                    #[cfg(feature = "gpu")]
                    {
                        gpu_wgpu::minhash_topk_gpu_wgpu_inplace(
                            &anchor_sigs,
                            &incoming_sigs,
                            threshold_tau,
                            workspace,
                        )
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        Err(gpu_feature_disabled_err("wgpu"))
                    }
                }
                ComputeDevice::Gpu => {
                    #[cfg(feature = "gpu")]
                    {
                        if gpu_cuda::has_cuda_device() {
                            return gpu_cuda::minhash_topk_gpu_cuda_ptx_inplace(
                                &anchor_sigs,
                                &incoming_sigs,
                                threshold_tau,
                                workspace,
                            );
                        }
                        gpu_wgpu::minhash_topk_gpu_wgpu_inplace(
                            &anchor_sigs,
                            &incoming_sigs,
                            threshold_tau,
                            workspace,
                        )
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        Err(gpu_feature_disabled_err("gpu"))
                    }
                }
                ComputeDevice::Auto => {
                    #[cfg(feature = "gpu")]
                    {
                        let total_pairs = anchor_sigs.num_nodes * incoming_sigs.num_nodes;
                        if total_pairs >= 16_384 && workspace.top_k <= gpu_wgpu::MAX_GPU_TOPK {
                            if gpu_cuda::has_cuda_device() {
                                return gpu_cuda::minhash_topk_gpu_cuda_ptx_inplace(
                                    &anchor_sigs,
                                    &incoming_sigs,
                                    threshold_tau,
                                    workspace,
                                );
                            }
                            if gpu_wgpu::has_gpu_wgpu_adapter() {
                                return gpu_wgpu::minhash_topk_gpu_wgpu_inplace(
                                    &anchor_sigs,
                                    &incoming_sigs,
                                    threshold_tau,
                                    workspace,
                                );
                            }
                        }
                    }
                    minhash_topk_cpu_simd_inplace(
                        &anchor_sigs,
                        &incoming_sigs,
                        threshold_tau,
                        workspace,
                    )
                }
            }
        }
    }
}

/// Evaluate `(anchor_vecs, incoming_vecs)` dense Cosine KNN similarity
/// and fuse-update `workspace` Top-K neighbors in-place.
pub fn fused_cosine_knn_topk_inplace(
    anchor_vecs: &VectorTileShard,
    incoming_vecs: &VectorTileShard,
    threshold_tau: f32,
    device: ComputeDevice,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    match device {
        ComputeDevice::CpuSimd | ComputeDevice::CpuRoaring => {
            cosine_knn_topk_cpu_simd_inplace(anchor_vecs, incoming_vecs, threshold_tau, workspace)
        }
        ComputeDevice::GpuCuda => {
            #[cfg(feature = "gpu")]
            {
                gpu_cuda::cosine_knn_topk_gpu_cuda_ptx_inplace(
                    anchor_vecs,
                    incoming_vecs,
                    threshold_tau,
                    workspace,
                )
            }
            #[cfg(not(feature = "gpu"))]
            {
                Err(gpu_feature_disabled_err("cuda"))
            }
        }
        ComputeDevice::GpuWgpu => {
            #[cfg(feature = "gpu")]
            {
                gpu_wgpu::cosine_knn_topk_gpu_wgpu_inplace(
                    anchor_vecs,
                    incoming_vecs,
                    threshold_tau,
                    workspace,
                )
            }
            #[cfg(not(feature = "gpu"))]
            {
                Err(gpu_feature_disabled_err("wgpu"))
            }
        }
        ComputeDevice::Gpu => {
            #[cfg(feature = "gpu")]
            {
                if gpu_cuda::has_cuda_device() {
                    return gpu_cuda::cosine_knn_topk_gpu_cuda_ptx_inplace(
                        anchor_vecs,
                        incoming_vecs,
                        threshold_tau,
                        workspace,
                    );
                }
                gpu_wgpu::cosine_knn_topk_gpu_wgpu_inplace(
                    anchor_vecs,
                    incoming_vecs,
                    threshold_tau,
                    workspace,
                )
            }
            #[cfg(not(feature = "gpu"))]
            {
                Err(gpu_feature_disabled_err("gpu"))
            }
        }
        ComputeDevice::Auto => {
            #[cfg(feature = "gpu")]
            {
                let total_ops = anchor_vecs.num_nodes * incoming_vecs.num_nodes * anchor_vecs.dim;
                if total_ops >= 1_000_000 && workspace.top_k <= gpu_wgpu::MAX_GPU_TOPK {
                    if gpu_cuda::has_cuda_device() {
                        return gpu_cuda::cosine_knn_topk_gpu_cuda_ptx_inplace(
                            anchor_vecs,
                            incoming_vecs,
                            threshold_tau,
                            workspace,
                        );
                    }
                    if gpu_wgpu::has_gpu_wgpu_adapter() {
                        return gpu_wgpu::cosine_knn_topk_gpu_wgpu_inplace(
                            anchor_vecs,
                            incoming_vecs,
                            threshold_tau,
                            workspace,
                        );
                    }
                }
            }
            cosine_knn_topk_cpu_simd_inplace(anchor_vecs, incoming_vecs, threshold_tau, workspace)
        }
    }
}

#[cfg(not(feature = "gpu"))]
fn gpu_feature_disabled_err(backend: &str) -> Error {
    Error::BackendNotAvailable {
        backend: backend.into(),
        reason:
            "binary was built without Cargo feature `--features gpu`; refusing silent CPU fallback"
                .into(),
    }
}
