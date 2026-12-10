//! `tidegraph-kernels`: Pure in-memory/VRAM similarity graph construction kernels.
//!
//! Strictly isolated from filesystem, environment variables, and network access.

pub mod approx_minhash;
pub mod exact_join;
#[cfg(feature = "gpu")]
pub mod gpu_wgpu;
pub mod topk_heap;

use tidegraph_core::{EntityTileShard, Result};

pub use approx_minhash::{
    encode_doph_signatures, estimate_doph_jaccard_simd, minhash_topk_cpu_simd_inplace,
    DophSignatureShard, DOPH_BINS, SIG_WORDS,
};
pub use exact_join::{
    compute_prefix_len, jaccard_topk_cpu_roaring_inplace, jaccard_topk_cpu_simd_inplace,
    sorted_weighted_intersection,
};
pub use topk_heap::{
    is_better_candidate, update_row_topk_heap_inplace, NeighborCandidate, TopKHeapWorkspace,
};

/// Hardware execution backend selector for similarity graph construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeDevice {
    /// Auto-detect best available hardware (GPU if compiled & present, otherwise CPU SIMD).
    Auto,
    /// Multi-core CPU with epoch-stamped flat CSR prefix filtering / SWAR POPCNT SIMD.
    CpuSimd,
    /// Multi-core CPU with RoaringBitmap compressed prefix postings.
    CpuRoaring,
    /// Cross-vendor GPU backend (Vulkan / DX12 / Metal / CubeCL-wgpu).
    Gpu,
}

/// Similarity join precision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimilarityMode {
    /// Lossless exact weighted/unweighted Jaccard via PPJoin rarity prefix filtering.
    Exact,
    /// High-throughput approximate Jaccard via 64-byte DOPH 4-bit MinHash signatures.
    ApproxDoph,
}

/// Probe whether a GPU compute backend is compiled in and physically detected.
pub fn has_gpu_backend() -> bool {
    #[cfg(feature = "gpu")]
    {
        gpu_wgpu::has_gpu_wgpu_adapter()
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// Unified hardware-agnostic entry point to evaluate `(anchor_shard, incoming_shard)`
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
        SimilarityMode::Exact => match device {
            ComputeDevice::CpuRoaring => jaccard_topk_cpu_roaring_inplace(
                anchor_shard,
                incoming_shard,
                idf_weights,
                threshold_tau,
                workspace,
            ),
            // Exact variable-length prefix join runs on our lossless flat-CSR CPU SIMD engine
            // (and serves as automatic fallback when `Auto` is selected in Exact mode).
            ComputeDevice::Auto | ComputeDevice::CpuSimd | ComputeDevice::Gpu => {
                jaccard_topk_cpu_simd_inplace(
                    anchor_shard,
                    incoming_shard,
                    idf_weights,
                    threshold_tau,
                    workspace,
                )
            }
        },
        SimilarityMode::ApproxDoph => {
            let anchor_sigs =
                encode_doph_signatures(anchor_shard, idf_weights, 0x517C_C1B7_2722_0A95)?;
            let incoming_sigs =
                encode_doph_signatures(incoming_shard, idf_weights, 0x517C_C1B7_2722_0A95)?;

            match device {
                ComputeDevice::Gpu => {
                    #[cfg(feature = "gpu")]
                    {
                        gpu_wgpu::minhash_topk_gpu_cubecl_inplace(
                            &anchor_sigs,
                            &incoming_sigs,
                            threshold_tau,
                            workspace,
                        )
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        Err(tidegraph_core::TideGraphError::BackendNotAvailable {
                            backend: "gpu".into(),
                            reason:
                                "rebuild with Cargo feature `--features gpu` to enable GPU kernels"
                                    .into(),
                        })
                    }
                }
                ComputeDevice::Auto => {
                    #[cfg(feature = "gpu")]
                    {
                        if gpu_wgpu::has_gpu_wgpu_adapter() && workspace.top_k <= 128 {
                            return gpu_wgpu::minhash_topk_gpu_cubecl_inplace(
                                &anchor_sigs,
                                &incoming_sigs,
                                threshold_tau,
                                workspace,
                            );
                        }
                    }
                    minhash_topk_cpu_simd_inplace(
                        &anchor_sigs,
                        &incoming_sigs,
                        threshold_tau,
                        workspace,
                    )
                }
                ComputeDevice::CpuSimd | ComputeDevice::CpuRoaring => {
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
