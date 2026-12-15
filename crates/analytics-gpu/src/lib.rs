//! `tg-analytics-gpu`: Physical GPU graph analytics plugins (`WgpuAnalyticsPlugin` and
//! `CudaAnalyticsPlugin`) with type-erased [`BackendCache`] VRAM CSR/CSC/DAG persistence for
//! `InMemory` graphs, hybrid cooperative-workgroup super-hub WGSL shaders, and out-of-core
//! chunked GPU execution (`ooc_gpu`) for `DiskScanned` graphs.
//!
//! Only the 12 operators with real GPU shaders (`PageRank`, `Ppr`, `EigenvectorCentrality`,
//! `KatzCentrality`, `Hits`, `Bfs`, `Sssp`, `Wcc`, `Lpa`, `KCore`, `Triangles`,
//! `ClusteringCoefficient`) are implemented; all other operators fall through to the
//! [`AnalyticsPlugin`] default `BackendUnsupported` response.

pub mod gpu_analytics;
pub mod gpu_community;
pub mod gpu_propagate;
pub mod gpu_shard;
pub mod ooc_gpu;

use std::sync::Arc;

use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendTier, CommunityResult, HitsResult, PageRankResult,
    PropagateResult, PropagateSpec, Support, TriangleResult,
};
use tg_core::Result;
use tg_kernels_gpu::{shared_cuda_context, shared_wgpu_context};
use tg_model::{BackingKind, Fragment, GraphStorageView, GraphView};

pub use gpu_analytics::{GpuCsrHandle, HUB_DEGREE_THRESHOLD};
pub use gpu_community::GpuUndirHandle;
pub use gpu_shard::{CudaShardComputePlugin, WgpuShardComputePlugin};

fn gpu_supports(op: AnalyticsOp) -> Support {
    match op {
        AnalyticsOp::EigenvectorCentrality
        | AnalyticsOp::KatzCentrality
        | AnalyticsOp::PageRank
        | AnalyticsOp::Ppr
        | AnalyticsOp::Hits
        | AnalyticsOp::Bfs
        | AnalyticsOp::Sssp
        | AnalyticsOp::Wcc
        | AnalyticsOp::Lpa
        | AnalyticsOp::KCore
        | AnalyticsOp::Triangles
        | AnalyticsOp::ClusteringCoefficient
        | AnalyticsOp::Propagate => Support::Full,
        _ => Support::None("operator has no GPU shader kernel; use Engine::Auto or Engine::Cpu"),
    }
}

fn acquire_in_memory_gpu_csr(g: &GraphView<'_>, frag: &Fragment) -> Result<Arc<GpuCsrHandle>> {
    let csr = Arc::clone(&frag.csr);
    g.cache
        .get_or_try_init::<GpuCsrHandle, _>(move || GpuCsrHandle::upload(&csr))
}

fn acquire_in_memory_gpu_undir(g: &GraphView<'_>, frag: &Fragment) -> Result<Arc<GpuUndirHandle>> {
    let csr = Arc::clone(&frag.csr);
    g.cache
        .get_or_try_init::<GpuUndirHandle, _>(move || GpuUndirHandle::upload(&csr))
}

/// Cross-vendor physical `wgpu` (`Vulkan / DirectX 12 / Metal`) graph analytics plugin (`"wgpu"`).
#[derive(Debug, Default)]
pub struct WgpuAnalyticsPlugin;

impl AnalyticsPlugin for WgpuAnalyticsPlugin {
    fn name(&self) -> &str {
        "wgpu"
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalGpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        shared_wgpu_context().map(|_| ()).map_err(|e| e.to_string())
    }

    fn supports(&self, op: AnalyticsOp, _backing: BackingKind) -> Support {
        gpu_supports(op)
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                acquire_in_memory_gpu_csr(g, frag)?.eigenvector_gpu_wgpu(max_iters, tol)
            }
            GraphStorageView::DiskScanned(catalog) => {
                ooc_gpu::eigenvector_ooc_gpu_wgpu(catalog, max_iters, tol)
            }
        }
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                acquire_in_memory_gpu_csr(g, frag)?.katz_gpu_wgpu(alpha, beta, max_iters, tol)
            }
            GraphStorageView::DiskScanned(catalog) => {
                ooc_gpu::katz_ooc_gpu_wgpu(catalog, alpha, beta, max_iters, tol)
            }
        }
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => acquire_in_memory_gpu_csr(g, frag)?
                .pagerank_or_ppr_gpu_wgpu(None, alpha, max_iters, tol_l1),
            GraphStorageView::DiskScanned(catalog) => {
                ooc_gpu::pagerank_or_ppr_ooc_gpu_wgpu(catalog, None, alpha, max_iters, tol_l1)
            }
        }
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => acquire_in_memory_gpu_csr(g, frag)?
                .pagerank_or_ppr_gpu_wgpu(Some(seeds), alpha, max_iters, tol_l1),
            GraphStorageView::DiskScanned(catalog) => ooc_gpu::pagerank_or_ppr_ooc_gpu_wgpu(
                catalog,
                Some(seeds),
                alpha,
                max_iters,
                tol_l1,
            ),
        }
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                acquire_in_memory_gpu_csr(g, frag)?.hits_gpu_wgpu(max_iters, tol)
            }
            GraphStorageView::DiskScanned(catalog) => {
                ooc_gpu::hits_ooc_gpu_wgpu(catalog, max_iters, tol)
            }
        }
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                acquire_in_memory_gpu_csr(g, frag)?.bfs_gpu_wgpu(source)
            }
            GraphStorageView::DiskScanned(catalog) => ooc_gpu::bfs_ooc_gpu_wgpu(catalog, source),
        }
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, _delta: f32) -> Result<Vec<f32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                acquire_in_memory_gpu_csr(g, frag)?.sssp_gpu_wgpu(&frag.csr, source)
            }
            GraphStorageView::DiskScanned(catalog) => ooc_gpu::sssp_ooc_gpu_wgpu(catalog, source),
        }
    }

    fn wcc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => acquire_in_memory_gpu_csr(g, frag)?.wcc_gpu_wgpu(),
            GraphStorageView::DiskScanned(catalog) => ooc_gpu::wcc_ooc_gpu_wgpu(catalog),
        }
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> Result<CommunityResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                acquire_in_memory_gpu_undir(g, frag)?.lpa_gpu_wgpu(max_iters)
            }
            GraphStorageView::DiskScanned(catalog) => {
                gpu_community::lpa_ooc_gpu_wgpu(catalog, max_iters)
            }
        }
    }

    fn k_core(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                acquire_in_memory_gpu_undir(g, frag)?.k_core_gpu_wgpu()
            }
            GraphStorageView::DiskScanned(catalog) => gpu_community::k_core_ooc_gpu_wgpu(catalog),
        }
    }

    fn triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                acquire_in_memory_gpu_undir(g, frag)?.triangles_gpu_wgpu()
            }
            GraphStorageView::DiskScanned(catalog) => {
                gpu_community::triangles_ooc_gpu_wgpu(catalog)
            }
        }
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                gpu_propagate::propagate_in_memory_gpu_wgpu(&frag.csr, spec)
            }
            GraphStorageView::DiskScanned(catalog) => {
                gpu_propagate::propagate_ooc_gpu_wgpu(catalog, spec)
            }
        }
    }
}

/// Explicit NVIDIA GPU analytics plugin (`"cuda"`): requires a live NVIDIA CUDA device before
/// dispatching physical GPU compute shaders.
#[derive(Debug, Default)]
pub struct CudaAnalyticsPlugin;

impl AnalyticsPlugin for CudaAnalyticsPlugin {
    fn name(&self) -> &str {
        "cuda"
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalGpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        shared_cuda_context().map_err(|e| e.to_string())?;
        shared_wgpu_context().map(|_| ()).map_err(|e| e.to_string())
    }

    fn supports(&self, op: AnalyticsOp, _backing: BackingKind) -> Support {
        gpu_supports(op)
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        WgpuAnalyticsPlugin.eigenvector_centrality(g, max_iters, tol)
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        WgpuAnalyticsPlugin.katz_centrality(g, alpha, beta, max_iters, tol)
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        WgpuAnalyticsPlugin.pagerank(g, alpha, max_iters, tol_l1)
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        WgpuAnalyticsPlugin.ppr(g, seeds, alpha, max_iters, tol_l1)
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        WgpuAnalyticsPlugin.hits(g, max_iters, tol)
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        WgpuAnalyticsPlugin.bfs(g, source)
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, delta: f32) -> Result<Vec<f32>> {
        WgpuAnalyticsPlugin.sssp(g, source, delta)
    }

    fn wcc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        WgpuAnalyticsPlugin.wcc(g)
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> Result<CommunityResult> {
        WgpuAnalyticsPlugin.lpa(g, max_iters)
    }

    fn k_core(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        WgpuAnalyticsPlugin.k_core(g)
    }

    fn triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        WgpuAnalyticsPlugin.triangles(g)
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        WgpuAnalyticsPlugin.propagate(g, spec)
    }
}
