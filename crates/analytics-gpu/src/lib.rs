//! `tg-analytics-gpu`: Physical GPU graph analytics plugins (`WgpuAnalyticsPlugin` and
//! `CudaAnalyticsPlugin`) with type-erased [`BackendCache`] VRAM CSR/CSC persistence.
//!
//! Only the operators with real GPU shaders (`PageRank`, `Ppr`, `EigenvectorCentrality`,
//! `KatzCentrality`, `Hits`, `Bfs`, `Sssp`, `Wcc`) are implemented; all other operators fall
//! through to the [`AnalyticsPlugin`] default `BackendUnsupported` response.

pub mod gpu_analytics;

use std::sync::Arc;

use tg_backend::{AnalyticsOp, AnalyticsPlugin, BackendTier, HitsResult, PageRankResult, Support};
use tg_core::{CsrGraph, Result};
use tg_kernels_gpu::{shared_cuda_context, shared_wgpu_context};
use tg_model::{BackingKind, GraphStorageView, GraphView};

pub use gpu_analytics::GpuCsrHandle;

fn gpu_supports(op: AnalyticsOp) -> Support {
    match op {
        AnalyticsOp::EigenvectorCentrality
        | AnalyticsOp::KatzCentrality
        | AnalyticsOp::PageRank
        | AnalyticsOp::Ppr
        | AnalyticsOp::Hits
        | AnalyticsOp::Bfs
        | AnalyticsOp::Sssp
        | AnalyticsOp::Wcc => Support::Full,
        _ => Support::None("operator has no GPU shader kernel; use Engine::Auto or Engine::Cpu"),
    }
}

fn acquire_gpu_csr(g: &GraphView<'_>) -> Result<(Arc<GpuCsrHandle>, Option<CsrGraph>)> {
    match g.storage {
        GraphStorageView::InMemory(frag) => {
            let csr = Arc::clone(&frag.csr);
            let handle = g
                .cache
                .get_or_try_init::<GpuCsrHandle, _>(move || GpuCsrHandle::upload(&csr))?;
            Ok((handle, None))
        }
        GraphStorageView::DiskScanned(catalog) => {
            let mem = catalog.materialize_in_memory()?;
            let handle = GpuCsrHandle::upload(&mem)?;
            Ok((handle, Some(mem)))
        }
    }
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
        let (handle, _) = acquire_gpu_csr(g)?;
        handle.eigenvector_gpu_wgpu(max_iters, tol)
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let (handle, _) = acquire_gpu_csr(g)?;
        handle.katz_gpu_wgpu(alpha, beta, max_iters, tol)
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        let (handle, _) = acquire_gpu_csr(g)?;
        handle.pagerank_or_ppr_gpu_wgpu(None, alpha, max_iters, tol_l1)
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        let (handle, _) = acquire_gpu_csr(g)?;
        handle.pagerank_or_ppr_gpu_wgpu(Some(seeds), alpha, max_iters, tol_l1)
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        let (handle, _) = acquire_gpu_csr(g)?;
        handle.hits_gpu_wgpu(max_iters, tol)
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        let (handle, _) = acquire_gpu_csr(g)?;
        handle.bfs_gpu_wgpu(source)
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, _delta: f32) -> Result<Vec<f32>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                let (handle, _) = acquire_gpu_csr(g)?;
                handle.sssp_gpu_wgpu(&frag.csr, source)
            }
            GraphStorageView::DiskScanned(_) => {
                let (handle, mem_opt) = acquire_gpu_csr(g)?;
                if let Some(ref mem) = mem_opt {
                    handle.sssp_gpu_wgpu(mem, source)
                } else {
                    Ok(Vec::new())
                }
            }
        }
    }

    fn wcc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let (handle, _) = acquire_gpu_csr(g)?;
        handle.wcc_gpu_wgpu()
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
}
