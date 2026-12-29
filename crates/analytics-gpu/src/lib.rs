//! wgpu analytics over resident and streamed graph views. Only native implementations are registered.

mod compute;
pub mod gpu_analytics;
pub mod gpu_propagate;
mod neighbors;
pub mod ooc_gpu;
mod shard;
mod triangles;

use std::sync::Arc;

use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendTier, CommunityResult, HitsResult, PageRankResult,
    PropagateResult, PropagateSpec, Support, TriangleResult,
};
use tg_core::Result;
use tg_kernels_gpu::shared_wgpu_context;
use tg_model::{BackendCache, BackingKind, CacheLayout, CacheScope, Fragment, GraphView};

pub use gpu_analytics::{GpuCsrHandle, HUB_DEGREE_THRESHOLD};
pub use shard::WgpuShardComputePlugin;
use triangles::GpuTriangleHandle;

/// WebGPU storage bindings require a non-empty buffer. The typed source
/// stays borrowed through initialization, including the zero placeholder.
fn upload_topology<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    let dummy = [T::zeroed()];
    let contents = bytemuck::cast_slice(if data.is_empty() { &dummy[..] } else { data });
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage: wgpu::BufferUsages::STORAGE,
    });
    tg_core::ExecutionWork::record_gpu_upload(contents.len());
    buffer
}

fn gpu_supports(op: AnalyticsOp, backing: BackingKind) -> Support {
    use AnalyticsOp::*;
    if backing == BackingKind::DiskScanned && matches!(op, Propagate) {
        return Support::Partial(
            "undirected propagation on directed inputs requires a budgeted CSR",
        );
    }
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

// The process-wide WGPU_CTX owns exactly one device for its entire lifetime.
const CSR_SCOPE: CacheScope = CacheScope {
    device: Some(("wgpu", 0)),
    layout: CacheLayout::Csr,
    precision_bits: 32,
    partition_version: 0,
    feature_version: None,
};
const TRIANGLE_SCOPE: CacheScope = CacheScope {
    layout: CacheLayout::Undirected {
        policy: "simple-degree-ordered-dag/v1",
    },
    ..CSR_SCOPE
};

fn acquire_in_memory_gpu_csr(g: &GraphView<'_>, frag: &Fragment) -> Result<Arc<GpuCsrHandle>> {
    let csr = Arc::clone(&frag.csr);
    g.cache
        .get_or_try_init_scoped::<GpuCsrHandle, _>(CSR_SCOPE, move || GpuCsrHandle::upload(&csr))
}

fn acquire_triangles(g: &GraphView<'_>, frag: &Fragment) -> Result<Arc<GpuTriangleHandle>> {
    let csr = Arc::clone(&frag.csr);
    g.cache
        .get_or_try_init_scoped::<GpuTriangleHandle, _>(TRIANGLE_SCOPE, move || {
            GpuTriangleHandle::upload(&csr)
        })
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

    fn supports(&self, op: AnalyticsOp, backing: BackingKind) -> Support {
        gpu_supports(op, backing)
    }

    fn has_cached_input(&self, op: AnalyticsOp, cache: &BackendCache) -> bool {
        use AnalyticsOp::*;
        match op {
            Lpa => neighbors::Kind::Labels.cached(cache),
            KCore => neighbors::Kind::Core.cached(cache),
            Triangles | ClusteringCoefficient => cache
                .get_scoped::<GpuTriangleHandle>(TRIANGLE_SCOPE)
                .is_some(),
            EigenvectorCentrality | KatzCentrality | PageRank | Ppr | Hits | Bfs | Sssp | Wcc => {
                cache.get_scoped::<GpuCsrHandle>(CSR_SCOPE).is_some()
            }
            _ => false,
        }
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        g.dispatch(
            |frag| acquire_in_memory_gpu_csr(g, frag)?.eigenvector_gpu_wgpu(max_iters, tol),
            |catalog| ooc_gpu::eigenvector_ooc_gpu_wgpu(catalog, max_iters, tol),
        )
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        g.dispatch(
            |frag| acquire_in_memory_gpu_csr(g, frag)?.katz_gpu_wgpu(alpha, beta, max_iters, tol),
            |catalog| ooc_gpu::katz_ooc_gpu_wgpu(catalog, alpha, beta, max_iters, tol),
        )
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        g.dispatch(
            |frag| {
                acquire_in_memory_gpu_csr(g, frag)?
                    .pagerank_or_ppr_gpu_wgpu(None, alpha, max_iters, tol_l1)
            },
            |catalog| {
                ooc_gpu::pagerank_or_ppr_ooc_gpu_wgpu(catalog, None, alpha, max_iters, tol_l1)
            },
        )
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        g.dispatch(
            |frag| {
                acquire_in_memory_gpu_csr(g, frag)?.pagerank_or_ppr_gpu_wgpu(
                    Some(seeds),
                    alpha,
                    max_iters,
                    tol_l1,
                )
            },
            |catalog| {
                ooc_gpu::pagerank_or_ppr_ooc_gpu_wgpu(
                    catalog,
                    Some(seeds),
                    alpha,
                    max_iters,
                    tol_l1,
                )
            },
        )
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        g.dispatch(
            |frag| acquire_in_memory_gpu_csr(g, frag)?.hits_gpu_wgpu(max_iters, tol),
            |catalog| ooc_gpu::hits_ooc_gpu_wgpu(catalog, max_iters, tol),
        )
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        g.dispatch(
            |frag| acquire_in_memory_gpu_csr(g, frag)?.bfs_gpu_wgpu(source),
            |catalog| ooc_gpu::bfs_ooc_gpu_wgpu(catalog, source),
        )
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, _delta: f32) -> Result<Vec<f32>> {
        g.dispatch(
            |frag| acquire_in_memory_gpu_csr(g, frag)?.sssp_gpu_wgpu(&frag.csr, source),
            |catalog| ooc_gpu::sssp_ooc_gpu_wgpu(catalog, source),
        )
    }

    fn wcc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        g.dispatch(
            |frag| acquire_in_memory_gpu_csr(g, frag)?.wcc_gpu_wgpu(),
            ooc_gpu::wcc_ooc_gpu_wgpu,
        )
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> Result<CommunityResult> {
        g.dispatch(
            |frag| neighbors::resident::lpa_gpu_wgpu(g.cache, &frag.csr, max_iters),
            |catalog| neighbors::stream::lpa_ooc_gpu_wgpu(catalog, max_iters),
        )
    }

    fn k_core(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        g.dispatch(
            |frag| neighbors::resident::k_core_gpu_wgpu(g.cache, &frag.csr),
            neighbors::stream::k_core_ooc_gpu_wgpu,
        )
    }

    fn triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        g.dispatch(
            |frag| acquire_triangles(g, frag)?.triangles_gpu_wgpu(),
            triangles::triangles_ooc_gpu_wgpu,
        )
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        g.dispatch(
            |frag| gpu_propagate::propagate_in_memory_gpu_wgpu(&frag.csr, spec),
            |catalog| gpu_propagate::propagate_ooc_gpu_wgpu(catalog, spec),
        )
    }
}
