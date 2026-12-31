//! `WgpuAnalyticsPlugin` registration, scoped VRAM handle cache, and non-empty buffer helper.

use std::sync::Arc;

use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendTier,
    GraphEntry::{Chunks, Resident},
    GraphKernel as G,
    Implementation::{self, Graph},
};
use tg_core::Result;
use tg_kernels_gpu::shared_wgpu_context;
use tg_model::{BackendCache, CacheLayout, CacheScope, Fragment};

use crate::{
    neighbors, ooc, propagate,
    resident::GpuCsrHandle,
    triangles::{self, GpuTriangleHandle},
};

/// WebGPU storage bindings require a non-empty buffer. The typed source
/// stays borrowed through initialization, including the zero placeholder.
pub(crate) fn upload_topology<T: bytemuck::Pod>(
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

// The process-wide WGPU_CTX owns exactly one device for its entire lifetime.
pub(crate) const CSR_SCOPE: CacheScope = CacheScope {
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

fn acquire_in_memory_gpu_csr(cache: &BackendCache, frag: &Fragment) -> Result<Arc<GpuCsrHandle>> {
    let csr = Arc::clone(&frag.csr);
    cache.get_or_try_init_scoped::<GpuCsrHandle, _>(CSR_SCOPE, move || GpuCsrHandle::upload(&csr))
}

fn acquire_triangles(cache: &BackendCache, frag: &Fragment) -> Result<Arc<GpuTriangleHandle>> {
    let csr = Arc::clone(&frag.csr);
    cache.get_or_try_init_scoped::<GpuTriangleHandle, _>(TRIANGLE_SCOPE, move || {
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

    fn implementations(&self) -> &[Implementation] {
        static KERNELS: &[Implementation] = &[
            Graph(G::EigenvectorCentrality(Resident(
                |f, cache, iters, tol| {
                    acquire_in_memory_gpu_csr(cache, f)?.eigenvector_gpu_wgpu(iters, tol)
                },
            ))),
            Graph(G::EigenvectorCentrality(Chunks(
                ooc::eigenvector_ooc_gpu_wgpu,
            ))),
            Graph(G::KatzCentrality(Resident(|f, cache, a, b, iters, tol| {
                acquire_in_memory_gpu_csr(cache, f)?.katz_gpu_wgpu(a, b, iters, tol)
            }))),
            Graph(G::KatzCentrality(Chunks(ooc::katz_ooc_gpu_wgpu))),
            Graph(G::PageRank(Resident(|f, cache, a, iters, tol| {
                acquire_in_memory_gpu_csr(cache, f)?.pagerank_or_ppr_gpu_wgpu(None, a, iters, tol)
            }))),
            Graph(G::PageRank(Chunks(|c, a, iters, tol| {
                ooc::pagerank_or_ppr_ooc_gpu_wgpu(c, None, a, iters, tol)
            }))),
            Graph(G::Ppr(Resident(|f, cache, seeds, a, iters, tol| {
                acquire_in_memory_gpu_csr(cache, f)?.pagerank_or_ppr_gpu_wgpu(
                    Some(seeds),
                    a,
                    iters,
                    tol,
                )
            }))),
            Graph(G::Ppr(Chunks(|c, seeds, a, iters, tol| {
                ooc::pagerank_or_ppr_ooc_gpu_wgpu(c, Some(seeds), a, iters, tol)
            }))),
            Graph(G::Hits(Resident(|f, cache, iters, tol| {
                acquire_in_memory_gpu_csr(cache, f)?.hits_gpu_wgpu(iters, tol)
            }))),
            Graph(G::Hits(Chunks(ooc::hits_ooc_gpu_wgpu))),
            Graph(G::Bfs(Resident(|f, cache, source| {
                acquire_in_memory_gpu_csr(cache, f)?.bfs_gpu_wgpu(source)
            }))),
            Graph(G::Bfs(Chunks(ooc::bfs_ooc_gpu_wgpu))),
            // The shader relaxes edges directly. Only CPU bucket queues use the width hint.
            Graph(G::Sssp(Resident(|f, cache, source, _| {
                acquire_in_memory_gpu_csr(cache, f)?.sssp_gpu_wgpu(&f.csr, source)
            }))),
            Graph(G::Sssp(Chunks(|c, source, _| {
                ooc::sssp_ooc_gpu_wgpu(c, source)
            }))),
            Graph(G::Wcc(Resident(|f, cache| {
                acquire_in_memory_gpu_csr(cache, f)?.wcc_gpu_wgpu()
            }))),
            Graph(G::Wcc(Chunks(ooc::wcc_ooc_gpu_wgpu))),
            Graph(G::Lpa(Resident(|f, cache, iters| {
                neighbors::resident::lpa_gpu_wgpu(cache, &f.csr, iters)
            }))),
            Graph(G::Lpa(Chunks(neighbors::stream::lpa_ooc_gpu_wgpu))),
            Graph(G::KCore(Resident(|f, cache| {
                neighbors::resident::k_core_gpu_wgpu(cache, &f.csr)
            }))),
            Graph(G::KCore(Chunks(neighbors::stream::k_core_ooc_gpu_wgpu))),
            Graph(G::Triangles(Resident(|f, cache| {
                acquire_triangles(cache, f)?.triangles_gpu_wgpu()
            }))),
            Graph(G::Triangles(Chunks(triangles::triangles_ooc_gpu_wgpu))),
            Graph(G::Propagate(Resident(|f, _, spec| {
                propagate::propagate_in_memory_gpu_wgpu(&f.csr, spec)
            }))),
            Graph(G::Propagate(Chunks(propagate::propagate_ooc_gpu_wgpu))),
        ];
        KERNELS
    }
}
