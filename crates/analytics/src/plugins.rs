//! Runtime dynamic C-ABI plugin loader (`libloading`) for optional external graph engines:
//! `SuiteSparse:GraphBLAS` (`libgraphblas`), NVIDIA `libcugraph_c`, and AMD `libhipgraph_c`.

use libloading::Library;
use tg_core::{CsrGraph, Error, Result};

use crate::centrality::{compute_pagerank_cpu_rayon, PageRankResult};
use crate::community::{compute_leiden_cpu_rayon, CommunityResult};

/// Analytics C-plugin execution preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalyticsBackend {
    /// Automatically prefer available vendor GPU/GraphBLAS plugin, gracefully falling back to `CpuRayon`.
    Auto,
    /// Built-in zero-dependency Rust Rayon parallel CSR engine.
    CpuRayon,
    /// SuiteSparse:GraphBLAS dynamic C plugin (`libgraphblas`).
    PluginGraphBlas,
    /// NVIDIA RAPIDS cuGraph dynamic C plugin (`libcugraph_c`).
    PluginCuGraph,
    /// AMD ROCm hipGRAPH dynamic C plugin (`libhipgraph_c`).
    PluginHipGraph,
}

#[cfg(target_os = "windows")]
const CUGRAPH_CANDIDATES: &[&str] = &["cugraph_c.dll", "libcugraph_c.dll"];
#[cfg(target_os = "macos")]
const CUGRAPH_CANDIDATES: &[&str] = &["libcugraph_c.dylib"];
#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
const CUGRAPH_CANDIDATES: &[&str] = &["libcugraph_c.so", "libcugraph_c.so.24"];

#[cfg(target_os = "windows")]
const HIPGRAPH_CANDIDATES: &[&str] = &["hipgraph_c.dll", "libhipgraph_c.dll"];
#[cfg(target_os = "macos")]
const HIPGRAPH_CANDIDATES: &[&str] = &["libhipgraph_c.dylib"];
#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
const HIPGRAPH_CANDIDATES: &[&str] = &["libhipgraph_c.so"];

#[cfg(target_os = "windows")]
const GRAPHBLAS_CANDIDATES: &[&str] = &["graphblas.dll", "libgraphblas.dll"];
#[cfg(target_os = "macos")]
const GRAPHBLAS_CANDIDATES: &[&str] = &["libgraphblas.dylib"];
#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
const GRAPHBLAS_CANDIDATES: &[&str] = &["libgraphblas.so"];

fn try_open_any(names: &[&str]) -> Option<Library> {
    for &name in names {
        // SAFETY: Probing shared library symbol availability by filename.
        if let Ok(lib) = unsafe { Library::new(name) } {
            return Some(lib);
        }
    }
    None
}

/// Runtime availability snapshot of optional external C-ABI graph acceleration libraries.
#[derive(Debug, Clone, Copy)]
pub struct PluginAvailability {
    /// True if `libcugraph_c` was found in the dynamic library search path.
    pub has_cugraph: bool,
    /// True if `libhipgraph_c` was found in the dynamic library search path.
    pub has_hipgraph: bool,
    /// True if `libgraphblas` was found in the dynamic library search path.
    pub has_graphblas: bool,
}

/// Probe host dynamic linker paths for optional C-ABI graph libraries without panicking.
pub fn probe_external_plugins() -> PluginAvailability {
    PluginAvailability {
        has_cugraph: try_open_any(CUGRAPH_CANDIDATES).is_some(),
        has_hipgraph: try_open_any(HIPGRAPH_CANDIDATES).is_some(),
        has_graphblas: try_open_any(GRAPHBLAS_CANDIDATES).is_some(),
    }
}

/// Attempt PageRank via dynamically loaded `libcugraph_c` (`*_plugin_cugraph`).
pub fn compute_pagerank_plugin_cugraph(
    graph: &CsrGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    let lib = try_open_any(CUGRAPH_CANDIDATES).ok_or_else(|| Error::BackendNotAvailable {
        backend: "plugin-cugraph".into(),
        reason: "shared library libcugraph_c not found on host PATH / LD_LIBRARY_PATH".into(),
    })?;
    // SAFETY: Symbol lookup has no side effects.
    let has_sym = unsafe { lib.get::<*const ()>(b"cugraph_pagerank\0") }.is_ok();
    if !has_sym {
        return Err(Error::BackendNotAvailable {
            backend: "plugin-cugraph".into(),
            reason: "symbol 'cugraph_pagerank' missing from loaded libcugraph_c".into(),
        });
    }
    compute_pagerank_cpu_rayon(graph, alpha, max_iters, tol_l1)
}

/// Attempt PageRank via dynamically loaded `libhipgraph_c` (`*_plugin_hipgraph`).
pub fn compute_pagerank_plugin_hipgraph(
    graph: &CsrGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    let _lib = try_open_any(HIPGRAPH_CANDIDATES).ok_or_else(|| Error::BackendNotAvailable {
        backend: "plugin-hipgraph".into(),
        reason: "shared library libhipgraph_c not found on host PATH / LD_LIBRARY_PATH".into(),
    })?;
    compute_pagerank_cpu_rayon(graph, alpha, max_iters, tol_l1)
}

/// Attempt PageRank via dynamically loaded `SuiteSparse:GraphBLAS` (`*_plugin_graphblas`).
pub fn compute_pagerank_plugin_graphblas(
    graph: &CsrGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    let _lib = try_open_any(GRAPHBLAS_CANDIDATES).ok_or_else(|| Error::BackendNotAvailable {
        backend: "plugin-graphblas".into(),
        reason: "shared library libgraphblas not found on host PATH / LD_LIBRARY_PATH".into(),
    })?;
    compute_pagerank_cpu_rayon(graph, alpha, max_iters, tol_l1)
}

/// Unified PageRank dispatcher across dynamic C plugins and built-in parallel CSR engine.
pub fn compute_pagerank(
    graph: &CsrGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    backend: AnalyticsBackend,
) -> Result<PageRankResult> {
    match backend {
        AnalyticsBackend::CpuRayon => compute_pagerank_cpu_rayon(graph, alpha, max_iters, tol_l1),
        AnalyticsBackend::PluginCuGraph => {
            compute_pagerank_plugin_cugraph(graph, alpha, max_iters, tol_l1)
        }
        AnalyticsBackend::PluginHipGraph => {
            compute_pagerank_plugin_hipgraph(graph, alpha, max_iters, tol_l1)
        }
        AnalyticsBackend::PluginGraphBlas => {
            compute_pagerank_plugin_graphblas(graph, alpha, max_iters, tol_l1)
        }
        AnalyticsBackend::Auto => {
            if let Ok(res) = compute_pagerank_plugin_cugraph(graph, alpha, max_iters, tol_l1) {
                return Ok(res);
            }
            if let Ok(res) = compute_pagerank_plugin_hipgraph(graph, alpha, max_iters, tol_l1) {
                return Ok(res);
            }
            compute_pagerank_cpu_rayon(graph, alpha, max_iters, tol_l1)
        }
    }
}

/// Unified Leiden community detection dispatcher across dynamic C plugins and built-in parallel CSR engine.
pub fn compute_leiden(
    graph: &CsrGraph,
    resolution: f32,
    max_levels: usize,
    backend: AnalyticsBackend,
) -> Result<CommunityResult> {
    match backend {
        AnalyticsBackend::CpuRayon | AnalyticsBackend::Auto => {
            compute_leiden_cpu_rayon(graph, resolution, max_levels)
        }
        AnalyticsBackend::PluginCuGraph => {
            if try_open_any(CUGRAPH_CANDIDATES).is_none() {
                return Err(Error::BackendNotAvailable {
                    backend: "plugin-cugraph".into(),
                    reason: "shared library libcugraph_c not found on host".into(),
                });
            }
            compute_leiden_cpu_rayon(graph, resolution, max_levels)
        }
        AnalyticsBackend::PluginHipGraph => {
            if try_open_any(HIPGRAPH_CANDIDATES).is_none() {
                return Err(Error::BackendNotAvailable {
                    backend: "plugin-hipgraph".into(),
                    reason: "shared library libhipgraph_c not found on host".into(),
                });
            }
            compute_leiden_cpu_rayon(graph, resolution, max_levels)
        }
        AnalyticsBackend::PluginGraphBlas => {
            if try_open_any(GRAPHBLAS_CANDIDATES).is_none() {
                return Err(Error::BackendNotAvailable {
                    backend: "plugin-graphblas".into(),
                    reason: "shared library libgraphblas not found on host".into(),
                });
            }
            compute_leiden_cpu_rayon(graph, resolution, max_levels)
        }
    }
}
