//! Idempotent registration of built-in CPU and optional physical GPU plugins into [`BackendRegistry`].

use std::sync::{Arc, OnceLock};

use tg_analytics_cpu::LocalCpuAnalyticsPlugin;
use tg_backend::{BackendInfo, BackendRegistry};
use tg_kernels_cpu::{CpuRoaringKernelPlugin, CpuSimdKernelPlugin};

static BUILTINS_READY: OnceLock<tg_core::Result<()>> = OnceLock::new();

/// Register built-in CPU plugins (and physical GPU plugins when compiled with `--features gpu`) once.
pub fn ensure_builtin_backends() -> tg_core::Result<()> {
    registration()
        .as_ref()
        .map_err(|err| {
            tg_core::Error::Internal(format!("builtin backend registration failed: {err}"))
        })
        .copied()
}

fn registration() -> &'static tg_core::Result<()> {
    BUILTINS_READY.get_or_init(|| {
        #[cfg(feature = "gpu")]
        let gpu = Some(tg_backend::registry::BuiltinGpu {
            analytics: Arc::new(tg_analytics_gpu::WgpuAnalyticsPlugin),
            kernel: Arc::new(tg_kernels_gpu::WgpuKernelPlugin),
            shard: Arc::new(tg_analytics_gpu::WgpuShardComputePlugin),
            cuda: Arc::new(tg_kernels_gpu::CudaKernelPlugin),
        });
        #[cfg(not(feature = "gpu"))]
        let gpu = None;
        tg_backend::registry::install_builtins(
            Arc::new(LocalCpuAnalyticsPlugin),
            Arc::new(CpuSimdKernelPlugin),
            Arc::new(CpuRoaringKernelPlugin),
            gpu,
        )
    })
}

/// Local shard fallback selected only after the worker resolves its device.
/// The distributed crate depends on the intersection contract, not its CPU type.
pub fn cpu_intersection() -> Box<dyn tg_backend::triangles::Intersection> {
    Box::new(tg_analytics_cpu::community::CpuIntersection)
}

/// Probe whether any physical GPU plugin (`cuda` or `wgpu`) is compiled in and available at runtime.
pub fn has_gpu_backend() -> bool {
    global_registry().has_gpu_available()
}

/// Probe whether dynamic NVIDIA CUDA PTX execution is compiled in and physically detected.
pub fn has_cuda_backend() -> bool {
    global_registry().is_backend_available("cuda")
}

/// Probe whether a physical cross-vendor `wgpu` adapter (excluding `WARP`/`llvmpipe`) is detected.
pub fn has_wgpu_backend() -> bool {
    global_registry().is_backend_available("wgpu")
}

/// Return the process registry, including built-ins even before the first graph is created.
pub fn global_registry() -> &'static BackendRegistry {
    // Infallible handle constructors can warm the table. Keep any failure
    // for the next checked entry point, including server and SDK startup.
    let _ = registration();
    tg_backend::global_registry()
}

/// Snapshot available and unavailable backends in stable name order.
pub fn list_backends() -> Vec<BackendInfo> {
    global_registry().list_backends()
}

/// Use the same initialized registry as the structured API.
pub fn list_backends_json() -> tg_core::Result<String> {
    ensure_builtin_backends()?;
    Ok(serde_json::to_string(&list_backends())?)
}
