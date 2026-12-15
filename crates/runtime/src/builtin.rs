//! Idempotent registration of built-in CPU and optional physical GPU plugins into [`BackendRegistry`].

use std::sync::{Arc, OnceLock};

use tg_analytics_cpu::LocalCpuAnalyticsPlugin;
#[cfg(feature = "gpu")]
use tg_backend::register_shard_plugin;
use tg_backend::{
    global_registry, register_analytics_plugin, register_kernel_plugin, set_builtin_initializer,
};
use tg_kernels_cpu::{CpuRoaringKernelPlugin, CpuSimdKernelPlugin};

static BUILTINS_READY: OnceLock<()> = OnceLock::new();

/// Register built-in CPU plugins (and physical GPU plugins when compiled with `--features gpu`) once.
pub fn ensure_builtin_backends() {
    BUILTINS_READY.get_or_init(|| {
        register_analytics_plugin(Arc::new(LocalCpuAnalyticsPlugin));
        register_kernel_plugin(Arc::new(CpuSimdKernelPlugin));
        register_kernel_plugin(Arc::new(CpuRoaringKernelPlugin));

        #[cfg(feature = "gpu")]
        {
            register_analytics_plugin(Arc::new(tg_analytics_gpu::WgpuAnalyticsPlugin));
            register_analytics_plugin(Arc::new(tg_analytics_gpu::CudaAnalyticsPlugin));
            register_kernel_plugin(Arc::new(tg_kernels_gpu::WgpuKernelPlugin));
            register_kernel_plugin(Arc::new(tg_kernels_gpu::CudaKernelPlugin));
            register_shard_plugin(Arc::new(tg_analytics_gpu::WgpuShardComputePlugin));
            register_shard_plugin(Arc::new(tg_analytics_gpu::CudaShardComputePlugin));
        }

        set_builtin_initializer(ensure_builtin_backends);
    });
}

/// Probe whether any physical GPU plugin (`cuda` or `wgpu`) is compiled in and available at runtime.
pub fn has_gpu_backend() -> bool {
    ensure_builtin_backends();
    global_registry().has_gpu_available()
}

/// Probe whether dynamic NVIDIA CUDA PTX execution is compiled in and physically detected.
pub fn has_cuda_backend() -> bool {
    ensure_builtin_backends();
    global_registry().is_backend_available("cuda")
}

/// Probe whether a physical cross-vendor `wgpu` adapter (excluding `WARP`/`llvmpipe`) is detected.
pub fn has_wgpu_backend() -> bool {
    ensure_builtin_backends();
    global_registry().is_backend_available("wgpu")
}
