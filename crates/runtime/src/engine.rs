//! Four-level `Engine` policy router (`single-call > use_engine > set_engine > TIDEGRAPH_ENGINE > Auto`)
//! and explicit-GPU fail-fast contract enforcement.

use std::cell::RefCell;
use std::sync::RwLock;

use tg_core::{Error, Result};
use tg_kernels::ComputeDevice;

use crate::rate_limiter::TokenBucketLimiter;

/// Unidirectional Arrow Flight distributed ring cluster handle (`connect_ring`).
#[derive(Clone)]
pub struct RingCluster {
    /// Ordered ring peer endpoints (`rank -> url`).
    pub peer_urls: Vec<String>,
    /// Zero-based rank of the current worker in `peer_urls`.
    pub local_rank: usize,
    /// Outbound/inbound NIC bandwidth cap in bytes/second (`max_net_bw_bps`).
    pub max_net_bw_bps: u64,
    pub(crate) rate_limiter: TokenBucketLimiter,
}

impl std::fmt::Debug for RingCluster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RingCluster")
            .field("peer_urls", &self.peer_urls)
            .field("local_rank", &self.local_rank)
            .field("max_net_bw_bps", &self.max_net_bw_bps)
            .finish()
    }
}

impl PartialEq for RingCluster {
    fn eq(&self, other: &Self) -> bool {
        self.peer_urls == other.peer_urls
            && self.local_rank == other.local_rank
            && self.max_net_bw_bps == other.max_net_bw_bps
    }
}
impl Eq for RingCluster {}

impl RingCluster {
    /// Validate and construct a rate-limited [`RingCluster`] specification.
    pub fn new(peer_urls: Vec<String>, local_rank: usize, max_net_bw_bps: u64) -> Result<Self> {
        if peer_urls.is_empty() || local_rank >= peer_urls.len() {
            return Err(Error::InvalidArgument(
                "connect_ring requires non-empty peer_urls and local_rank < peer_urls.len()".into(),
            ));
        }
        let bw = if max_net_bw_bps == 0 {
            150 * 1024 * 1024
        } else {
            max_net_bw_bps
        };
        Ok(Self {
            peer_urls,
            local_rank,
            max_net_bw_bps: bw,
            rate_limiter: TokenBucketLimiter::new(bw),
        })
    }
}

/// Execution backend policy controlling CPU, GPU (`CUDA` / `wgpu`), and Distributed Ring dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Engine {
    /// Smart cost-based router: small graphs run on multi-core CPU; large graphs auto-use physical GPU
    /// with transparent VRAM CSR caching; CPU-only algorithms seamlessly run on multi-core CPU.
    #[default]
    Auto,
    /// Strict 100% pure CPU execution (never initializes or touches any GPU driver or VRAM).
    Cpu,
    /// Explicit CPU SIMD / flat prefix index track.
    CpuSimd,
    /// Explicit CPU CRoaring compressed bitmap track.
    CpuRoaring,
    /// Strict physical GPU execution (`CUDA PTX > physical wgpu`).
    /// Never silently falls back to CPU or software rasterizers (`WARP`/`llvmpipe`).
    Gpu,
    /// Strict NVIDIA CUDA PTX execution (`cudarc`; refuses fallback to `wgpu` or `CPU`).
    GpuCuda,
    /// Strict cross-vendor physical `wgpu` execution (`Vulkan/DX12/Metal`; refuses fallback to `CPU`).
    GpuWgpu,
    /// Rate-limited unidirectional Arrow Flight ring across multiple workers.
    Ring(RingCluster),
}

impl Engine {
    /// Parse a case-insensitive engine string (`"auto"`, `"cpu"`, `"cpu_simd"`, `"cpu_roaring"`, `"gpu"`, `"cuda"`, `"wgpu"`).
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cpu_simd" | "simd" => Ok(Self::CpuSimd),
            "cpu_roaring" | "roaring" => Ok(Self::CpuRoaring),
            "gpu" => Ok(Self::Gpu),
            "cuda" | "gpu_cuda" => Ok(Self::GpuCuda),
            "wgpu" | "gpu_wgpu" => Ok(Self::GpuWgpu),
            other => Err(Error::InvalidArgument(format!(
                "unknown engine '{}'; expected one of: auto, cpu, cpu_simd, cpu_roaring, gpu, cuda, wgpu",
                other
            ))),
        }
    }

    /// Canonical display name for diagnostics.
    #[inline]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::CpuSimd => "cpu_simd",
            Self::CpuRoaring => "cpu_roaring",
            Self::Gpu => "gpu",
            Self::GpuCuda => "cuda",
            Self::GpuWgpu => "wgpu",
            Self::Ring(_) => "ring",
        }
    }

    /// True if this engine explicitly demands physical GPU execution (`Gpu`, `GpuCuda`, `GpuWgpu`).
    #[inline]
    pub fn is_explicit_gpu(&self) -> bool {
        matches!(self, Self::Gpu | Self::GpuCuda | Self::GpuWgpu)
    }

    /// True if this engine explicitly locks pure CPU execution.
    #[inline]
    pub fn is_explicit_cpu(&self) -> bool {
        matches!(self, Self::Cpu | Self::CpuSimd | Self::CpuRoaring)
    }

    /// Convert to low-level [`ComputeDevice`] for kernel invocation.
    #[inline]
    pub fn to_compute_device(&self) -> ComputeDevice {
        match self {
            Self::Auto => ComputeDevice::Auto,
            Self::Cpu | Self::CpuSimd => ComputeDevice::CpuSimd,
            Self::CpuRoaring => ComputeDevice::CpuRoaring,
            Self::Gpu => ComputeDevice::Gpu,
            Self::GpuCuda => ComputeDevice::GpuCuda,
            Self::GpuWgpu => ComputeDevice::GpuWgpu,
            Self::Ring(_) => ComputeDevice::Auto,
        }
    }
}

static GLOBAL_ENGINE: RwLock<Option<Engine>> = RwLock::new(None);

thread_local! {
    static SCOPED_ENGINE_STACK: RefCell<Vec<Engine>> = const { RefCell::new(Vec::new()) };
}

/// Set the process-wide default [`Engine`] (`tg::set_engine`).
pub fn set_engine(engine: Engine) {
    if let Ok(mut guard) = GLOBAL_ENGINE.write() {
        *guard = Some(engine);
    }
}

/// Clear any process-wide `set_engine` override so resolution returns to `TIDEGRAPH_ENGINE` / `Engine::Auto`.
pub fn reset_engine() {
    if let Ok(mut guard) = GLOBAL_ENGINE.write() {
        *guard = None;
    }
}

/// Query the currently active effective [`Engine`] on this thread.
pub fn current_engine() -> Result<Engine> {
    resolve_engine(None)
}

/// Execute closure `f` with `engine` active on the current thread (`with tg.use_engine(...)` equivalent).
pub fn with_engine<T, F>(engine: Engine, f: F) -> T
where
    F: FnOnce() -> T,
{
    struct PopGuard;
    impl Drop for PopGuard {
        fn drop(&mut self) {
            SCOPED_ENGINE_STACK.with(|stack| {
                stack.borrow_mut().pop();
            });
        }
    }

    SCOPED_ENGINE_STACK.with(|stack| {
        stack.borrow_mut().push(engine);
    });
    let _guard = PopGuard;
    f()
}

/// Push a thread-local scoped engine override (paired with [`pop_scoped_engine`] for Python context managers).
pub fn push_scoped_engine(engine: Engine) {
    SCOPED_ENGINE_STACK.with(|stack| {
        stack.borrow_mut().push(engine);
    });
}

/// Pop the innermost thread-local scoped engine override.
pub fn pop_scoped_engine() {
    SCOPED_ENGINE_STACK.with(|stack| {
        stack.borrow_mut().pop();
    });
}

/// Resolve the effective [`Engine`] following the 4-level priority hierarchy:
/// `call_override > thread-local use_engine > global set_engine > TIDEGRAPH_ENGINE env > Engine::Auto`.
pub fn resolve_engine(call_override: Option<Engine>) -> Result<Engine> {
    if let Some(eng) = call_override {
        return Ok(eng);
    }

    let scoped = SCOPED_ENGINE_STACK.with(|stack| stack.borrow().last().cloned());
    if let Some(eng) = scoped {
        return Ok(eng);
    }

    if let Ok(guard) = GLOBAL_ENGINE.read() {
        if let Some(ref eng) = *guard {
            return Ok(eng.clone());
        }
    }

    if let Ok(env_val) = std::env::var("TIDEGRAPH_ENGINE") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return Engine::parse_str(trimmed);
        }
    }

    Ok(Engine::Auto)
}

/// Convenience helper creating a rate-limited [`RingCluster`] (`tg::connect_ring`).
pub fn connect_ring(
    peer_urls: Vec<String>,
    local_rank: usize,
    max_net_bw_bps: u64,
) -> Result<RingCluster> {
    RingCluster::new(peer_urls, local_rank, max_net_bw_bps)
}
