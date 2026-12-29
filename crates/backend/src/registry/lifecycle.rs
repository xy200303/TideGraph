//! `Engine` selector, 4-level policy stack, introspection, and global `BackendRegistry` lifecycle.

use super::operator::kernel_support;
use super::registration::{BackendPlugins, BackendRegistration, BackendRegistry};
use crate::plugin::{AnalyticsOp, AnalyticsPlugin, BackendTier, KernelOp, KernelPlugin, Support};
use crate::shard::ShardComputePlugin;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::sync::{Arc, OnceLock, RwLock};
use tg_core::{Error, Result};
use tg_model::BackingKind;

/// Execution backend selector supporting built-in CPU/GPU tracks and arbitrary dynamically
/// registered plugins (such as `"graphscope"`, `"distributed"`, or user-supplied backends).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Engine {
    /// Cost-based local router between `LocalCpu` and `LocalGpu` (never auto-dispatches across network).
    #[default]
    Auto,
    /// Pure multi-core CPU execution (`cpu`).
    Cpu,
    /// Explicit CPU SIMD / flat prefix index track (`cpu_simd`).
    CpuSimd,
    /// Explicit CPU CRoaring compressed bitmap track (`cpu_roaring`).
    CpuRoaring,
    /// Explicit physical GPU group (`cuda` preferred over `wgpu`; fails fast without CPU fallback).
    Gpu,
    /// Explicit NVIDIA CUDA PTX execution (`cuda`).
    GpuCuda,
    /// Explicit cross-vendor physical `wgpu` execution (`wgpu`: Vulkan / DX12 / Metal).
    GpuWgpu,
    /// Dynamically registered named backend (e.g. `"graphscope"`, `"distributed"`).
    Named(Arc<str>),
}

impl Engine {
    /// Construct an [`Engine`] for a named plugin without checking registry presence yet.
    pub fn named(name: impl AsRef<str>) -> Self {
        let lower = name.as_ref().trim().to_ascii_lowercase();
        match lower.as_str() {
            "" | "auto" => Self::Auto,
            "cpu" => Self::Cpu,
            "cpu_simd" | "simd" => Self::CpuSimd,
            "cpu_roaring" | "roaring" => Self::CpuRoaring,
            "gpu" => Self::Gpu,
            "cuda" | "gpu_cuda" => Self::GpuCuda,
            "wgpu" | "gpu_wgpu" => Self::GpuWgpu,
            other => Self::Named(Arc::from(other)),
        }
    }

    /// Parse and validate an engine string against built-in selectors and currently registered plugins.
    pub fn parse_str(raw: &str) -> Result<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        match lower.as_str() {
            "" | "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cpu_simd" | "simd" => Ok(Self::CpuSimd),
            "cpu_roaring" | "roaring" => Ok(Self::CpuRoaring),
            "gpu" => Ok(Self::Gpu),
            "cuda" | "gpu_cuda" => Ok(Self::GpuCuda),
            "wgpu" | "gpu_wgpu" => Ok(Self::GpuWgpu),
            "distributed" | "graphscope" => Ok(Self::named(lower)),
            other => {
                if global_registry().has_named_backend(other) {
                    Ok(Self::Named(Arc::from(other)))
                } else {
                    let known = global_registry().known_engine_names().join(", ");
                    Err(Error::InvalidArgument(format!(
                        "unknown engine '{}'; registered engines: {}",
                        other, known
                    )))
                }
            }
        }
    }

    /// Canonical engine identifier string.
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::CpuSimd => "cpu_simd",
            Self::CpuRoaring => "cpu_roaring",
            Self::Gpu => "gpu",
            Self::GpuCuda => "cuda",
            Self::GpuWgpu => "wgpu",
            Self::Named(name) => name.as_ref(),
        }
    }

    /// True if this selector explicitly demands a physical GPU (`Gpu`, `GpuCuda`, `GpuWgpu`).
    #[inline]
    pub fn is_explicit_gpu(&self) -> bool {
        matches!(self, Self::Gpu | Self::GpuCuda | Self::GpuWgpu)
    }

    /// True if this selector explicitly locks local CPU execution.
    #[inline]
    pub fn is_explicit_cpu(&self) -> bool {
        matches!(self, Self::Cpu | Self::CpuSimd | Self::CpuRoaring)
    }
}

/// Public introspection snapshot of a registered backend plugin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendInfo {
    /// In-process installation ID. Zero identifies a placeholder.
    pub generation: u64,
    pub has_shard: bool,
    /// Registered backend name.
    pub name: String,
    /// Tier (`local_cpu`, `local_gpu`, `external_plugin`, `distributed`).
    pub tier: String,
    /// True if hardware/session probe succeeded right now.
    pub available: bool,
    /// Diagnostic detail when `available == false`.
    pub status_detail: Option<String>,
    /// Analytics operators supported (`InMemory`).
    pub analytics_ops: Vec<String>,
    /// Construction kernel operators supported.
    pub kernel_ops: Vec<String>,
}

/// Placeholder GPU capabilities used when `--features gpu` is not compiled in, ensuring CPU-only
/// algorithms report `BackendUnsupported` while GPU-capable algorithms report `BackendNotAvailable`.
pub(super) struct UncompiledGpuPlaceholder {
    pub(super) backend_name: &'static str,
}

impl AnalyticsPlugin for UncompiledGpuPlaceholder {
    fn name(&self) -> &str {
        self.backend_name
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalGpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        Err(
            "binary was built without Cargo feature `--features gpu`; refusing silent CPU fallback"
                .into(),
        )
    }

    fn supports(&self, op: AnalyticsOp, _backing: BackingKind) -> Support {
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
            _ => {
                Support::None("operator has no GPU shader kernel; use Engine::Auto or Engine::Cpu")
            }
        }
    }
}

impl KernelPlugin for UncompiledGpuPlaceholder {
    fn name(&self) -> &str {
        self.backend_name
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalGpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        Err(
            "binary was built without Cargo feature `--features gpu`; refusing silent CPU fallback"
                .into(),
        )
    }

    fn supports_kernel(&self, op: KernelOp) -> Support {
        if op == KernelOp::MapEdges {
            return Support::None("no native GPU edge refinement");
        }
        if self.backend_name == "cuda" && op == KernelOp::CustomEdgeKernel {
            return Support::None("no native CUDA custom edge kernel");
        }
        Support::Full
    }
}

/// Pre-registered placeholder for `"graphscope"` until Python `tidegraph.backends.register_graphscope(sess)`
/// attaches a live `graphscope.Session`.
pub(super) struct UnattachedGraphScopePlaceholder;

impl AnalyticsPlugin for UnattachedGraphScopePlaceholder {
    fn name(&self) -> &str {
        "graphscope"
    }

    fn tier(&self) -> BackendTier {
        BackendTier::Distributed
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        Err(
            "GraphScope session is not attached; call `tidegraph.backends.register_graphscope(sess)` in Python first"
                .into(),
        )
    }

    fn supports(&self, op: AnalyticsOp, _backing: BackingKind) -> Support {
        match op {
            AnalyticsOp::PageRank
            | AnalyticsOp::EigenvectorCentrality
            | AnalyticsOp::KatzCentrality
            | AnalyticsOp::Hits
            | AnalyticsOp::Bfs
            | AnalyticsOp::Sssp
            | AnalyticsOp::Wcc
            | AnalyticsOp::Triangles
            | AnalyticsOp::ClusteringCoefficient
            | AnalyticsOp::Louvain
            | AnalyticsOp::KCore => Support::Full,
            _ => {
                Support::None("operator is not exposed by the GraphScope analytical engine bridge")
            }
        }
    }
}

// Capability discovery and dispatch must agree even for third-party plugins

impl BackendRegistry {
    /// Enumerate and probe a consistent set of plugins outside the registry lock.
    pub fn list_backends(&self) -> Vec<BackendInfo> {
        let snapshot = self.snapshot();
        let mut out = Vec::with_capacity(snapshot.0.len());
        for (name, entry) in snapshot.0.iter() {
            let a_plugin = entry.plugins.analytics.as_ref();
            let k_plugin = entry.plugins.kernel.as_ref();
            let tier = entry.tier;
            let avail_res = entry.plugins.check_available();
            let (available, status_detail) = match avail_res {
                Ok(()) => (true, None),
                Err(reason) => (false, Some(reason)),
            };

            let mut analytics_ops = Vec::new();
            if let Some(ap) = a_plugin {
                for op in AnalyticsOp::ALL {
                    if ap.supports(op, BackingKind::InMemory).is_supported() {
                        analytics_ops.push(op.as_str().to_string());
                    }
                }
            }

            let mut kernel_ops = Vec::new();
            if let Some(kp) = k_plugin {
                for op in KernelOp::ALL {
                    if kernel_support(kp.as_ref(), op).is_supported() {
                        kernel_ops.push(op.as_str().to_string());
                    }
                }
            }

            out.push(BackendInfo {
                generation: entry.generation,
                has_shard: entry.plugins.shard.is_some(),
                name: name.clone(),
                tier: tier.as_str().to_string(),
                available,
                status_detail,
                analytics_ops,
                kernel_ops,
            });
        }
        out
    }

    /// True if any physical GPU plugin (`cuda` or `wgpu`) is compiled in and available at runtime.
    pub fn has_gpu_available(&self) -> bool {
        self.is_backend_available("cuda") || self.is_backend_available("wgpu")
    }

    /// True if a specific registered backend name passes `check_available()`.
    pub fn is_backend_available(&self, name: &str) -> bool {
        let snapshot = self.snapshot();
        snapshot
            .0
            .get(&name.trim().to_ascii_lowercase())
            .is_some_and(|entry| entry.plugins.check_available().is_ok())
    }
}

static REGISTRY: OnceLock<BackendRegistry> = OnceLock::new();

/// Access the process-wide registry. The runtime supplies the builtins.
pub fn global_registry() -> &'static BackendRegistry {
    REGISTRY.get_or_init(BackendRegistry::new)
}

pub fn register_analytics_plugin(plugin: Arc<dyn AnalyticsPlugin>) -> Result<BackendRegistration> {
    global_registry().register(BackendPlugins::analytics(plugin))
}

pub fn register_kernel_plugin(plugin: Arc<dyn KernelPlugin>) -> Result<BackendRegistration> {
    global_registry().register(BackendPlugins::kernel(plugin))
}

pub fn register_shard_plugin(plugin: Arc<dyn ShardComputePlugin>) -> Result<BackendRegistration> {
    global_registry().register(BackendPlugins {
        shard: Some(plugin),
        ..BackendPlugins::default()
    })
}

pub fn unregister_plugin(owner: &BackendRegistration) -> bool {
    global_registry().unregister(owner)
}

/// Return introspection metadata for all currently registered backends.
pub fn list_backends() -> Vec<BackendInfo> {
    global_registry().list_backends()
}

/// Serialize [`list_backends`] as pretty JSON for FFI and CLI diagnostics.
pub fn list_backends_json() -> Result<String> {
    Ok(serde_json::to_string(&list_backends())?)
}

// ============================================================================
// 4-LEVEL ENGINE POLICY STACK (`call > use_engine > set_engine > TIDEGRAPH_ENGINE > Auto`)
// ============================================================================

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

/// Validate and set the process-wide default [`Engine`] by name (`tg::set_engine_by_name`).
pub fn set_engine_by_name(name: &str) -> Result<()> {
    let parsed = Engine::parse_str(name)?;
    set_engine(parsed);
    Ok(())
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
    resolve_engine_with_source(call_override).map(|(engine, _)| engine)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineSource {
    Call,
    Scope,
    Global,
    Environment,
    Default,
}

pub fn resolve_engine_with_source(call_override: Option<Engine>) -> Result<(Engine, EngineSource)> {
    if let Some(eng) = call_override {
        return Ok((eng, EngineSource::Call));
    }

    let scoped = SCOPED_ENGINE_STACK.with(|stack| stack.borrow().last().cloned());
    if let Some(eng) = scoped {
        return Ok((eng, EngineSource::Scope));
    }

    if let Ok(guard) = GLOBAL_ENGINE.read()
        && let Some(ref eng) = *guard
    {
        return Ok((eng.clone(), EngineSource::Global));
    }

    if let Ok(env_val) = std::env::var("TIDEGRAPH_ENGINE") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return Engine::parse_str(trimmed).map(|eng| (eng, EngineSource::Environment));
        }
    }

    Ok((Engine::Auto, EngineSource::Default))
}
