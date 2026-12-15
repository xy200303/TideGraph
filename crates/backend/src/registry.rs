//! Open [`Engine`] selector, 4-level policy router (`call > use_engine > set_engine > TIDEGRAPH_ENGINE > Auto`),
//! cost model, and dynamic [`BackendRegistry`].

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, RwLock};

use serde::{Deserialize, Serialize};
use tg_core::{Error, Result};
use tg_model::BackingKind;

use crate::plugin::{AnalyticsOp, AnalyticsPlugin, BackendTier, KernelOp, KernelPlugin, Support};
use crate::shard::ShardComputePlugin;

/// Edge count threshold below which `Engine::Auto` keeps analytics on multi-core CPU.
pub const AUTO_GPU_MIN_EDGES: usize = 50_000;

/// Pair count threshold below which `Engine::Auto` keeps DOPH MinHash on multi-core CPU.
pub const AUTO_GPU_MIN_MINHASH_PAIRS: usize = 16_384;

/// Multiply-accumulate threshold below which `Engine::Auto` keeps Cosine KNN on multi-core CPU.
pub const AUTO_GPU_MIN_COSINE_OPS: usize = 1_000_000;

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

    /// Legacy alias for [`Engine::as_str`] returning a string slice.
    #[inline]
    pub fn label(&self) -> &str {
        self.as_str()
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
struct UncompiledGpuPlaceholder {
    backend_name: &'static str,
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

    fn supports_kernel(&self, _op: KernelOp) -> Support {
        Support::Full
    }
}

/// Pre-registered placeholder for `"graphscope"` until Python `tidegraph.backends.register_graphscope(sess)`
/// attaches a live `graphscope.Session`.
struct UnattachedGraphScopePlaceholder;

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

/// Dynamic thread-safe plugin registry storing all available analytics and kernel backends.
pub struct BackendRegistry {
    inner: RwLock<RegistryTables>,
}

struct RegistryTables {
    analytics: BTreeMap<String, Arc<dyn AnalyticsPlugin>>,
    kernels: BTreeMap<String, Arc<dyn KernelPlugin>>,
    shards: BTreeMap<String, Arc<dyn ShardComputePlugin>>,
}

impl Default for BackendRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl BackendRegistry {
    /// Construct a new [`BackendRegistry`] seeded with default uncompiled-GPU and unattached-GraphScope placeholders
    /// (real plugins overwrite placeholders as soon as they register).
    pub fn new() -> Self {
        let mut analytics: BTreeMap<String, Arc<dyn AnalyticsPlugin>> = BTreeMap::new();
        let mut kernels: BTreeMap<String, Arc<dyn KernelPlugin>> = BTreeMap::new();

        for gpu_name in ["wgpu", "cuda"] {
            let ph = Arc::new(UncompiledGpuPlaceholder {
                backend_name: gpu_name,
            });
            analytics.insert(gpu_name.to_string(), Arc::clone(&ph) as _);
            kernels.insert(gpu_name.to_string(), ph as _);
        }
        analytics.insert(
            "graphscope".to_string(),
            Arc::new(UnattachedGraphScopePlaceholder),
        );

        Self {
            inner: RwLock::new(RegistryTables {
                analytics,
                kernels,
                shards: BTreeMap::new(),
            }),
        }
    }

    /// Register or replace an [`AnalyticsPlugin`] under its `plugin.name()`.
    pub fn register_analytics(&self, plugin: Arc<dyn AnalyticsPlugin>) {
        let key = plugin.name().trim().to_ascii_lowercase();
        if let Ok(mut guard) = self.inner.write() {
            guard.analytics.insert(key, plugin);
        }
    }

    /// Register or replace a [`KernelPlugin`] under its `plugin.name()`.
    pub fn register_kernel(&self, plugin: Arc<dyn KernelPlugin>) {
        let key = plugin.name().trim().to_ascii_lowercase();
        if let Ok(mut guard) = self.inner.write() {
            guard.kernels.insert(key, plugin);
        }
    }

    /// Register or replace a worker-local GPU [`ShardComputePlugin`] under its `plugin.name()`.
    pub fn register_shard(&self, plugin: Arc<dyn ShardComputePlugin>) {
        let key = plugin.name().trim().to_ascii_lowercase();
        if let Ok(mut guard) = self.inner.write() {
            guard.shards.insert(key, plugin);
        }
    }

    /// Unregister any custom plugin matching `name` (restoring `"graphscope"` placeholder if removed).
    pub fn unregister(&self, name: &str) -> bool {
        let key = name.trim().to_ascii_lowercase();
        if let Ok(mut guard) = self.inner.write() {
            let removed_a = guard.analytics.remove(&key).is_some();
            let removed_k = guard.kernels.remove(&key).is_some();
            let removed_s = guard.shards.remove(&key).is_some();
            if key == "graphscope" {
                guard.analytics.insert(
                    "graphscope".to_string(),
                    Arc::new(UnattachedGraphScopePlaceholder),
                );
            }
            return removed_a || removed_k || removed_s;
        }
        false
    }

    /// True if `name` exists in either analytics or kernel tables.
    pub fn has_named_backend(&self, name: &str) -> bool {
        let key = name.trim().to_ascii_lowercase();
        self.inner
            .read()
            .map(|g| g.analytics.contains_key(&key) || g.kernels.contains_key(&key))
            .unwrap_or(false)
    }

    /// Return sorted list of valid engine names accepted by [`Engine::parse_str`].
    pub fn known_engine_names(&self) -> Vec<String> {
        let mut names = vec![
            "auto".to_string(),
            "cpu".to_string(),
            "cpu_simd".to_string(),
            "cpu_roaring".to_string(),
            "gpu".to_string(),
        ];
        if let Ok(guard) = self.inner.read() {
            for k in guard.analytics.keys().chain(guard.kernels.keys()) {
                if !names.contains(k) {
                    names.push(k.clone());
                }
            }
        }
        names.sort();
        names
    }

    /// Snapshot all registered plugins and their live availability and supported operators.
    pub fn list_backends(&self) -> Vec<BackendInfo> {
        let Ok(guard) = self.inner.read() else {
            return Vec::new();
        };
        let mut all_names: Vec<String> = guard
            .analytics
            .keys()
            .chain(guard.kernels.keys())
            .cloned()
            .collect();
        all_names.sort();
        all_names.dedup();

        let mut out = Vec::with_capacity(all_names.len());
        for name in all_names {
            let a_plugin = guard.analytics.get(&name);
            let k_plugin = guard.kernels.get(&name);

            let tier = a_plugin
                .map(|p| p.tier())
                .or_else(|| k_plugin.map(|p| p.tier()))
                .unwrap_or(BackendTier::ExternalPlugin);

            let avail_res = a_plugin
                .map(|p| p.check_available())
                .or_else(|| k_plugin.map(|p| p.check_available()))
                .unwrap_or(Ok(()));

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
                    if kp.supports_kernel(op).is_supported() {
                        kernel_ops.push(op.as_str().to_string());
                    }
                }
            }

            out.push(BackendInfo {
                name,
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
        let Ok(guard) = self.inner.read() else {
            return false;
        };
        if let Some(k) = guard.kernels.get(name) {
            return k.check_available().is_ok();
        }
        if let Some(a) = guard.analytics.get(name) {
            return a.check_available().is_ok();
        }
        false
    }

    /// Resolve an [`AnalyticsPlugin`] according to [`Engine`], capability matrix, and cost model.
    pub fn resolve_analytics(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        backing: BackingKind,
        num_edges: usize,
        has_device_cache: bool,
    ) -> Result<Arc<dyn AnalyticsPlugin>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| Error::Internal("poisoned BackendRegistry lock".into()))?;

        let check_explicit = |plugin: &Arc<dyn AnalyticsPlugin>,
                              requested_label: &str|
         -> Result<Arc<dyn AnalyticsPlugin>> {
            if let Some(reason) = plugin.supports(op, backing).unsupported_reason() {
                return Err(Error::BackendUnsupported {
                    backend: requested_label.to_string(),
                    algorithm: op.as_str().to_string(),
                    reason: reason.to_string(),
                });
            }
            if let Err(reason) = plugin.check_available() {
                return Err(Error::BackendNotAvailable {
                    backend: requested_label.to_string(),
                    reason,
                });
            }
            Ok(Arc::clone(plugin))
        };

        match engine {
            Engine::Cpu | Engine::CpuSimd | Engine::CpuRoaring => {
                let cpu = guard
                    .analytics
                    .get("cpu")
                    .ok_or_else(|| Error::BackendNotAvailable {
                        backend: engine.as_str().to_string(),
                        reason: "built-in 'cpu' analytics plugin is not registered".into(),
                    })?;
                check_explicit(cpu, engine.as_str())
            }
            Engine::GpuCuda => {
                let cuda =
                    guard
                        .analytics
                        .get("cuda")
                        .ok_or_else(|| Error::BackendNotAvailable {
                            backend: "cuda".into(),
                            reason: "cuda analytics plugin is not registered".into(),
                        })?;
                check_explicit(cuda, "cuda")
            }
            Engine::GpuWgpu => {
                let wgpu =
                    guard
                        .analytics
                        .get("wgpu")
                        .ok_or_else(|| Error::BackendNotAvailable {
                            backend: "wgpu".into(),
                            reason: "wgpu analytics plugin is not registered".into(),
                        })?;
                check_explicit(wgpu, "wgpu")
            }
            Engine::Gpu => {
                // Check capability first so CPU-only operators report BackendUnsupported on every machine.
                if let Some(wgpu) = guard.analytics.get("wgpu") {
                    if let Some(reason) = wgpu.supports(op, backing).unsupported_reason() {
                        return Err(Error::BackendUnsupported {
                            backend: "gpu".into(),
                            algorithm: op.as_str().to_string(),
                            reason: reason.to_string(),
                        });
                    }
                }
                if let Some(cuda) = guard.analytics.get("cuda") {
                    if cuda.supports(op, backing).is_supported() && cuda.check_available().is_ok() {
                        return Ok(Arc::clone(cuda));
                    }
                }
                if let Some(wgpu) = guard.analytics.get("wgpu") {
                    return check_explicit(wgpu, "gpu");
                }
                Err(Error::BackendNotAvailable {
                    backend: "gpu".into(),
                    reason: "no GPU analytics plugin is registered".into(),
                })
            }
            Engine::Named(name) => {
                let plugin = guard.analytics.get(name.as_ref()).ok_or_else(|| {
                    if guard.kernels.contains_key(name.as_ref()) {
                        Error::BackendUnsupported {
                            backend: name.to_string(),
                            algorithm: op.as_str().to_string(),
                            reason: format!(
                                "backend '{}' only provides similarity kernels, not graph analytics",
                                name
                            ),
                        }
                    } else {
                        Error::BackendNotAvailable {
                            backend: name.to_string(),
                            reason: format!("backend '{}' is not registered", name),
                        }
                    }
                })?;
                check_explicit(plugin, name.as_ref())
            }
            Engine::Auto => {
                // Auto ONLY routes between LocalCpu and LocalGpu; never triggers Distributed plugins.
                if backing == BackingKind::InMemory
                    && (has_device_cache || num_edges >= AUTO_GPU_MIN_EDGES)
                {
                    for gpu_key in ["cuda", "wgpu"] {
                        if let Some(gp) = guard.analytics.get(gpu_key) {
                            if gp.supports(op, backing).is_supported()
                                && gp.check_available().is_ok()
                            {
                                return Ok(Arc::clone(gp));
                            }
                        }
                    }
                }
                let cpu = guard
                    .analytics
                    .get("cpu")
                    .ok_or_else(|| Error::BackendNotAvailable {
                        backend: "cpu".into(),
                        reason: "built-in 'cpu' analytics plugin is not registered".into(),
                    })?;
                check_explicit(cpu, "cpu")
            }
        }
    }

    /// Resolve a [`KernelPlugin`] according to [`Engine`], [`KernelOp`], and tile cost model.
    pub fn resolve_kernel(
        &self,
        engine: &Engine,
        op: KernelOp,
        work_estimate: usize,
        top_k: usize,
    ) -> Result<Arc<dyn KernelPlugin>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| Error::Internal("poisoned BackendRegistry lock".into()))?;

        let check_explicit = |plugin: &Arc<dyn KernelPlugin>,
                              requested_label: &str|
         -> Result<Arc<dyn KernelPlugin>> {
            if let Some(reason) = plugin.supports_kernel(op).unsupported_reason() {
                return Err(Error::BackendUnsupported {
                    backend: requested_label.to_string(),
                    algorithm: op.as_str().to_string(),
                    reason: reason.to_string(),
                });
            }
            if top_k > plugin.max_top_k() {
                return Err(Error::BackendUnsupported {
                    backend: requested_label.to_string(),
                    algorithm: op.as_str().to_string(),
                    reason: format!(
                        "requested top_k={} exceeds {} register/shared-memory limit ({})",
                        top_k,
                        requested_label,
                        plugin.max_top_k()
                    ),
                });
            }
            if let Err(reason) = plugin.check_available() {
                return Err(Error::BackendNotAvailable {
                    backend: requested_label.to_string(),
                    reason,
                });
            }
            Ok(Arc::clone(plugin))
        };

        match engine {
            Engine::Cpu | Engine::CpuSimd => {
                let p =
                    guard
                        .kernels
                        .get("cpu_simd")
                        .ok_or_else(|| Error::BackendNotAvailable {
                            backend: engine.as_str().to_string(),
                            reason: "built-in 'cpu_simd' kernel plugin is not registered".into(),
                        })?;
                check_explicit(p, engine.as_str())
            }
            Engine::CpuRoaring => {
                let p =
                    guard
                        .kernels
                        .get("cpu_roaring")
                        .ok_or_else(|| Error::BackendNotAvailable {
                            backend: "cpu_roaring".into(),
                            reason: "built-in 'cpu_roaring' kernel plugin is not registered".into(),
                        })?;
                check_explicit(p, "cpu_roaring")
            }
            Engine::GpuCuda => {
                let p = guard
                    .kernels
                    .get("cuda")
                    .ok_or_else(|| Error::BackendNotAvailable {
                        backend: "cuda".into(),
                        reason: "cuda kernel plugin is not registered".into(),
                    })?;
                check_explicit(p, "cuda")
            }
            Engine::GpuWgpu => {
                let p = guard
                    .kernels
                    .get("wgpu")
                    .ok_or_else(|| Error::BackendNotAvailable {
                        backend: "wgpu".into(),
                        reason: "wgpu kernel plugin is not registered".into(),
                    })?;
                check_explicit(p, "wgpu")
            }
            Engine::Gpu => {
                if let Some(wgpu) = guard.kernels.get("wgpu") {
                    if let Some(reason) = wgpu.supports_kernel(op).unsupported_reason() {
                        return Err(Error::BackendUnsupported {
                            backend: "gpu".into(),
                            algorithm: op.as_str().to_string(),
                            reason: reason.to_string(),
                        });
                    }
                }
                if let Some(cuda) = guard.kernels.get("cuda") {
                    if cuda.supports_kernel(op).is_supported()
                        && top_k <= cuda.max_top_k()
                        && cuda.check_available().is_ok()
                    {
                        return Ok(Arc::clone(cuda));
                    }
                }
                if let Some(wgpu) = guard.kernels.get("wgpu") {
                    return check_explicit(wgpu, "gpu");
                }
                Err(Error::BackendNotAvailable {
                    backend: "gpu".into(),
                    reason: "no GPU kernel plugin is registered".into(),
                })
            }
            Engine::Named(name) => {
                let p = guard.kernels.get(name.as_ref()).ok_or_else(|| {
                    if guard.analytics.contains_key(name.as_ref()) {
                        Error::BackendUnsupported {
                            backend: name.to_string(),
                            algorithm: op.as_str().to_string(),
                            reason: format!(
                                "backend '{}' does not implement tiled similarity construction kernel '{}'",
                                name,
                                op.as_str()
                            ),
                        }
                    } else {
                        Error::BackendNotAvailable {
                            backend: name.to_string(),
                            reason: format!("backend '{}' is not registered", name),
                        }
                    }
                })?;
                check_explicit(p, name.as_ref())
            }
            Engine::Auto => {
                let min_work = match op {
                    KernelOp::Jaccard => usize::MAX,
                    KernelOp::MinHash | KernelOp::CustomEdgeKernel => AUTO_GPU_MIN_MINHASH_PAIRS,
                    KernelOp::CosineKnn => AUTO_GPU_MIN_COSINE_OPS,
                };
                if work_estimate >= min_work {
                    for gpu_key in ["cuda", "wgpu"] {
                        if let Some(gp) = guard.kernels.get(gpu_key) {
                            if gp.supports_kernel(op).is_supported()
                                && top_k <= gp.max_top_k()
                                && gp.check_available().is_ok()
                            {
                                return Ok(Arc::clone(gp));
                            }
                        }
                    }
                }
                let cpu =
                    guard
                        .kernels
                        .get("cpu_simd")
                        .ok_or_else(|| Error::BackendNotAvailable {
                            backend: "cpu_simd".into(),
                            reason: "built-in 'cpu_simd' kernel plugin is not registered".into(),
                        })?;
                check_explicit(cpu, "cpu_simd")
            }
        }
    }

    /// Resolve a worker-local [`ShardComputePlugin`] for `1/P`-partitioned distributed analytics:
    /// - `Ok(None)` selects local multi-core Rayon CPU shard execution.
    /// - `Ok(Some(plugin))` selects physical GPU VRAM-resident shard execution.
    /// - Explicit GPU requests (`Gpu`, `GpuWgpu`, `GpuCuda`) fail fast with `BackendNotAvailable`
    ///   when uncompiled or without physical GPU hardware (never silently degrading to CPU).
    pub fn resolve_shard_plugin(
        &self,
        engine: &Engine,
        shard_edges: usize,
    ) -> Result<Option<Arc<dyn ShardComputePlugin>>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| Error::Internal("poisoned BackendRegistry lock".into()))?;

        let check_one = |key: &str, reported: &str| -> Result<Arc<dyn ShardComputePlugin>> {
            let p = guard
                .shards
                .get(key)
                .ok_or_else(|| Error::BackendNotAvailable {
                    backend: reported.to_string(),
                    reason: "binary was built without Cargo feature `--features gpu`; refusing silent CPU fallback"
                        .into(),
                })?;
            if let Err(reason) = p.check_available() {
                return Err(Error::BackendNotAvailable {
                    backend: reported.to_string(),
                    reason,
                });
            }
            Ok(Arc::clone(p))
        };

        match engine {
            Engine::Cpu | Engine::CpuSimd | Engine::CpuRoaring => Ok(None),
            Engine::GpuCuda => check_one("cuda", "cuda").map(Some),
            Engine::GpuWgpu => check_one("wgpu", "wgpu").map(Some),
            Engine::Gpu => {
                if let Some(cuda) = guard.shards.get("cuda")
                    && cuda.check_available().is_ok()
                {
                    return Ok(Some(Arc::clone(cuda)));
                }
                check_one("wgpu", "gpu").map(Some)
            }
            Engine::Auto => {
                if shard_edges >= AUTO_GPU_MIN_EDGES {
                    for gpu_key in ["cuda", "wgpu"] {
                        if let Some(gp) = guard.shards.get(gpu_key)
                            && gp.check_available().is_ok()
                        {
                            return Ok(Some(Arc::clone(gp)));
                        }
                    }
                }
                Ok(None)
            }
            Engine::Named(name) => check_one(name.as_ref(), name.as_ref()).map(Some),
        }
    }
}

static REGISTRY: OnceLock<BackendRegistry> = OnceLock::new();
static INIT_HOOK: OnceLock<fn()> = OnceLock::new();

/// Install an idempotent one-time builtin registration hook (called by `tg-runtime` on startup).
pub fn set_builtin_initializer(init_fn: fn()) {
    let _ = INIT_HOOK.set(init_fn);
}

/// Access the process-wide [`BackendRegistry`].
pub fn global_registry() -> &'static BackendRegistry {
    let reg = REGISTRY.get_or_init(BackendRegistry::new);
    if let Some(hook) = INIT_HOOK.get() {
        hook();
    }
    reg
}

/// Register a custom or built-in [`AnalyticsPlugin`] in the global [`BackendRegistry`].
pub fn register_analytics_plugin(plugin: Arc<dyn AnalyticsPlugin>) {
    REGISTRY
        .get_or_init(BackendRegistry::new)
        .register_analytics(plugin);
}

/// Register a custom or built-in [`KernelPlugin`] in the global [`BackendRegistry`].
pub fn register_kernel_plugin(plugin: Arc<dyn KernelPlugin>) {
    REGISTRY
        .get_or_init(BackendRegistry::new)
        .register_kernel(plugin);
}

/// Register a worker-local physical GPU [`ShardComputePlugin`] in the global [`BackendRegistry`].
pub fn register_shard_plugin(plugin: Arc<dyn ShardComputePlugin>) {
    REGISTRY
        .get_or_init(BackendRegistry::new)
        .register_shard(plugin);
}

/// Unregister a dynamically mounted plugin by name.
pub fn unregister_plugin(name: &str) -> bool {
    global_registry().unregister(name)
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
