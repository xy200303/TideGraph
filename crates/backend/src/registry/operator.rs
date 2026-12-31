//! Cost-based `Auto` routing thresholds and plugin resolution across CPU, GPU, and Distributed tiers.

use super::{BackendRegistry, Engine, RegistrySnapshot, registration};
use crate::plugin::{AnalyticsOp, AnalyticsPlugin, BackendTier, KernelOp, KernelPlugin, Support};
use crate::shard::ShardComputePlugin;
use std::sync::Arc;
use tg_core::{Error, Result};
use tg_model::{BackendCache, BackingKind};

/// Edge count threshold below which `Engine::Auto` keeps analytics on multi-core CPU.
pub const AUTO_GPU_MIN_EDGES: usize = 50_000;

/// Pair count threshold below which `Engine::Auto` keeps DOPH MinHash on multi-core CPU.
pub const AUTO_GPU_MIN_MINHASH_PAIRS: usize = 16_384;

/// Multiply-accumulate threshold below which `Engine::Auto` keeps Cosine KNN on multi-core CPU.
pub const AUTO_GPU_MIN_COSINE_OPS: usize = 1_000_000;

// returning blanket support for new operator variants.
pub(super) fn kernel_support(plugin: &dyn KernelPlugin, op: KernelOp) -> Support {
    let support = plugin.supports_kernel(op);
    if op == KernelOp::StreamEdgeKernel
        && support.is_supported()
        && plugin.rule_stream_entry().is_none()
    {
        return Support::None("no bounded edge rule entry");
    }
    if op == KernelOp::StreamRuleBlocks
        && support.is_supported()
        && plugin.rule_block_entry().is_none()
    {
        return Support::None("no paged rule implementation");
    }
    if op == KernelOp::MapEdges && support.is_supported() && plugin.map_edges_entry().is_none() {
        return Support::None("no resident edge refinement entry");
    }
    support
}

impl BackendRegistry {
    /// Resolve an [`AnalyticsPlugin`] according to [`Engine`], capability matrix, and cost model.
    pub fn resolve_analytics(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        backing: BackingKind,
        num_edges: usize,
        cache: Option<&BackendCache>,
    ) -> Result<Arc<dyn AnalyticsPlugin>> {
        self.snapshot()
            .resolve_analytics(engine, op, backing, num_edges, cache)
    }

    pub fn resolve_kernel(
        &self,
        engine: &Engine,
        op: KernelOp,
        work_estimate: usize,
        top_k: usize,
    ) -> Result<Arc<dyn KernelPlugin>> {
        self.snapshot()
            .resolve_kernel(engine, op, work_estimate, top_k)
    }
    pub fn resolve_shard_plugin(
        &self,
        engine: &Engine,
        op: crate::ShardOp,
        shard_edges: usize,
    ) -> Result<Option<Arc<dyn ShardComputePlugin>>> {
        self.snapshot()
            .resolve_shard_plugin(engine, op, shard_edges)
    }
}

/// Retain the plugin for the lifetime of its entry point, even on replacement.
pub struct RuleBinding {
    pub owner: Arc<dyn KernelPlugin>,
    pub attrs: Option<crate::EdgeAttrsEntry>,
}

impl RegistrySnapshot {
    /// Resolve scoring and optional output projection against one generation.
    /// Only Auto may choose a different owner for a missing capability.
    pub fn resolve_rule_kernel(
        &self,
        engine: &Engine,
        work: usize,
        top_k: usize,
        attributes: bool,
    ) -> Result<RuleBinding> {
        let op = KernelOp::CustomEdgeKernel;
        let mut owner = self.resolve_kernel(engine, op, work, top_k)?;
        if !attributes {
            return Ok(RuleBinding { owner, attrs: None });
        }
        let mut attrs = owner.edge_attrs_entry();
        if attrs.is_none() && *engine == Engine::Auto {
            owner = self.resolve_kernel(&Engine::Cpu, op, work, top_k)?;
            attrs = owner.edge_attrs_entry();
        }
        if attrs.is_none() {
            return Err(crate::unsupported_kernel_op(
                owner.name(),
                op,
                "missing computed edge attribute kernel",
            ));
        }
        Ok(RuleBinding { owner, attrs })
    }

    /// Resolve an [`AnalyticsPlugin`] according to [`Engine`], capability matrix, and cost model.
    pub fn resolve_analytics(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        backing: BackingKind,
        num_edges: usize,
        cache: Option<&BackendCache>,
    ) -> Result<Arc<dyn AnalyticsPlugin>> {
        self.resolve_matching(engine, op, backing, num_edges, cache, |plugin, _| {
            plugin
                .supports(op, backing)
                .unsupported_reason()
                .map_or(Ok(()), Err)
        })
        .map(|(owner, _, _)| owner)
    }

    pub(super) fn resolve_matching<K>(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        backing: BackingKind,
        num_edges: usize,
        cache: Option<&BackendCache>,
        lookup: impl Fn(
            &dyn AnalyticsPlugin,
            &[crate::Implementation],
        ) -> std::result::Result<K, &'static str>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, K, u64)> {
        let snapshot = self;
        let local = |name: &str, tier: BackendTier| {
            snapshot
                .0
                .get(name)
                .filter(|entry| entry.tier == tier && entry.plugins.analytics.is_some())
        };
        let check = |entry: &registration::Entry,
                     label: &str|
         -> Result<(Arc<dyn AnalyticsPlugin>, K, u64)> {
            let unsupported = |reason: &str| Error::BackendUnsupported {
                backend: label.into(),
                algorithm: op.as_str().into(),
                reason: reason.into(),
            };
            let plugin = entry
                .plugins
                .analytics
                .as_ref()
                .ok_or_else(|| unsupported("no analytics interface"))?;
            let kernel = lookup(plugin.as_ref(), &entry.implementations).map_err(unsupported)?;
            plugin
                .check_available()
                .map_err(|reason| Error::BackendNotAvailable {
                    backend: label.into(),
                    reason,
                })?;
            Ok((plugin.clone(), kernel, entry.generation))
        };
        let cpu = |label: &str| {
            let entry =
                local("cpu", BackendTier::LocalCpu).ok_or_else(|| Error::BackendNotAvailable {
                    backend: label.into(),
                    reason: "built-in CPU analytics plugin is not registered".into(),
                })?;
            check(entry, label)
        };
        match engine {
            Engine::Cpu | Engine::CpuSimd | Engine::CpuRoaring => cpu(engine.as_str()),
            Engine::GpuCuda => {
                let cuda = local("cuda", BackendTier::LocalGpu).ok_or_else(|| {
                    Error::BackendUnsupported {
                        backend: "cuda".into(),
                        algorithm: op.as_str().into(),
                        reason: "no native CUDA analytics implementation is registered".into(),
                    }
                })?;
                check(cuda, "cuda")
            }
            Engine::GpuWgpu => {
                let wgpu = local("wgpu", BackendTier::LocalGpu).ok_or_else(|| {
                    Error::BackendNotAvailable {
                        backend: "wgpu".into(),
                        reason: "wgpu analytics plugin is not registered".into(),
                    }
                })?;
                check(wgpu, "wgpu")
            }
            Engine::Gpu => {
                let mut failure = None;
                for key in self.gpu_candidates() {
                    if let Some(entry) = local(key, BackendTier::LocalGpu) {
                        match check(entry, "gpu") {
                            Ok(bound) => return Ok(bound),
                            Err(err) => failure = Some(err),
                        }
                    }
                }
                Err(failure.unwrap_or_else(|| Error::BackendNotAvailable {
                    backend: "gpu".into(),
                    reason: "no GPU analytics plugin is registered".into(),
                }))
            }
            Engine::Named(name) => {
                let entry =
                    snapshot
                        .0
                        .get(name.as_ref())
                        .ok_or_else(|| Error::BackendNotAvailable {
                            backend: name.to_string(),
                            reason: format!("backend '{name}' is not registered"),
                        })?;
                check(entry, name)
            }
            Engine::Auto => {
                if backing == BackingKind::InMemory {
                    for key in self.gpu_candidates() {
                        if let Some(entry) = local(key, BackendTier::LocalGpu)
                            && let Some(plugin) = entry.plugins.analytics.as_ref()
                            && (num_edges >= AUTO_GPU_MIN_EDGES
                                || cache.is_some_and(|c| plugin.has_cached_input(op, c)))
                            && let Ok(bound) = check(entry, key)
                        {
                            return Ok(bound);
                        }
                    }
                }
                for key in self.extensions(BackendTier::LocalCpu) {
                    if let Some(entry) = local(key, BackendTier::LocalCpu)
                        && let Ok(bound) = check(entry, key)
                    {
                        return Ok(bound);
                    }
                }
                cpu("cpu")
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
        let local_kernel = |name: &str, tier: BackendTier| {
            self.0
                .get(name)
                .filter(|entry| entry.tier == tier)
                .and_then(|entry| entry.plugins.kernel.as_ref())
        };

        let check_explicit = |plugin: &Arc<dyn KernelPlugin>,
                              requested_label: &str|
         -> Result<Arc<dyn KernelPlugin>> {
            if let Some(reason) = kernel_support(plugin.as_ref(), op).unsupported_reason() {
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
                let p = local_kernel("cpu_simd", BackendTier::LocalCpu).ok_or_else(|| {
                    Error::BackendNotAvailable {
                        backend: engine.as_str().to_string(),
                        reason: "built-in 'cpu_simd' kernel plugin is not registered".into(),
                    }
                })?;
                check_explicit(p, engine.as_str())
            }
            Engine::CpuRoaring => {
                let p = local_kernel("cpu_roaring", BackendTier::LocalCpu).ok_or_else(|| {
                    Error::BackendNotAvailable {
                        backend: "cpu_roaring".into(),
                        reason: "built-in 'cpu_roaring' kernel plugin is not registered".into(),
                    }
                })?;
                check_explicit(p, "cpu_roaring")
            }
            Engine::GpuCuda => {
                let p = local_kernel("cuda", BackendTier::LocalGpu).ok_or_else(|| {
                    Error::BackendNotAvailable {
                        backend: "cuda".into(),
                        reason: "cuda kernel plugin is not registered".into(),
                    }
                })?;
                check_explicit(p, "cuda")
            }
            Engine::GpuWgpu => {
                let p = local_kernel("wgpu", BackendTier::LocalGpu).ok_or_else(|| {
                    Error::BackendNotAvailable {
                        backend: "wgpu".into(),
                        reason: "wgpu kernel plugin is not registered".into(),
                    }
                })?;
                check_explicit(p, "wgpu")
            }
            Engine::Gpu => {
                let mut failure = None;
                for key in self.gpu_candidates() {
                    if let Some(plugin) = local_kernel(key, BackendTier::LocalGpu) {
                        match check_explicit(plugin, "gpu") {
                            Ok(bound) => return Ok(bound),
                            Err(err) => failure = Some(err),
                        }
                    }
                }
                Err(failure.unwrap_or_else(|| Error::BackendNotAvailable {
                    backend: "gpu".into(),
                    reason: "no GPU kernel plugin is registered".into(),
                }))
            }
            Engine::Named(name) => {
                let p = self.0.get(name.as_ref()).and_then(|entry|entry.plugins.kernel.as_ref()).ok_or_else(|| {
                    if self.0.contains_key(name.as_ref()) {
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
                    KernelOp::Jaccard | KernelOp::MapEdges => usize::MAX,
                    KernelOp::MinHash
                    | KernelOp::CustomEdgeKernel
                    | KernelOp::StreamEdgeKernel
                    | KernelOp::StreamRuleBlocks => AUTO_GPU_MIN_MINHASH_PAIRS,
                    KernelOp::CosineKnn => AUTO_GPU_MIN_COSINE_OPS,
                };
                if work_estimate >= min_work {
                    for gpu_key in self.gpu_candidates() {
                        if let Some(gp) = local_kernel(gpu_key, BackendTier::LocalGpu)
                            && kernel_support(gp.as_ref(), op).is_supported()
                            && top_k <= gp.max_top_k()
                            && gp.check_available().is_ok()
                        {
                            return Ok(Arc::clone(gp));
                        }
                    }
                }
                for key in self.extensions(BackendTier::LocalCpu) {
                    if let Some(plugin) = local_kernel(key, BackendTier::LocalCpu)
                        && let Ok(bound) = check_explicit(plugin, key)
                    {
                        return Ok(bound);
                    }
                }
                let cpu = local_kernel("cpu_simd", BackendTier::LocalCpu).ok_or_else(|| {
                    Error::BackendNotAvailable {
                        backend: "cpu_simd".into(),
                        reason: "built-in 'cpu_simd' kernel plugin is not registered".into(),
                    }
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
        op: crate::ShardOp,
        shard_edges: usize,
    ) -> Result<Option<Arc<dyn ShardComputePlugin>>> {
        let shard = |name: &str| {
            self.0
                .get(name)
                .and_then(|entry| entry.plugins.shard.as_ref())
        };
        let check_one = |key: &str, reported: &str| -> Result<Arc<dyn ShardComputePlugin>> {
            let p = shard(key).ok_or_else(|| Error::BackendNotAvailable {
                backend: reported.to_string(),
                reason: format!("no native {key} worker kernel is registered"),
            })?;
            if !p.kernels().supports(op) {
                return Err(Error::BackendUnsupported {
                    backend: reported.to_string(),
                    algorithm: format!("{op:?}"),
                    reason: "missing worker kernels or input uploader".into(),
                });
            }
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
            Engine::Gpu | Engine::Auto => {
                if *engine == Engine::Auto && shard_edges < AUTO_GPU_MIN_EDGES {
                    return Ok(None);
                }
                let mut failure = None;
                for key in self.gpu_candidates() {
                    if shard(key).is_some() {
                        match check_one(key, "gpu") {
                            Ok(plugin) => return Ok(Some(plugin)),
                            Err(err) => failure = Some(err),
                        }
                    }
                }
                if *engine == Engine::Auto {
                    return Ok(None);
                }
                Err(failure.unwrap_or_else(|| Error::BackendNotAvailable {
                    backend: "gpu".into(),
                    reason: "no GPU worker kernel is registered".into(),
                }))
            }
            Engine::Named(name) => check_one(name.as_ref(), name.as_ref()).map(Some),
        }
    }
}
