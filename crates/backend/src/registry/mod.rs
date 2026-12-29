//! Open [`Engine`] selector, 4-level policy router (`call > use_engine > set_engine > TIDEGRAPH_ENGINE > Auto`),
//! cost model, and dynamic [`BackendRegistry`].

use std::cell::RefCell;
use std::sync::{Arc, OnceLock, RwLock};

use serde::{Deserialize, Serialize};
use tg_core::{Error, Result};
use tg_model::{BackendCache, BackingKind};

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

// Capability discovery and dispatch must agree even for third-party plugins
// returning blanket support for new operator variants.
fn kernel_support(plugin: &dyn KernelPlugin, op: KernelOp) -> Support {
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

mod registration;
mod validation;
pub use registration::{
    BackendPlugins, BackendRegistration, BackendRegistry, BuiltinGpu, RegistrySnapshot,
    install_builtins,
};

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

    /// A whole-column plugin cannot satisfy an ordered cursor. A native
    /// registration must match the graph even for a whole-column request.
    pub fn resolve_bfs(
        &self,
        engine: &Engine,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
        whole: bool,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::BfsKernel>, u64)> {
        self.snapshot().resolve_matching(
            engine,
            AnalyticsOp::Bfs,
            backing,
            entries,
            Some(cache),
            |plugin, implementations| {
                if let Some(k) = crate::bfs::bfs_kernel(implementations, backing) {
                    return Ok(Some(k));
                }
                if !whole
                    || implementations
                        .iter()
                        .any(|i| matches!(i, crate::Implementation::Bfs(_)))
                {
                    return Err("no ordered BFS kernel for this input");
                }
                plugin
                    .supports(AnalyticsOp::Bfs, backing)
                    .unsupported_reason()
                    .map_or(Ok(None), Err)
            },
        )
    }

    /// A device or cluster plugin may only supply its own complete column.
    /// It cannot be used to satisfy a bounded cursor request.
    pub fn resolve_wcc(
        &self,
        engine: &Engine,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
        layout: crate::wcc::Layout,
        whole: bool,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::wcc::Kernel>, u64)> {
        use crate::wcc::{Layout, kernel};
        self.snapshot().resolve_matching(
            engine,
            AnalyticsOp::Wcc,
            backing,
            entries,
            Some(cache),
            |plugin, implementations| {
                if let Some(k) = kernel(implementations, layout).or_else(|| {
                    (layout == Layout::Prefetch)
                        .then(|| kernel(implementations, Layout::Chunks))
                        .flatten()
                }) {
                    return Ok(Some(k));
                }
                if !whole
                    || implementations
                        .iter()
                        .any(|i| matches!(i, crate::Implementation::Wcc(_)))
                {
                    return Err("no bounded WCC kernel for the requested graph and state layout");
                }
                plugin
                    .supports(AnalyticsOp::Wcc, backing)
                    .unsupported_reason()
                    .map_or(Ok(None), Err)
            },
        )
    }

    /// Full vectors use the native CSC pull or the flat ordered disk kernel.
    /// Device and cluster plugins can own the complete execution instead.
    pub fn resolve_rank_column(
        &self,
        engine: &Engine,
        personalized: bool,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::PageRankKernel>, u64)> {
        use crate::{Implementation, PageRankEntry};
        let op = if personalized {
            AnalyticsOp::Ppr
        } else {
            AnalyticsOp::PageRank
        };
        self.snapshot().resolve_matching(
            engine,
            op,
            backing,
            entries,
            Some(cache),
            |plugin, implementations| {
                if let Some(reason) = plugin.supports(op, backing).unsupported_reason() {
                    return Err(reason);
                }
                let mut native = false;
                for implementation in implementations {
                    if let Implementation::PageRank(kernel) = implementation {
                        native = true;
                        if matches!(
                            (backing, kernel.entry),
                            (BackingKind::InMemory, PageRankEntry::Csc(_))
                                | (BackingKind::DiskScanned, PageRankEntry::Chunks(_))
                        ) {
                            return Ok(Some(*kernel));
                        }
                    }
                }
                if native {
                    Err("no full-column rank kernel for this input")
                } else {
                    Ok(None)
                }
            },
        )
    }

    /// Bind the exact operation and input before allocating any CPU workspace.
    /// A plugin without native entries for this operation owns its entire call.
    pub fn resolve_spectral(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        view: &tg_model::GraphView<'_>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::Implementation>)> {
        use crate::Implementation;
        let backing = view.backing_kind();
        self.resolve_column(
            engine,
            op,
            view,
            "missing spectral kernel for this input",
            |entry| {
                let layout = match (op, entry) {
                    (AnalyticsOp::EigenvectorCentrality, Implementation::Eigenvector(k)) => {
                        k.backing()
                    }
                    (AnalyticsOp::KatzCentrality, Implementation::Katz(k)) => k.backing(),
                    (AnalyticsOp::Hits, Implementation::Hits(k)) => k.backing(),
                    _ => return None,
                };
                Some((layout == backing, *entry))
            },
        )
    }

    pub fn resolve_traversal(
        &self,
        engine: &Engine,
        kind: crate::traversal::Kind,
        view: &tg_model::GraphView<'_>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::traversal::Kernel>)> {
        self.resolve_column(
            engine,
            kind.operation(),
            view,
            "missing requested traversal kernel",
            |entry| {
                if let crate::Implementation::Traversal(kernel) = entry
                    && kernel.kind().operation() == kind.operation()
                {
                    Some((kernel.kind() == kind, *kernel))
                } else {
                    None
                }
            },
        )
    }

    /// None means an unrelated entry. A matching operation with an incompatible
    /// layout or method may not silently delegate to the plugin's whole call.
    fn resolve_column<K>(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        view: &tg_model::GraphView<'_>,
        missing: &'static str,
        select: impl Fn(&crate::Implementation) -> Option<(bool, K)>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<K>)> {
        let backing = view.backing_kind();
        let (owner, entry, _) = self.snapshot().resolve_matching(
            engine,
            op,
            backing,
            view.num_edges(),
            Some(view.cache),
            |plugin, entries| {
                if let Some(reason) = plugin.supports(op, backing).unsupported_reason() {
                    return Err(reason);
                }
                let mut native = false;
                for (matches, kernel) in entries.iter().filter_map(&select) {
                    if matches {
                        return Ok(Some(kernel));
                    }
                    native = true;
                }
                if native { Err(missing) } else { Ok(None) }
            },
        )?;
        Ok((owner, entry))
    }

    pub fn resolve_pagerank_batches(
        &self,
        engine: &Engine,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
        storage: crate::PageRankStorage,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, crate::PageRankKernel, u64)> {
        self.resolve_implementation(
            engine,
            backing,
            entries,
            cache,
            AnalyticsOp::PageRank,
            |p| {
                crate::pagerank::pagerank_kernel(p, backing, storage)
                    .ok_or("no ordered PageRank kernel for this input and state layout")
            },
        )
    }

    pub(crate) fn resolve_implementation<K>(
        &self,
        engine: &Engine,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
        op: AnalyticsOp,
        lookup: impl Fn(&[crate::Implementation]) -> std::result::Result<K, &'static str>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, K, u64)> {
        self.snapshot()
            .resolve_matching(engine, op, backing, entries, Some(cache), |_, entries| {
                lookup(entries)
            })
    }

    pub fn resolve_sbm(
        &self,
        engine: &Engine,
        method: crate::SbmMethod,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, crate::SbmKernel, u64)> {
        self.resolve_implementation(
            engine,
            backing,
            entries,
            cache,
            AnalyticsOp::SbmFit,
            |plugin| crate::sbm::sbm_kernel(plugin, method, backing),
        )
    }

    /// Filter by the requested solver before applying hardware preferences.
    pub fn resolve_mst(
        &self,
        engine: &Engine,
        algorithm: crate::MstAlgorithm,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, crate::MstKernel, u64)> {
        self.resolve_implementation(
            engine,
            backing,
            entries,
            cache,
            AnalyticsOp::Mst,
            |plugin| {
                crate::mst::mst_kernel(plugin, algorithm, backing).ok_or(match algorithm {
                    crate::MstAlgorithm::Kruskal => "no Kruskal implementation for this input",
                    crate::MstAlgorithm::Boruvka => "no Boruvka implementation for this input",
                })
            },
        )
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
        shard_edges: usize,
    ) -> Result<Option<Arc<dyn ShardComputePlugin>>> {
        self.snapshot().resolve_shard_plugin(engine, shard_edges)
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

    fn resolve_matching<K>(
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
            Engine::GpuWgpu | Engine::Gpu => {
                let cuda = local("cuda", BackendTier::LocalGpu);
                if *engine == Engine::Gpu
                    && let Some(entry) = cuda
                {
                    let attempt = check(entry, "gpu");
                    if attempt.is_ok() || local("wgpu", BackendTier::LocalGpu).is_none() {
                        return attempt;
                    }
                }
                let wgpu = local("wgpu", BackendTier::LocalGpu).ok_or_else(|| {
                    Error::BackendNotAvailable {
                        backend: engine.as_str().into(),
                        reason: "wgpu analytics plugin is not registered".into(),
                    }
                })?;
                check(wgpu, engine.as_str())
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
                    for key in ["cuda", "wgpu"] {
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
                if let Some(cuda) = local_kernel("cuda", BackendTier::LocalGpu)
                    && kernel_support(cuda.as_ref(), op).is_supported()
                    && top_k <= cuda.max_top_k()
                    && cuda.check_available().is_ok()
                {
                    return Ok(Arc::clone(cuda));
                }
                if let Some(wgpu) = local_kernel("wgpu", BackendTier::LocalGpu) {
                    return check_explicit(wgpu, "gpu");
                }
                if let Some(cuda) = local_kernel("cuda", BackendTier::LocalGpu) {
                    return check_explicit(cuda, "gpu");
                }
                Err(Error::BackendNotAvailable {
                    backend: "gpu".into(),
                    reason: "no GPU kernel plugin is registered".into(),
                })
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
                    for gpu_key in ["cuda", "wgpu"] {
                        if let Some(gp) = local_kernel(gpu_key, BackendTier::LocalGpu)
                            && kernel_support(gp.as_ref(), op).is_supported()
                            && top_k <= gp.max_top_k()
                            && gp.check_available().is_ok()
                        {
                            return Ok(Arc::clone(gp));
                        }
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
                if let Some(cuda) = shard("cuda")
                    && cuda.check_available().is_ok()
                {
                    return Ok(Some(Arc::clone(cuda)));
                }
                check_one("wgpu", "gpu").map(Some)
            }
            Engine::Auto => {
                if shard_edges >= AUTO_GPU_MIN_EDGES {
                    for gpu_key in ["cuda", "wgpu"] {
                        if let Some(gp) = shard(gpu_key)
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

#[cfg(test)]
mod tests;
