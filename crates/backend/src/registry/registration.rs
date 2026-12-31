//! Publish related capabilities together. Readers share one immutable table.
//! The writer guard protects publication only, never plugin code or destruction.

use super::{
    AnalyticsPlugin, BackendTier, Engine, KernelPlugin, ShardComputePlugin,
    UnattachedGraphScopePlaceholder, UncompiledGpuPlaceholder,
};
use crate::Implementation;
use std::{
    collections::BTreeMap,
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};
use tg_core::{Error, Result};

/// A registration is a complete set. Omitted interfaces disappear on replacement.
#[derive(Default, Clone)]
pub struct BackendPlugins {
    pub analytics: Option<Arc<dyn AnalyticsPlugin>>,
    pub kernel: Option<Arc<dyn KernelPlugin>>,
    pub shard: Option<Arc<dyn ShardComputePlugin>>,
}

impl BackendPlugins {
    pub fn analytics(plugin: Arc<dyn AnalyticsPlugin>) -> Self {
        Self {
            analytics: Some(plugin),
            ..Self::default()
        }
    }

    pub fn kernel(plugin: Arc<dyn KernelPlugin>) -> Self {
        Self {
            kernel: Some(plugin),
            ..Self::default()
        }
    }

    /// Report a group as ready only if every installed interface is available.
    /// Each route still checks the specific interface it uses.
    pub(super) fn check_available(&self) -> std::result::Result<(), String> {
        if let Some(plugin) = &self.analytics {
            plugin.check_available()?;
        }
        if let Some(plugin) = &self.kernel {
            plugin.check_available()?;
        }
        if let Some(plugin) = &self.shard {
            plugin.check_available()?;
        }
        Ok(())
    }

    fn identity(&self) -> Result<(String, BackendTier)> {
        let mut identity = None;
        let mut check = |name: &str, tier: BackendTier| -> Result<()> {
            let key = name.trim().to_ascii_lowercase();
            if key.is_empty()
                || key.chars().any(char::is_control)
                || !matches!(Engine::named(&key), Engine::Named(_))
                || key.starts_with("tg.")
            {
                return Err(Error::InvalidArgument(format!(
                    "invalid or reserved backend name '{name}'"
                )));
            }
            if let Some((ref previous, old_tier)) = identity {
                if previous != &key || old_tier != tier {
                    return Err(Error::InvalidArgument(format!(
                        "inconsistent backend identity: {previous} ({old_tier:?}) and {key} ({tier:?})"
                    )));
                }
            } else {
                identity = Some((key, tier));
            }
            Ok(())
        };
        if let Some(p) = &self.analytics {
            check(p.name(), p.tier())?;
        }
        if let Some(p) = &self.kernel {
            check(p.name(), p.tier())?;
        }
        if let Some(p) = &self.shard {
            check(p.name(), BackendTier::LocalGpu)?;
        }
        identity.ok_or_else(|| Error::InvalidArgument("empty backend registration".into()))
    }
}

/// A process-local ownership token. It intentionally holds no plugin reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendRegistration {
    name: String,
    generation: u64,
}

impl BackendRegistration {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

// A placeholder is generation zero. Builtins are fixed for a process lifetime.
// Sharing this sequence across registries prevents accidental cross-registry removal.
static NEXT: AtomicU64 = AtomicU64::new(2);

pub(super) fn allocate_generation(counter: &AtomicU64) -> Result<u64> {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current
            .checked_add(1)
            .ok_or_else(|| Error::Internal("backend generations exhausted".into()))?;
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(current),
            Err(observed) => current = observed,
        }
    }
}

#[derive(Clone)]
pub(super) struct Entry {
    pub(super) generation: u64,
    pub(super) tier: BackendTier,
    pub(super) auto: bool,
    pub(super) plugins: BackendPlugins,
    pub(super) implementations: Arc<[Implementation]>,
}

impl Entry {
    fn new(plugins: BackendPlugins, tier: BackendTier, generation: u64) -> Self {
        let implementations = plugins
            .analytics
            .as_ref()
            .map_or_else(Arc::default, |p| Arc::from(p.implementations()));
        Self {
            tier,
            auto: false,
            plugins,
            implementations,
            generation,
        }
    }

    fn graphscope() -> Self {
        Self::new(
            BackendPlugins::analytics(Arc::new(UnattachedGraphScopePlaceholder)),
            BackendTier::Distributed,
            0,
        )
    }
}

/// One binding attempt can consult construction, analytics and shard capabilities
/// without mixing generations. Retain only the selected owners after binding.
#[derive(Clone)]
pub struct RegistrySnapshot(pub(super) Arc<BTreeMap<String, Entry>>);

impl RegistrySnapshot {
    /// Opt-in local extensions use stable name order. Built-in GPU engines
    /// retain their priority. The built-in CPU remains the final default.
    pub(super) fn extensions(&self, tier: BackendTier) -> impl Iterator<Item = &str> {
        self.0.iter().filter_map(move |(name, entry)| {
            (entry.auto && entry.tier == tier).then_some(name.as_str())
        })
    }

    pub(super) fn gpu_candidates(&self) -> impl Iterator<Item = &str> {
        ["cuda", "wgpu"]
            .into_iter()
            .chain(self.extensions(BackendTier::LocalGpu))
    }

    /// Static descriptors for joint import planning. No device discovery or
    /// plugin callbacks. The slice belongs to this immutable registration.
    pub fn cpu_implementations(&self) -> Result<&[Implementation]> {
        self.0
            .get("cpu")
            .filter(|entry| entry.tier == BackendTier::LocalCpu)
            .map(|entry| entry.implementations.as_ref())
            .ok_or_else(|| Error::BackendNotAvailable {
                backend: "cpu".into(),
                reason: "CPU plugin not registered".into(),
            })
    }

    pub fn generation(&self, name: &str) -> Option<u64> {
        self.0
            .get(&name.trim().to_ascii_lowercase())
            .map(|entry| entry.generation)
    }
    pub fn distributed_builder(
        &self,
        name: &str,
    ) -> Result<Option<Arc<dyn crate::DistributedFeatureBuilder>>> {
        Ok(self
            .0
            .get(&name.trim().to_ascii_lowercase())
            .filter(|entry| entry.tier == BackendTier::Distributed)
            .and_then(|entry| entry.plugins.analytics.as_ref())
            .and_then(|p| p.clone().distributed_builder()))
    }
}

/// Registration is rare. Lookup copies one Arc, and a writer copies the small
/// backend map only while another reader still holds an earlier table.
pub struct BackendRegistry {
    pub(super) inner: RwLock<RegistrySnapshot>,
}

impl Default for BackendRegistry {
    fn default() -> Self {
        Self::new()
    }
}
impl BackendRegistry {
    pub fn new() -> Self {
        let mut entries = BTreeMap::new();
        for name in ["wgpu", "cuda"] {
            let ph = Arc::new(UncompiledGpuPlaceholder { backend_name: name });
            let plugins = BackendPlugins {
                analytics: (name == "wgpu").then(|| ph.clone() as Arc<dyn AnalyticsPlugin>),
                kernel: Some(ph),
                shard: None,
            };
            entries.insert(name.into(), Entry::new(plugins, BackendTier::LocalGpu, 0));
        }
        entries.insert("graphscope".into(), Entry::graphscope());
        Self {
            inner: RwLock::new(RegistrySnapshot(Arc::new(entries))),
        }
    }

    pub fn snapshot(&self) -> RegistrySnapshot {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn register(&self, plugins: BackendPlugins) -> Result<BackendRegistration> {
        self.publish(None, plugins, false)
    }

    /// Opt a local backend into cost-based routing. Named registration alone
    /// never gives a plugin permission to run on unrelated calls.
    pub fn register_local(&self, plugins: BackendPlugins) -> Result<BackendRegistration> {
        self.publish(None, plugins, true)
    }

    /// Compare and replace. A stale owner cannot displace a newer installation.
    pub fn replace(
        &self,
        owner: &BackendRegistration,
        plugins: BackendPlugins,
    ) -> Result<BackendRegistration> {
        self.publish(Some(owner), plugins, false)
    }

    fn publish(
        &self,
        expected: Option<&BackendRegistration>,
        plugins: BackendPlugins,
        auto: bool,
    ) -> Result<BackendRegistration> {
        let (name, tier) = plugins.identity()?;
        if auto && !matches!(tier, BackendTier::LocalCpu | BackendTier::LocalGpu) {
            return Err(Error::InvalidArgument(
                "automatic routing requires a local backend".into(),
            ));
        }
        if expected.is_some_and(|owner| owner.name != name) {
            return Err(Error::InvalidArgument(format!(
                "replacement backend name does not match '{name}'"
            )));
        }
        let mut entry = Entry::new(plugins, tier, 0);
        super::validation::validate(&name, &entry.implementations)?;
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let current = guard.0.get(&name).map_or(0, |e| e.generation);
        if current != expected.map_or(0, BackendRegistration::generation) {
            return Err(Error::InvalidArgument(format!(
                "backend '{name}' registration conflict, current generation {current}"
            )));
        }
        // Replacing a local implementation keeps the owner's opt-in only
        // within the same tier. Never promote a remote replacement.
        entry.auto = auto
            || guard
                .0
                .get(&name)
                .is_some_and(|old| old.auto && old.tier == tier);
        let generation = allocate_generation(&NEXT)?;
        entry.generation = generation;
        let retired = Arc::make_mut(&mut guard.0).insert(name.clone(), entry);
        drop(guard);
        drop(retired);
        Ok(BackendRegistration { name, generation })
    }

    pub fn unregister(&self, owner: &BackendRegistration) -> bool {
        let placeholder = (owner.name == "graphscope").then(Entry::graphscope);
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if guard.0.get(&owner.name).map(|e| e.generation) != Some(owner.generation) {
            return false;
        }
        let table = Arc::make_mut(&mut guard.0);
        let retired = if let Some(entry) = placeholder {
            table.insert(owner.name.clone(), entry)
        } else {
            table.remove(&owner.name)
        };
        drop(guard);
        drop(retired);
        true
    }

    pub fn distributed_builder(
        &self,
        name: &str,
    ) -> Result<Option<Arc<dyn crate::DistributedFeatureBuilder>>> {
        self.snapshot().distributed_builder(name)
    }
    pub fn has_named_backend(&self, name: &str) -> bool {
        self.snapshot().generation(name).is_some()
    }
    pub fn known_engine_names(&self) -> Vec<String> {
        let mut names: Vec<String> = [
            super::Engine::Auto,
            super::Engine::Cpu,
            super::Engine::CpuSimd,
            super::Engine::CpuRoaring,
            super::Engine::Gpu,
            super::Engine::GpuCuda,
            super::Engine::GpuWgpu,
        ]
        .into_iter()
        .map(|e| e.as_str().to_owned())
        .collect();
        names.extend(self.snapshot().0.keys().cloned());
        names.sort();
        names.dedup();
        names
    }
}

/// Fixed builtins are installed together on first use by tg-runtime.
#[doc(hidden)]
pub struct BuiltinGpu {
    pub analytics: Arc<dyn AnalyticsPlugin>,
    pub kernel: Arc<dyn KernelPlugin>,
    pub shard: Arc<dyn ShardComputePlugin>,
    pub cuda: Arc<dyn KernelPlugin>,
}

#[doc(hidden)]
pub fn install_builtins(
    cpu: Arc<dyn AnalyticsPlugin>,
    simd: Arc<dyn KernelPlugin>,
    roaring: Arc<dyn KernelPlugin>,
    gpu: Option<BuiltinGpu>,
) -> Result<()> {
    let mut batch = vec![
        (
            "cpu",
            Entry::new(BackendPlugins::analytics(cpu), BackendTier::LocalCpu, 1),
        ),
        (
            "cpu_simd",
            Entry::new(BackendPlugins::kernel(simd), BackendTier::LocalCpu, 1),
        ),
        (
            "cpu_roaring",
            Entry::new(BackendPlugins::kernel(roaring), BackendTier::LocalCpu, 1),
        ),
    ];
    if let Some(gpu) = gpu {
        let plugins = BackendPlugins {
            analytics: Some(gpu.analytics),
            kernel: Some(gpu.kernel),
            shard: Some(gpu.shard),
        };
        batch.push(("wgpu", Entry::new(plugins, BackendTier::LocalGpu, 1)));
        batch.push((
            "cuda",
            Entry::new(BackendPlugins::kernel(gpu.cuda), BackendTier::LocalGpu, 1),
        ));
    }
    // No dynamic interfaces may be attached to built-in aliases, even by
    // a host calling this low-level installation entry directly.
    for (name, entry) in &batch {
        let plugins = &entry.plugins;
        if plugins
            .analytics
            .as_ref()
            .is_some_and(|p| p.name() != *name || p.tier() != entry.tier)
            || plugins
                .kernel
                .as_ref()
                .is_some_and(|p| p.name() != *name || p.tier() != entry.tier)
            || plugins.shard.as_ref().is_some_and(|p| p.name() != *name)
        {
            return Err(Error::InvalidArgument(format!(
                "invalid builtin identity for '{name}'"
            )));
        }
        super::validation::validate(name, &entry.implementations)?;
    }
    let mut guard = super::global_registry()
        .inner
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if guard.0.contains_key("cpu") {
        return Ok(());
    }
    let table = Arc::make_mut(&mut guard.0);
    for (name, entry) in batch {
        table.insert(name.into(), entry);
    }
    Ok(())
}
