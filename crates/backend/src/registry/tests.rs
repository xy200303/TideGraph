use super::*;
use crate::plugin::{AnalyticsOp, KernelOp, Support};
use std::sync::Arc;
use tg_core::{Error, Result};
use tg_model::{BackendCache, BackingKind};

/// A local alias cannot authorize a network operation. Even availability
/// and capability probes can be remote, so both must be skipped.
struct Remote(&'static str);

impl AnalyticsPlugin for Remote {
    fn name(&self) -> &str {
        self.0
    }
    fn tier(&self) -> BackendTier {
        BackendTier::Distributed
    }
    fn check_available(&self) -> std::result::Result<(), String> {
        panic!("remote availability probe")
    }
    fn supports(&self, _: AnalyticsOp, _: BackingKind) -> Support {
        panic!("remote capability probe")
    }
    fn implementations(&self) -> &[crate::Implementation] {
        panic!("remote MST lookup")
    }
}

impl KernelPlugin for Remote {
    fn name(&self) -> &str {
        self.0
    }
    fn tier(&self) -> BackendTier {
        BackendTier::Distributed
    }
    fn check_available(&self) -> std::result::Result<(), String> {
        panic!("remote kernel probe")
    }
    fn supports_kernel(&self, _: KernelOp) -> Support {
        panic!("remote kernel capability probe")
    }
}

#[test]
fn local_selection_ignores_remote_plugins_with_reserved_names() {
    let registry = BackendRegistry::new();
    for name in ["cpu", "cpu_simd", "cpu_roaring", "cuda", "wgpu"] {
        for group in [
            BackendPlugins::analytics(Arc::new(Remote(name))),
            BackendPlugins::kernel(Arc::new(Remote(name))),
        ] {
            assert!(matches!(
                registry.register(group),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
    for engine in [
        Engine::Auto,
        Engine::Cpu,
        Engine::CpuSimd,
        Engine::CpuRoaring,
        Engine::Gpu,
        Engine::GpuCuda,
        Engine::GpuWgpu,
    ] {
        for backing in [BackingKind::InMemory, BackingKind::DiskScanned] {
            assert!(
                registry
                    .resolve_analytics(&engine, AnalyticsOp::Bfs, backing, usize::MAX, None)
                    .is_err()
            );
            assert!(
                registry
                    .resolve_mst(
                        &engine,
                        Default::default(),
                        backing,
                        usize::MAX,
                        &BackendCache::default()
                    )
                    .is_err()
            );
        }
        assert!(
            registry
                .resolve_kernel(&engine, KernelOp::CosineKnn, usize::MAX, 4)
                .is_err()
        );
    }
}

#[test]
fn named_scorer_cannot_inherit_a_cpu_projection() -> Result<()> {
    struct ScoreOnly;
    impl KernelPlugin for ScoreOnly {
        fn name(&self) -> &str {
            "score_only"
        }
        fn tier(&self) -> BackendTier {
            BackendTier::ExternalPlugin
        }
        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }
        fn supports_kernel(&self, op: KernelOp) -> Support {
            if op == KernelOp::CustomEdgeKernel {
                Support::Full
            } else {
                Support::None("only scoring")
            }
        }
    }
    let registry = BackendRegistry::new();
    registry.register(BackendPlugins::kernel(Arc::new(ScoreOnly)))?;
    let snapshot = registry.snapshot();
    let engine = Engine::Named("score_only".into());
    assert!(
        snapshot
            .resolve_rule_kernel(&engine, 1, 1, false)?
            .attrs
            .is_none()
    );
    assert!(matches!(
        snapshot.resolve_rule_kernel(&engine, 1, 1, true),
        Err(Error::BackendUnsupported { .. })
    ));
    assert!(matches!(
        snapshot.cpu_implementations(),
        Err(Error::BackendNotAvailable { .. })
    ));
    Ok(())
}

const NAME: &str = "registry-atomic";
struct Pair {
    second: bool,
    // Only set in the synchronous reentrancy test. A non-blocking write
    // detects a held read lock without risking a hung test.
    probe: Option<std::sync::Weak<BackendRegistry>>,
}

impl Pair {
    fn check_lock(&self) {
        if let Some(reg) = self.probe.as_ref().and_then(|parent| parent.upgrade()) {
            assert!(
                reg.inner.try_write().is_ok(),
                "registry lock spans plugin call"
            );
        }
    }
    fn plugins(self) -> BackendPlugins {
        let shared = Arc::new(self);
        BackendPlugins {
            analytics: Some(shared.clone()),
            kernel: Some(shared),
            shard: None,
        }
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        self.check_lock();
    }
}

impl AnalyticsPlugin for Pair {
    fn name(&self) -> &str {
        NAME
    }
    fn tier(&self) -> BackendTier {
        BackendTier::ExternalPlugin
    }
    fn check_available(&self) -> std::result::Result<(), String> {
        self.check_lock();
        Ok(())
    }
    fn supports(&self, op: AnalyticsOp, _: BackingKind) -> Support {
        self.check_lock();
        if op
            == if self.second {
                AnalyticsOp::PageRank
            } else {
                AnalyticsOp::Bfs
            }
        {
            Support::Full
        } else {
            Support::None("other generation")
        }
    }
    fn implementations(&self) -> &[crate::Implementation] {
        self.check_lock();
        &[]
    }
}
impl KernelPlugin for Pair {
    fn name(&self) -> &str {
        NAME
    }
    fn tier(&self) -> BackendTier {
        BackendTier::ExternalPlugin
    }
    fn check_available(&self) -> std::result::Result<(), String> {
        self.check_lock();
        Ok(())
    }
    fn supports_kernel(&self, op: KernelOp) -> Support {
        self.check_lock();
        if op
            == if self.second {
                KernelOp::MinHash
            } else {
                KernelOp::Jaccard
            }
        {
            Support::Full
        } else {
            Support::None("other generation")
        }
    }
}
fn pair(second: bool) -> BackendPlugins {
    Pair {
        second,
        probe: None,
    }
    .plugins()
}

#[test]
fn malformed_builtins_do_not_publish_a_partial_batch() {
    assert!(matches!(
        install_builtins(
            Arc::new(Pair { second: false, probe: None }),
            Arc::new(Remote("cpu_simd")),
            Arc::new(Remote("cpu_roaring")),
            None,
        ),
        Err(Error::InvalidArgument(reason)) if reason.contains("cpu")
    ));
    assert!(!global_registry().has_named_backend("cpu"));
}

#[test]
fn probes_and_final_drop_are_outside_locks() -> Result<()> {
    let reg = Arc::new(BackendRegistry::new());
    let group = || {
        Pair {
            second: false,
            probe: Some(Arc::downgrade(&reg)),
        }
        .plugins()
    };
    let first = reg.register(group())?;
    assert!(reg.is_backend_available(NAME));
    assert!(reg.list_backends().iter().any(|b| b.name == NAME));
    let engine = Engine::named(NAME);
    reg.resolve_analytics(&engine, AnalyticsOp::Bfs, BackingKind::InMemory, 0, None)?;
    reg.resolve_kernel(&engine, KernelOp::Jaccard, 0, 1)?;
    assert!(reg.register(group()).is_err());
    let newer = reg.replace(&first, group())?;
    assert!(!reg.unregister(&first));
    assert!(reg.unregister(&newer));
    Ok(())
}

#[test]
fn bound_owners_outlive_revocation_without_pinning_other_generations() -> Result<()> {
    let reg = BackendRegistry::new();
    let engine = Engine::named(NAME);
    let first = reg.register(pair(false))?;
    let snapshot = reg.snapshot();
    let a =
        snapshot.resolve_analytics(&engine, AnalyticsOp::Bfs, BackingKind::InMemory, 0, None)?;
    let weak = Arc::downgrade(&a);
    assert!(reg.unregister(&first));
    assert!(
        reg.resolve_kernel(&engine, KernelOp::Jaccard, 0, 1)
            .is_err()
    );
    assert!(
        reg.resolve_analytics(&engine, AnalyticsOp::Bfs, BackingKind::InMemory, 0, None)
            .is_err()
    );
    let next = reg.register(pair(true))?;
    assert_ne!(first, next);
    assert!(reg.replace(&first, pair(false)).is_err());
    assert!(!reg.unregister(&first));
    assert_eq!(snapshot.generation(NAME), Some(first.generation()));
    let k = snapshot.resolve_kernel(&engine, KernelOp::Jaccard, 0, 1)?;
    drop(snapshot);
    assert!(
        a.supports(AnalyticsOp::Bfs, BackingKind::InMemory)
            .is_supported()
    );
    assert!(k.supports_kernel(KernelOp::Jaccard).is_supported());
    assert!(
        reg.resolve_kernel(&engine, KernelOp::Jaccard, 0, 1)
            .is_err()
    );
    reg.resolve_kernel(&engine, KernelOp::MinHash, 0, 1)?;
    drop(a);
    assert!(weak.upgrade().is_some());
    drop(k);
    assert!(weak.upgrade().is_none());
    let other = BackendRegistry::new();
    let foreign = other.register(pair(false))?;
    assert!(!reg.unregister(&foreign));
    assert!(reg.unregister(&next));
    Ok(())
}

#[test]
fn concurrent_publish_is_compare_and_replace_for_all_interfaces() -> Result<()> {
    use std::sync::Barrier;
    let reg = BackendRegistry::new();
    let initial = reg.register(pair(false))?;
    let start = Barrier::new(8);
    let winners = std::thread::scope(|scope| -> Result<Vec<_>> {
        let threads: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    reg.replace(&initial, pair(true))
                })
            })
            .collect();
        let mut winners = Vec::new();
        for thread in threads {
            match thread
                .join()
                .map_err(|_| Error::Internal("writer panicked".into()))?
            {
                Ok(owner) => winners.push(owner),
                Err(Error::InvalidArgument(reason)) if reason.contains("registration conflict") => {
                }
                Err(other) => return Err(other),
            }
        }
        Ok(winners)
    })?;
    assert_eq!(winners.len(), 1);
    let mut owner = winners[0].clone();
    let gate = Barrier::new(5);
    std::thread::scope(|scope| -> Result<()> {
        for _ in 0..4 {
            scope.spawn(|| {
                gate.wait();
                for _ in 0..256 {
                    let Some(state) = reg
                        .list_backends()
                        .into_iter()
                        .find(|item| item.name == NAME)
                    else {
                        panic!("backend missing during replacement");
                    };
                    let a = state.analytics_ops;
                    let k = state.kernel_ops;
                    assert!(
                        (a == [AnalyticsOp::Bfs.as_str()] && k == [KernelOp::Jaccard.as_str()])
                            || (a == [AnalyticsOp::PageRank.as_str()]
                                && k == [KernelOp::MinHash.as_str()])
                    );
                }
            });
        }
        gate.wait();
        for i in 0..256 {
            owner = reg.replace(&owner, pair(i % 2 == 1))?;
        }
        Ok(())
    })?;
    assert!(reg.unregister(&owner));
    Ok(())
}

#[test]
fn conflicting_names_and_partial_replacements_cannot_merge_interfaces() -> Result<()> {
    let reg = BackendRegistry::new();
    assert!(reg.register(BackendPlugins::default()).is_err());
    let mut mixed = pair(false);
    mixed.kernel = Some(Arc::new(Remote("other")));
    assert!(reg.register(mixed).is_err());
    let first = reg.register(pair(false))?;
    let next = reg.replace(
        &first,
        BackendPlugins {
            kernel: pair(true).kernel,
            ..BackendPlugins::default()
        },
    )?;
    assert!(
        reg.resolve_analytics(
            &Engine::named(NAME),
            AnalyticsOp::Bfs,
            BackingKind::InMemory,
            0,
            None
        )
        .is_err()
    );
    assert_eq!(reg.snapshot().generation(NAME), Some(next.generation()));
    assert!(reg.unregister(&next));
    Ok(())
}

#[test]
fn generation_counter_is_monotonic_and_fails_at_u64_max_without_wrapping() -> Result<()> {
    use super::registration::allocate_generation;
    use std::sync::atomic::{AtomicU64, Ordering};

    let counter = AtomicU64::new(u64::MAX - 2);
    assert_eq!(allocate_generation(&counter)?, u64::MAX - 2);
    assert_eq!(allocate_generation(&counter)?, u64::MAX - 1);
    assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
    assert!(matches!(
        allocate_generation(&counter),
        Err(Error::Internal(msg)) if msg.contains("generations exhausted")
    ));
    assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
    Ok(())
}

struct LocalPlatform {
    tier: BackendTier,
    entries: &'static [crate::Implementation],
}

impl AnalyticsPlugin for LocalPlatform {
    fn name(&self) -> &str {
        "local-test"
    }
    fn tier(&self) -> BackendTier {
        self.tier
    }
    fn check_available(&self) -> std::result::Result<(), String> {
        Ok(())
    }
    fn implementations(&self) -> &[crate::Implementation] {
        self.entries
    }
}

#[test]
fn local_opt_in_is_scoped_to_tier_layout_and_registration() -> Result<()> {
    use crate::{GraphEntry, GraphKernel, Implementation};
    const RESIDENT: Implementation =
        Implementation::Graph(GraphKernel::Bridges(GraphEntry::Resident(|_, _| {
            Ok(vec![])
        })));
    const CSR: Implementation =
        Implementation::Graph(GraphKernel::Bridges(GraphEntry::Csr(|_| Ok(vec![]))));
    let registry = BackendRegistry::new();
    let group =
        |tier, entries| BackendPlugins::analytics(Arc::new(LocalPlatform { tier, entries }));
    let gpu = || group(BackendTier::LocalGpu, &[RESIDENT]);
    let select = |engine, backing, edges| {
        registry.resolve_analytics(&engine, AnalyticsOp::Bridges, backing, edges, None)
    };
    let resident = BackingKind::InMemory;
    assert!(
        registry
            .register_local(BackendPlugins::analytics(Arc::new(Remote("remote-test"))))
            .is_err()
    );
    assert!(
        registry
            .register_local(group(BackendTier::LocalGpu, &[RESIDENT, CSR]))
            .is_err()
    );
    let named = registry.register(gpu())?;
    assert!(select(Engine::Auto, resident, usize::MAX).is_err());
    assert!(select(Engine::Gpu, resident, 1).is_err());
    assert!(select(Engine::named(named.name()), resident, 1).is_ok());
    assert!(registry.unregister(&named));

    let owner = registry.register_local(gpu())?;
    assert!(select(Engine::Auto, resident, 1).is_err());
    assert_eq!(
        select(Engine::Auto, resident, AUTO_GPU_MIN_EDGES)?.name(),
        owner.name()
    );
    assert!(select(Engine::Gpu, resident, 1).is_ok());
    assert!(select(Engine::GpuWgpu, resident, 1).is_err());
    assert!(matches!(
        select(Engine::named(owner.name()), BackingKind::DiskScanned, 1),
        Err(Error::BackendUnsupported { .. })
    ));
    let owner = registry.replace(&owner, gpu())?;
    assert!(select(Engine::Gpu, resident, 1).is_ok());
    let owner = registry.replace(&owner, group(BackendTier::Distributed, &[CSR]))?;
    assert!(select(Engine::Auto, resident, usize::MAX).is_err());
    assert!(registry.unregister(&owner));
    registry.register_local(group(BackendTier::LocalCpu, &[CSR]))?;
    assert!(select(Engine::Auto, BackingKind::DiskScanned, 1).is_ok());
    assert!(select(Engine::Gpu, resident, usize::MAX).is_err());
    Ok(())
}

#[test]
fn worker_requires_the_matching_upload_and_step_before_probing() -> Result<()> {
    use crate::{ShardKernels, ShardOp};
    struct Worker(ShardKernels);
    impl ShardComputePlugin for Worker {
        fn name(&self) -> &str {
            "test-bfs-worker"
        }
        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }
        fn kernels(&self) -> &ShardKernels {
            &self.0
        }
    }
    let mut kernels = ShardKernels {
        bfs_expand: Some(|_, _| Ok(vec![])),
        ..Default::default()
    };
    assert!(!kernels.supports(ShardOp::Bfs));
    kernels.upload_compact_shard = Some(|_, _, _| Ok(Arc::new(())));
    let registry = BackendRegistry::new();
    let owner = registry.register_local(BackendPlugins {
        shard: Some(Arc::new(Worker(kernels))),
        ..Default::default()
    })?;
    let resolve = |engine, op| registry.resolve_shard_plugin(&engine, op, AUTO_GPU_MIN_EDGES);
    assert!(resolve(Engine::Auto, ShardOp::Bfs)?.is_some());
    assert!(resolve(Engine::Auto, ShardOp::Sssp)?.is_none());
    assert!(matches!(
        resolve(Engine::named(owner.name()), ShardOp::Sssp),
        Err(Error::BackendUnsupported { .. })
    ));
    assert!(resolve(Engine::Gpu, ShardOp::Bfs)?.is_some());
    assert!(resolve(Engine::Cpu, ShardOp::Bfs)?.is_none());
    Ok(())
}

#[test]
fn construction_support_follows_the_registered_tile() -> Result<()> {
    struct Jaccard;
    impl KernelPlugin for Jaccard {
        fn name(&self) -> &str {
            "test-jaccard"
        }
        fn tier(&self) -> BackendTier {
            BackendTier::LocalCpu
        }
        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }
        fn jaccard_entry(&self) -> Option<crate::JaccardTile> {
            Some(|_, _, _, _, _| Ok(()))
        }
    }
    let registry = BackendRegistry::new();
    let owner = registry.register_local(BackendPlugins::kernel(Arc::new(Jaccard)))?;
    assert_eq!(
        registry
            .resolve_kernel(&Engine::Auto, KernelOp::Jaccard, 1, 1)?
            .name(),
        owner.name()
    );
    assert!(matches!(
        registry.resolve_kernel(&Engine::named(owner.name()), KernelOp::CosineKnn, 1, 1),
        Err(Error::BackendUnsupported { .. })
    ));
    Ok(())
}
