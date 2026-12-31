//! Independent Prim reference over the input records, with a global edge order.
//! This deliberately uses neither engine adjacency nor union-find.
use tidegraph::{self as tg, Engine, Result};

type Edge = (u32, u32, f32);

fn order(a: &Edge, b: &Edge) -> std::cmp::Ordering {
    a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1))
}

fn prim(n: usize, records: &[Edge]) -> Vec<Edge> {
    let mut taken = vec![false; n];
    let mut forest = Vec::new();
    for start in 0..n {
        if taken[start] {
            continue;
        }
        taken[start] = true;
        while let Some((u, v, w)) = records
            .iter()
            .filter(|&&(u, v, _)| taken[u as usize] != taken[v as usize])
            .map(|&(u, v, w)| (u.min(v), u.max(v), w))
            .min_by(order)
        {
            taken[u as usize] = true;
            taken[v as usize] = true;
            forest.push((u, v, w));
        }
    }
    forest.sort_unstable_by(order);
    forest
}

#[test]
fn both_layouts_match_the_input_forest() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "tg-mst-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| tg::Error::Internal(e.to_string()))?
            .as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let mut hub: Vec<Edge> = (1..32).map(|v| (0, v, (v % 4) as f32)).collect();
    hub.extend((2..32).map(|v| (v, v / 2, -1.0)));
    hub.extend([(32, 33, -5.), (33, 32, 3.), (10, 10, -10.)]);
    let cases = [
        (0, vec![]),
        (3, vec![]),
        (3, vec![(0, 1, 2.), (1, 0, 8.), (1, 1, -3.)]),
        (
            6,
            vec![
                (0, 1, 4.),
                (0, 1, -1.),
                (1, 2, 1.),
                (0, 2, 1.),
                (4, 3, 1.),
                (3, 4, 1.),
            ],
        ),
        (35, hub),
    ];
    for (case, (n, rows)) in cases.iter().enumerate() {
        let expected = prim(*n, rows);
        if case == 2 {
            assert_eq!(expected, [(0, 1, 2.)]);
        }
        if case == 3 {
            assert_eq!(expected, [(0, 1, -1.), (0, 2, 1.), (3, 4, 1.)]);
        }
        for directed in [true, false] {
            let graph = tg::import_edges(Some(*n), rows, directed)?;
            let dir = root.join(format!("{case}-{directed}"));
            graph.export_graphar(&dir, 4)?;
            let prefix = dir.join("graph");
            graph.export_ipc(&prefix)?;
            for input in [
                &graph,
                &tg::import_graphar(&dir, tg::LoadMode::Lazy)?,
                &tg::import_ipc(&prefix, 3, tg::LoadMode::Lazy)?,
            ] {
                for algorithm in [
                    None,
                    Some(tg::MstAlgorithm::Boruvka),
                    Some(tg::MstAlgorithm::Kruskal),
                ] {
                    let opts = tg::MstOptions {
                        algorithm,
                        engine: Some(Engine::Cpu),
                    };
                    let before = tg::ExecutionWork::current();
                    let plan = input.explain_mst(opts.clone())?;
                    assert_eq!(before.since(), tg::ExecutionWork::default());
                    let result = input.mst_with(opts)?;
                    let actual = &result.execution;
                    let work = before.since();
                    assert_eq!(actual.work, work);
                    assert_eq!(work.kernel_calls, 1);
                    assert_eq!(work.cpu_kernel_calls, 1);
                    assert_eq!(work.backend_cache_writes, 0);
                    assert_eq!(work.gpu_upload_bytes, 0);
                    assert_eq!(&*result, expected.as_slice());
                    assert_eq!(
                        plan.algorithm,
                        algorithm.unwrap_or(tg::MstAlgorithm::Boruvka)
                    );
                    assert_eq!(plan.requested_algorithm, algorithm);
                    assert_eq!(plan.binding.kernel, result.execution.plan.binding.kernel);
                    assert_eq!(plan.binding.engine_source, tg::EngineSource::Call);
                    let kruskal = algorithm == Some(tg::MstAlgorithm::Kruskal);
                    let (kernel, access) = match (kruskal, input.is_disk_scanned()) {
                        (true, true) => ("mst_kruskal_cpu_rayon", tg::MstAccess::Materialize),
                        (true, false) => ("mst_kruskal_cpu_rayon", tg::MstAccess::Resident),
                        (false, true) => ("mst_boruvka_ooc_stream", tg::MstAccess::Chunks),
                        (false, false) => ("mst_boruvka_cpu", tg::MstAccess::Resident),
                    };
                    assert_eq!((plan.binding.kernel, plan.access), (kernel, access));
                    assert_eq!(
                        work.full_materializations,
                        u64::from(access == tg::MstAccess::Materialize)
                    );
                    if access == tg::MstAccess::Materialize {
                        let csr = plan
                            .conversion
                            .ok_or_else(|| tg::Error::Internal("missing conversion plan".into()))?;
                        assert_eq!(csr.rejection, None);
                        assert!(csr.limit_bytes.is_none_or(|cap| csr.required_bytes <= cap));
                    } else {
                        assert!(plan.conversion.is_none());
                    }
                    let chunks = input.as_disk_catalog_arc().map_or(0, |c| c.num_chunks);
                    assert_eq!(
                        result.execution.chunks_read,
                        if kruskal {
                            chunks
                        } else {
                            chunks * result.execution.passes
                        }
                    );
                    let rejected = tg::ExecutionWork::current();
                    for gpu in [Engine::Gpu, Engine::GpuCuda, Engine::GpuWgpu] {
                        assert!(matches!(
                            input.mst_with(tg::MstOptions {
                                algorithm,
                                engine: Some(gpu)
                            }),
                            Err(tg::Error::BackendUnsupported { .. }
                                | tg::Error::BackendNotAvailable { .. })
                        ));
                    }
                    assert_eq!(rejected.since(), tg::ExecutionWork::default());
                }
            }
        }
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn mst_peak_and_engine_scope() -> tg::Result<()> {
    use tg::{ExecutionPlanner, MstAlgorithm, MstOptions, Resource, ResourceBudget};
    for bad in ["auto", "", "prim", "kruskal "] {
        assert!(matches!(
            bad.parse::<MstAlgorithm>(),
            Err(tg::Error::InvalidArgument(_))
        ));
    }
    let graph = tg::import_edges(Some(5), &[(0, 1, 0.), (1, 2, 1.), (3, 4, -1.)], true)?;
    let scope = tg::with_engine(Engine::Cpu, || graph.explain_mst(MstOptions::default()))?;
    assert_eq!(scope.binding.engine_source, tg::EngineSource::Scope);
    assert_eq!(scope.algorithm, MstAlgorithm::Boruvka);
    for algorithm in [MstAlgorithm::Kruskal, MstAlgorithm::Boruvka] {
        let opts = MstOptions {
            algorithm: Some(algorithm),
            engine: Some(Engine::Cpu),
        };
        let budget = ResourceBudget::new("test", [(Resource::Host, 0)]);
        let planner = ExecutionPlanner::new(budget.clone());
        let plan = tg::with_engine(Engine::Gpu, || planner.explain_mst(&graph, opts.clone()))?;
        assert_eq!(plan.binding.engine_source, tg::EngineSource::Call);
        assert_eq!(plan.available_bytes, Some(0));
        assert_eq!(plan.memory_watermark_pct, 80);
        assert_eq!(plan.output_bytes, 3 * size_of::<tg::ForestEdge>());
        assert_eq!(plan.peak_bytes, plan.workspace_bytes + plan.output_bytes);
        budget.set_limit(
            Resource::Host,
            Some((plan.workspace_bytes * 5).div_ceil(4) - 1),
        )?;
        assert!(matches!(
            planner.run_mst(&graph, opts.clone()),
            Err(tg::Error::BudgetExceeded { .. })
        ));
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        budget.set_limit(Resource::Host, Some((plan.peak_bytes * 5).div_ceil(4)))?;
        let result = planner.run_mst(&graph, opts.clone())?;
        let live = budget.usage(Resource::Host)?;
        let actual = if algorithm == MstAlgorithm::Kruskal {
            plan.workspace_bytes // accepted edges already own the sorted array
        } else {
            plan.peak_bytes
        };
        assert_eq!(live.peak_bytes, actual);
        budget.set_limit(Resource::Host, Some((actual * 5).div_ceil(4)))?;
        assert_eq!(live.reserved_bytes, plan.output_bytes);
        assert_eq!(live.resident_bytes, plan.output_bytes);
        assert!(matches!(
            planner.run_mst(&graph, opts),
            Err(tg::Error::BudgetExceeded { .. })
        ));
        drop(result);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    }
    Ok(())
}

#[test]
fn mst_dispatch_validates_backend_and_charges_actual_plugin_allocations() -> tg::Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tg::{MstAlgorithm, MstEntry, MstKernel, MstOptions, MstRun, Resource};

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    struct Counted {
        include_duplicate: bool,
    }
    impl tg::AnalyticsPlugin for Counted {
        fn name(&self) -> &str {
            "counted_mst"
        }
        fn tier(&self) -> tg::BackendTier {
            tg::BackendTier::LocalCpu
        }
        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }
        fn supports(&self, _: tg::AnalyticsOp, _: tg::BackingKind) -> tg::Support {
            tg::Support::Full
        }
        fn implementations(&self) -> &[tg::Implementation] {
            static ENTRIES: [tg::Implementation; 2] = [
                tg::Implementation::Mst(MstKernel {
                    algorithm: MstAlgorithm::Boruvka,
                    name: "duplicate_boruvka_cpu",
                    workspace_bytes: |_, _| panic!("duplicate estimator"),
                    entry: MstEntry::Csr(|_, _| panic!("duplicate kernel")),
                }),
                tg::Implementation::Mst(MstKernel {
                    algorithm: MstAlgorithm::Boruvka,
                    name: "counted_cpu",
                    workspace_bytes: |_, _| Ok(16),
                    entry: MstEntry::Csr(|_, group| {
                        CALLS.fetch_add(1, Ordering::SeqCst);
                        Ok(MstRun {
                            edges: group.alloc_filled(1, (0, 1, 1.))?.into_result()?,
                            passes: 1,
                            chunks_read: 0,
                        })
                    }),
                }),
            ];
            if self.include_duplicate {
                &ENTRIES
            } else {
                &ENTRIES[1..]
            }
        }
    }
    let graph = tg::import_edges(Some(2), &[(0, 1, 1.)], true)?;
    tg::ensure_builtin_backends()?;
    assert!(
        matches!(tg::register_analytics_plugin(Arc::new(Counted{include_duplicate:true})),Err(tg::Error::InvalidArgument(reason)) if reason.contains("duplicate_boruvka_cpu"))
    );
    let registration = tg::register_analytics_plugin(Arc::new(Counted {
        include_duplicate: false,
    }))?;
    let start = tg::RuleWork::current();
    let opts = MstOptions {
        engine: Some(Engine::named(registration.name())),
        algorithm: None,
    };
    let budget = tg::ResourceBudget::new("counter", [(Resource::Host, 0)]);
    let planner = tg::ExecutionPlanner::new(budget.clone());
    let plan = planner.explain_mst(&graph, opts.clone())?;
    assert_eq!(plan.binding.kernel, "counted_cpu");
    assert!(matches!(
        planner.run_mst(&graph, opts.clone()),
        Err(tg::Error::BudgetExceeded { .. })
    ));
    assert!(matches!(
        graph.mst_on(Engine::Gpu),
        Err(tg::Error::BackendUnsupported { .. })
    ));
    let kruskal = MstOptions {
        algorithm: Some(MstAlgorithm::Kruskal),
        engine: Some(Engine::named(registration.name())),
    };
    assert!(matches!(
        graph.mst_with(kruskal),
        Err(tg::Error::BackendUnsupported { .. })
    ));
    // The zero-budget job entered the kernel and failed at the first allocation.
    // Both unsupported requests were rejected before dispatch.
    assert_eq!(CALLS.load(Ordering::SeqCst), 1);
    assert!(plan.output_bytes < plan.peak_bytes);
    budget.set_limit(Resource::Host, Some((plan.output_bytes * 5).div_ceil(4)))?;
    let result = planner.run_mst(&graph, opts)?;
    assert_eq!(result.execution.plan.binding.kernel, "counted_cpu");
    assert_eq!(CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(start.since().expressions_compiled, 0);
    assert_eq!(
        result.execution.plan.binding.backend_generation,
        registration.generation()
    );
    assert!(tg::unregister_plugin(&registration));
    Ok(())
}

#[test]
fn kruskal_all_loops_does_not_allocate_candidates() -> tg::Result<()> {
    let graph = tg::import_edges(Some(3), &[(0, 0, 1.), (2, 2, 1.)], true)?;
    let budget = tg::ResourceBudget::new("loops", [(tg::Resource::Host, 0)]);
    let planner = tg::ExecutionPlanner::new(budget.clone());
    let result = planner.run_mst(
        &graph,
        tg::MstOptions {
            engine: Some(Engine::Cpu),
            algorithm: Some(tg::MstAlgorithm::Kruskal),
        },
    )?;
    assert!(result.is_empty());
    assert!(result.execution.plan.peak_bytes > 0);
    assert_eq!(budget.usage(tg::Resource::Host)?.peak_bytes, 0);
    Ok(())
}
