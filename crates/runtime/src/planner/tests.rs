use super::*;
use std::{fs, io::Write};
use tg_core::artifact::staging_dir;

pub(super) fn planner(limit: usize) -> ExecutionPlanner {
    ExecutionPlanner {
        budget: ResourceBudget::new(
            "test",
            [(Resource::Host, limit), (Resource::Scratch(0), 1 << 30)],
        ),
        fixed: Some(Headroom {
            physical_bytes: Some(4_000_000_000),
            scratch_bytes: Some(1 << 30),
            limits_known: true,
            ..Default::default()
        }),
    }
}

#[test]
fn allocation_bounds_and_unknown_capacity_are_not_estimates() -> Result<()> {
    let range = ByteRange {
        lower_bytes: 100,
        upper_bytes: Some(125),
    };
    assert_eq!(Verdict::assess(range, Some(125)), Verdict::Fits);
    assert_eq!(Verdict::assess(range, Some(99)), Verdict::Exceeds);
    assert_eq!(Verdict::assess(range, Some(124)), Verdict::Uncertain);
    assert_eq!(Verdict::assess(range, None), Verdict::Uncertain);
    let mut planner = planner(1024);
    let source = GraphSource::Edges {
        num_nodes_hint: None,
        edges: &[(0, 1, 1.)],
        directed: true,
    };
    let opts = PreflightOpts::default();
    assert!(planner.import(source, LoadMode::Lazy, &opts).is_err());
    planner.fixed = Some(Headroom::default());
    let report = planner.preflight_import(source, &opts)?;
    assert_eq!(report.import_verdict, Verdict::Uncertain);
    assert!(report.recommendation.is_none());
    assert!(planner.import(source, LoadMode::Auto, &opts).is_err());
    assert!(planner.import(source, LoadMode::Full, &opts).is_err());
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn direct_ids_and_mst_workspace_are_charged_separately() -> Result<()> {
    let planner = planner(1 << 20);
    let opts = PreflightOpts {
        target_op: Some(ImportTarget::Mst {
            algorithm: tg_backend::MstAlgorithm::Kruskal,
        }),
        ..Default::default()
    };
    let wide = GraphSource::Edges {
        num_nodes_hint: None,
        edges: &[(0, 200_000_000, 1.), (1, 0, 1.)],
        directed: true,
    };
    let report = planner.preflight_import(wide, &opts)?;
    assert_eq!(report.source_stats.nodes, 200_000_001);
    assert_eq!(report.import_verdict, Verdict::Exceeds);
    assert!(matches!(
        planner.import(wide, LoadMode::Full, &opts),
        Err(Error::BudgetExceeded { .. })
    ));
    let short = GraphSource::Edges {
        num_nodes_hint: Some(2),
        edges: &[(0, 2, 1.)],
        directed: true,
    };
    assert!(matches!(
        planner.preflight_import(short, &opts),
        Err(Error::InvalidArgument(_))
    ));
    // 100 entries need 1,664 bytes to import, while the Kruskal
    // candidate array, DSU and result coexist with the 832-byte CSR.
    let edges = [(0, 1, 1.); 100];
    let source = GraphSource::Edges {
        num_nodes_hint: None,
        edges: &edges,
        directed: true,
    };
    let planned = planner.preflight_import(source, &opts)?;
    let upper = planned
        .costs
        .peak_host_bytes
        .upper_bytes
        .ok_or_else(|| Error::Internal("missing upper".into()))?;
    let capacity = (upper * 5).div_ceil(4);
    let exact = PreflightOpts {
        host_limit_bytes: Some(capacity),
        ..opts
    };
    let report = planner.preflight_import(source, &exact)?;
    assert_eq!(report.budget.memory_watermark_pct, 80);
    assert_eq!(report.budget.available_host_bytes, Some(upper));
    assert_eq!(report.import_verdict, Verdict::Fits);
    assert_eq!(report.execution_verdict, Some(Verdict::Exceeds));
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    let graph = planner.import(source, LoadMode::Auto, &exact)?;
    let held = graph.clone();
    let bytes = graph.as_csr()?.estimated_heap_bytes();
    assert_eq!(bytes, 832);
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, bytes);
    drop(graph);
    assert_eq!(planner.budget.usage(Resource::Host)?.resident_bytes, bytes);
    drop(held);
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    let short = PreflightOpts {
        host_limit_bytes: Some(capacity - 1),
        ..opts
    };
    assert!(matches!(
        planner.import(source, LoadMode::Full, &short),
        Err(Error::BudgetExceeded { .. })
    ));
    Ok(())
}

#[test]
fn resident_estimates_match_bound_plans_without_selecting_a_loader() -> Result<()> {
    use tg_backend::{Engine, MstAlgorithm};
    let planner = planner(1 << 20);
    let source = GraphSource::Edges {
        num_nodes_hint: Some(129),
        edges: &[(0, 1, 1.), (1, 2, 2.), (2, 128, 3.)],
        directed: true,
    };
    let plain = PreflightOpts::default();
    let graph = planner.import(source, LoadMode::Full, &plain)?;
    let held = planner.budget.usage(Resource::Host)?.reserved_bytes;
    let reference = planner.preflight_import(source, &plain)?;
    assert_eq!(reference.resident_cpu_kernel, None);
    let check = |target, binding: &KernelBinding, additional, json: String| -> Result<()> {
        let wire: serde_json::Value = serde_json::from_str(&json)?;
        assert!(wire.get("binding").is_none());
        assert_eq!(wire["kernel"], binding.kernel);
        assert_eq!(wire["backend_generation"], binding.backend_generation);
        assert!(wire.get("contract_version").is_none());
        assert_eq!(wire["backend"], "cpu");
        assert_eq!(wire["engine_source"], "call");
        let kernel = binding.kernel;
        let opts = PreflightOpts {
            target_op: Some(target),
            ..plain
        };
        let report = planner.preflight_import(source, &opts)?;
        assert_eq!(report.recommendation, reference.recommendation);
        assert_eq!(report.resident_cpu_kernel, Some(kernel));
        let peak = report
            .execution_peak_bytes
            .ok_or_else(|| Error::Internal("missing execution estimate".into()))?;
        let base = report.costs.resident_bytes;
        assert_eq!(peak.lower_bytes, base.lower_bytes + additional);
        assert_eq!(peak.upper_bytes, base.upper_bytes.map(|b| b + additional));
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, held);
        Ok(())
    };
    for algorithm in [MstAlgorithm::Kruskal, MstAlgorithm::Boruvka] {
        let plan = planner.explain_mst(
            &graph,
            MstOptions {
                algorithm: Some(algorithm),
                engine: Some(Engine::Cpu),
            },
        )?;
        check(
            ImportTarget::Mst { algorithm },
            &plan.binding,
            plan.peak_bytes,
            plan.to_json()?,
        )?;
    }
    let opts = BatchOptions {
        engine: Some(Engine::Cpu),
        ..Default::default()
    };
    let bfs = planner.explain_bfs_batches(&graph, 0, opts.clone())?;
    check(
        ImportTarget::BfsBatches,
        &bfs.binding,
        bfs.peak_host_bytes,
        serde_json::to_string(&bfs)?,
    )?;
    let wcc = planner.explain_wcc_batches(&graph, opts.clone())?;
    check(
        ImportTarget::WccBatches,
        &wcc.binding,
        wcc.peak_host_bytes,
        wcc.to_json()?,
    )?;
    let pr = planner.explain_pagerank_batches(&graph, Default::default(), opts)?;
    check(
        ImportTarget::PageRankBatches,
        &pr.binding,
        pr.peak_host_bytes,
        serde_json::to_string(&pr)?,
    )?;
    assert_eq!(
        ImportTarget::from_request(Some("mst"), None)?,
        Some(ImportTarget::Mst {
            algorithm: MstAlgorithm::default(),
        })
    );
    for (op, algorithm) in [
        (Some("mst_kruskal_cpu"), None),
        (Some("mst"), Some("auto")),
        (Some("pagerank_batches"), Some("kruskal")),
        (None, Some("boruvka")),
    ] {
        assert!(matches!(
            ImportTarget::from_request(op, algorithm),
            Err(Error::InvalidArgument(_))
        ));
    }
    Ok(())
}

#[test]
fn csv_probe_limits_are_read_only_and_preserve_multiline_labels() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    let path = dir.join("edges.csv");
    let nodes = dir.join("nodes.csv");
    let cache = dir.join("cache");
    fs::write(&nodes, "id\nisolated\n")?;
    fs::write(
        &path,
        "\u{feff}src,dst,wt,ts\r\n# ignored\r\n\"hello\nworld\",z,1.5,-3\r\nz,z,2,7\r\n",
    )?;
    let opts = CsvEdgeOpts::new()
        .with_nodes_csv(&nodes, Some("id"))
        .with_columns("src", "dst", Some("wt"))
        .with_timestamp_col("ts")
        .with_cache_dir(&cache);
    let planner = planner(1 << 28);
    let source = GraphSource::Csv {
        path: &path,
        opts: &opts,
    };
    let budget = PreflightOpts::default();
    for (probe, reason) in [
        (Probe::Metadata, StopReason::Metadata),
        (
            Probe::Sample(ProbeLimits {
                max_rows: 1,
                ..Default::default()
            }),
            StopReason::Rows,
        ),
        (
            Probe::Sample(ProbeLimits {
                max_bytes: 49,
                ..Default::default()
            }),
            StopReason::Bytes,
        ),
        (
            Probe::Sample(ProbeLimits {
                max_record_bytes: 18,
                ..Default::default()
            }),
            StopReason::Record,
        ),
        (
            Probe::Sample(ProbeLimits {
                timeout: std::time::Duration::ZERO,
                ..Default::default()
            }),
            StopReason::Time,
        ),
    ] {
        let report = planner.preflight_import(source, &PreflightOpts { probe, ..budget })?;
        assert_eq!(report.source_stats.stop, Some(reason));
        assert_eq!(report.import_verdict, Verdict::Uncertain);
        assert_eq!(report.recommendation, None);
        if reason == StopReason::Bytes {
            assert!(report.source_stats.read_bytes <= 49);
            assert_eq!(report.source_stats.edge_rows, 0);
        }
    }
    let report = planner.preflight_import(source, &budget)?;
    assert_eq!(report.recommendation, Some(LoadMode::Full));
    assert!(report.scan_verdict.is_none());
    assert_eq!(
        (
            report.source_stats.nodes,
            report.source_stats.entries,
            report.source_stats.self_loops
        ),
        (3, 3, 1)
    );
    assert!(!report.to_json()?.contains("isolated"));
    assert!(!report.to_json()?.contains("hello"));
    assert_eq!(planner.budget.usage(Resource::Host)?.peak_bytes, 0);
    let g = planner.import(source, LoadMode::Auto, &budget)?;
    assert_eq!(
        g.as_csr()?.node_names.as_ref().map(|ns| ns[1].as_str()),
        Some("hello\nworld")
    );
    assert_eq!(g.as_csr()?.timestamps_ms.as_deref(), Some(&[-3, -3, 7][..]));
    assert!(planner.import(source, LoadMode::Lazy, &budget).is_err());
    assert!(!cache.exists());
    drop(g);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn version_change_and_insufficient_scratch_leave_no_workspace_or_lease() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    let path = dir.join("edges.csv");
    let cache = dir.join("not-created");
    let csv = CsvEdgeOpts::new().with_cache_dir(&cache);
    let source = GraphSource::Csv {
        path: &path,
        opts: &csv,
    };
    let planner = planner(1 << 28);
    let budget = PreflightOpts::default();
    fs::write(&path, "a,b\nu,v\n")?;
    for mode in [LoadMode::Full, LoadMode::Lazy] {
        let report = planner.preflight_import(source, &budget)?;
        fs::write(&path, "a,b\nu,w\n")?;
        assert!(matches!(
            planner.execute(source, mode, report),
            Err(Error::InvalidArgument(_))
        ));
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        assert_eq!(
            planner.budget.usage(Resource::Scratch(0))?.reserved_bytes,
            0
        );
        assert!(!cache.exists());
        fs::write(&path, "a,b\nu,v\n")?;
    }
    let tiny = PreflightOpts {
        scratch_limit_bytes: Some(0),
        ..budget
    };
    assert!(matches!(
        planner.import(source, LoadMode::Lazy, &tiny),
        Err(Error::BudgetExceeded {
            resource: Resource::Scratch(0),
            ..
        })
    ));
    assert!(!cache.exists());
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn csv_uses_live_decode_buffers_even_if_the_report_is_pessimistic() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    let path = dir.join("tiny.csv");
    fs::write(&path, "src,dst\na,b\nb,c\n")?;
    let csv = CsvEdgeOpts::new();
    let source = GraphSource::Csv {
        path: &path,
        opts: &csv,
    };
    let planner = planner(32 * 1024);
    let opts = PreflightOpts {
        probe: Probe::Complete {
            max_record_bytes: 4096,
        },
        ..Default::default()
    };
    let report = planner.preflight_import(source, &opts)?;
    assert!(report.costs.peak_host_bytes.upper_bytes > report.budget.available_host_bytes);
    for mode in [LoadMode::Full, LoadMode::Auto] {
        let graph = planner.import(source, mode, &opts)?;
        assert_eq!(graph.num_nodes(), 3);
        assert!(!graph.is_disk_scanned());
        drop(graph);
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    }
    let small = PreflightOpts {
        host_limit_bytes: Some(128),
        ..opts
    };
    assert!(matches!(
        planner.import(source, LoadMode::Full, &small),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn auto_picks_a_feasible_disk_path_and_never_switches_explicit_full() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    let path = dir.join("wide.csv");
    let cache = dir.join("cache");
    let mut file = std::io::BufWriter::new(fs::File::create(&path)?);
    writeln!(file, "u,v,w,t")?;
    for i in 0..200_000 {
        writeln!(file, "{},{},1,{}", i % 256, (i + 1) % 256, i)?;
    }
    file.flush()?;
    drop(file);
    let opts = CsvEdgeOpts::new()
        .with_cache_dir(&cache)
        .with_chunk_nodes(8)
        .with_timestamp_col("t");
    let source = GraphSource::Csv {
        path: &path,
        opts: &opts,
    };
    let planner = planner(16 * 1024 * 1024);
    let limits = PreflightOpts {
        probe: Probe::Complete {
            max_record_bytes: 4096,
        },
        ..Default::default()
    };
    let report = planner.preflight_import(source, &limits)?;
    assert_eq!(report.recommendation, Some(LoadMode::Lazy), "{report:?}");
    assert_eq!(report.source_stats.max_bucket_entries, 12_512);
    assert_eq!(report.budget.available_host_bytes, Some(13_421_772));
    assert_eq!(report.required_host_bytes(LoadMode::Lazy)?, 10_791_424);
    assert!(matches!(
        planner.import(source, LoadMode::Full, &limits),
        Err(Error::BudgetExceeded { .. })
    ));
    assert!(!cache.exists());
    let disk = planner.import(source, LoadMode::Auto, &limits)?;
    assert!(disk.is_disk_scanned());
    assert_eq!(disk.num_edges(), 400_000);
    assert_eq!(disk.logical_num_edges(), 200_000);
    let usage = planner.budget.usage(Resource::Host)?;
    assert!(usage.resident_bytes > 0);
    assert_eq!(usage.reserved_bytes, usage.resident_bytes);
    assert!(usage.peak_bytes <= 13_421_772);
    assert_eq!(
        planner.budget.usage(Resource::Scratch(0))?.reserved_bytes,
        0
    );
    let other = disk.clone();
    drop(disk);
    assert_eq!(
        planner.budget.usage(Resource::Host)?.resident_bytes,
        usage.resident_bytes
    );
    drop(other);
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn timestamp_in_third_column_is_not_a_weight() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    let path = dir.join("events.csv");
    let comment = "# ignored\n".repeat(500);
    fs::write(&path, format!("src,dst,time\na,b,-5\nb,c,9\n{comment}"))?;
    let opts = CsvEdgeOpts::new()
        .with_directed(true)
        .with_timestamp_col("time")
        .with_cache_dir(dir.join("cache"));
    let planner = planner(1 << 28);
    let source = GraphSource::Csv {
        path: &path,
        opts: &opts,
    };
    let limits = PreflightOpts::default();
    let full = planner.import(source, LoadMode::Full, &limits)?;
    assert_eq!(full.as_csr()?.weights, [1., 1.]);
    assert_eq!(full.as_csr()?.timestamps_ms.as_deref(), Some(&[-5, 9][..]));
    let bad = opts.clone().with_columns("src", "dst", Some("time"));
    let conflict = GraphSource::Csv {
        path: &path,
        opts: &bad,
    };
    assert!(matches!(
        planner.import(conflict, LoadMode::Lazy, &limits),
        Err(Error::InvalidArgument(_))
    ));
    let report = planner.preflight_import(source, &limits)?;
    let mut changed = planner;
    changed.fixed = Some(Headroom {
        physical_bytes: Some(1),
        limits_known: true,
        ..Default::default()
    });
    assert!(matches!(
        changed.execute(source, LoadMode::Full, report),
        Err(Error::BudgetExceeded { .. })
    ));
    assert!(!dir.join("cache").exists());
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn csv_residency_does_not_select_the_solver() -> Result<()> {
    use tg_backend::{Engine, MstAlgorithm};
    let dir = staging_dir(&std::env::temp_dir())?;
    let path = dir.join("components.csv");
    let nodes = dir.join("nodes.csv");
    let mut names = std::io::BufWriter::new(fs::File::create(&nodes)?);
    writeln!(names, "id")?;
    for i in 0..257 {
        writeln!(names, "v{i}")?;
    }
    names.flush()?;
    drop(names);
    let mut file = std::io::BufWriter::new(fs::File::create(&path)?);
    writeln!(file, "u,v,w,t")?;
    // Two paths of 128 vertices and an isolate. Repeated edges tie.
    for i in 0..200_000 {
        let u = i % 254 + usize::from(i % 254 >= 127);
        writeln!(file, "v{u},v{},1,{i}", u + 1)?;
    }
    file.flush()?;
    drop(file);
    let expected: Vec<_> = (0..255u32)
        .filter(|&u| u != 127)
        .map(|u| (u, u + 1, 1.))
        .collect();
    let opts = CsvEdgeOpts::new()
        .with_columns("u", "v", Some("w"))
        .with_nodes_csv(&nodes, Some("id"))
        .with_cache_dir(dir.join("cache"))
        .with_chunk_nodes(8)
        .with_timestamp_col("t");
    let source = GraphSource::Csv {
        path: &path,
        opts: &opts,
    };
    let limits = PreflightOpts {
        probe: Probe::Complete {
            max_record_bytes: 4096,
        },
        ..Default::default()
    };
    for (mode, cap, lazy) in [
        (LoadMode::Full, 256, false),
        (LoadMode::Lazy, 256, true),
        (LoadMode::Auto, 256, false),
        (LoadMode::Auto, 16, true),
    ] {
        let planner = planner(cap << 20);
        let report = planner.preflight_import(source, &limits)?;
        if mode == LoadMode::Auto {
            assert_eq!(
                report.recommendation,
                Some(if lazy { LoadMode::Lazy } else { LoadMode::Full }),
                "{report:?}"
            );
        }
        let graph = planner.import(source, mode, &limits)?;
        assert_eq!(graph.is_disk_scanned(), lazy);
        assert_eq!(graph.num_nodes(), 257);
        for algorithm in [None, Some(MstAlgorithm::Boruvka)] {
            let options = MstOptions {
                algorithm,
                engine: Some(Engine::Auto),
            };
            let before = planner.budget.usage(Resource::Host)?;
            let plan = planner.explain_mst(&graph, options.clone())?;
            assert_eq!(planner.budget.usage(Resource::Host)?, before);
            assert_eq!(plan.algorithm, MstAlgorithm::Boruvka);
            assert_eq!(
                plan.access,
                if lazy {
                    MstAccess::Chunks
                } else {
                    MstAccess::Resident
                }
            );
            assert_eq!(plan.conversion, None);
            let result = planner.run_mst(&graph, options)?;
            assert_eq!(result.execution.plan.binding.kernel, plan.binding.kernel);
            assert_eq!(&*result, expected.as_slice());
            drop(result);
            assert_eq!(
                planner.budget.usage(Resource::Host)?.reserved_bytes,
                before.reserved_bytes
            );
        }
        drop(graph);
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn catalog_admission_respects_watermark_and_pins_each_mount_once() -> Result<()> {
    let planner = planner(1 << 28);
    let opts = PreflightOpts {
        probe: Probe::Complete {
            max_record_bytes: 1 << 20,
        },
        scratch_limit_bytes: Some(0),
        ..Default::default()
    };
    for directed in [true, false] {
        let root = staging_dir(&std::env::temp_dir())?;
        let gar = root.join("graphar");
        let prefix = root.join("ipc");
        let graph = crate::import_temporal_edges(
            Some(4),
            &[(0, 1, 1., -2), (0, 1, 2., 4), (2, 2, 3., 0)],
            directed,
        )?;
        graph.export_graphar(&gar, 1)?;
        graph.export_ipc(&prefix)?;
        for (format, path, chunk_nodes) in [("graphar", &gar, 0), ("ipc", &prefix, 1)] {
            let input = crate::CatalogSource::from_format(format, path, chunk_nodes)?;
            let source = GraphSource::Catalog(input);
            let report = planner.preflight_import(source, &opts)?;
            assert_eq!(report.source_stats.directed, Some(directed));
            assert_eq!(report.source_stats.nodes, 4);
            assert_eq!(report.source_stats.entries, if directed { 3 } else { 5 });
            assert_eq!(report.source_stats.edge_rows, 3);
            assert_eq!(report.source_stats.self_loops, 1);
            assert!(report.source_stats.temporal);
            assert!(report.costs.scratch_bytes.is_none());
            assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
            let peak = report.required_host_bytes(LoadMode::Full)?;
            let full_cap = (peak * 5).div_ceil(4);
            let lazy = report.required_host_bytes(LoadMode::Lazy)?;
            let lazy_cap = (lazy * 5).div_ceil(4);
            let limited = |bytes| PreflightOpts {
                host_limit_bytes: Some(bytes),
                ..opts
            };
            let full = planner.import(source, LoadMode::Auto, &limited(full_cap))?;
            assert!(!full.is_disk_scanned());
            assert_eq!(full.as_indices()?, graph.as_indices()?);
            assert_eq!(
                planner.budget.usage(Resource::Host)?.resident_bytes,
                full.as_csr()?.estimated_heap_bytes()
            );
            drop(full);
            assert!(matches!(
                planner.import(source, LoadMode::Full, &limited(full_cap - 1)),
                Err(Error::BudgetExceeded { .. })
            ));
            let mounted = planner.import(source, LoadMode::Auto, &limited(full_cap - 1))?;
            assert!(mounted.is_disk_scanned());
            let held = mounted.as_disk_catalog_arc();
            let cloned = mounted.clone();
            drop(mounted);
            drop(cloned);
            assert_eq!(planner.budget.usage(Resource::Host)?.resident_bytes, lazy);
            drop(held);
            assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
            assert!(
                planner
                    .import(source, LoadMode::Lazy, &limited(lazy_cap))?
                    .is_disk_scanned()
            );
            for mode in [LoadMode::Lazy, LoadMode::Auto] {
                assert!(
                    planner
                        .import(source, mode, &limited(lazy_cap - 1))
                        .is_err()
                );
            }
            let sample = PreflightOpts {
                probe: Probe::Sample(ProbeLimits {
                    max_bytes: input.index_bytes()? - 1,
                    ..Default::default()
                }),
                ..opts
            };
            let partial = planner.preflight_import(source, &sample)?;
            assert_eq!(partial.source_stats.stop, Some(StopReason::Bytes));
            assert!(partial.recommendation.is_none());
            assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        }
        fs::remove_dir_all(root)?;
    }
    Ok(())
}
