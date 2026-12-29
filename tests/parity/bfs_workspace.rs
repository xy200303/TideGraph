use std::{collections::VecDeque, fs, sync::Arc};
use tg_core::artifact::staging_dir;
use tidegraph::{
    self as tg, BatchOptions, Engine, Error, LoadMode, Resource, Result, VertexStorage,
};

fn reference(n: usize, edges: &[(u32, u32, f32)], directed: bool) -> Vec<u32> {
    let mut rows = vec![Vec::new(); n];
    for &(u, v, _) in edges {
        rows[u as usize].push(v);
        if !directed {
            rows[v as usize].push(u);
        }
    }
    let mut dist = vec![u32::MAX; n];
    let mut queue = VecDeque::from([0usize]);
    dist[0] = 0;
    while let Some(u) = queue.pop_front() {
        for &v in &rows[u] {
            let v = v as usize;
            if dist[v] == u32::MAX {
                dist[v] = dist[u] + 1;
                queue.push_back(v);
            }
        }
    }
    dist
}

fn compare(
    graph: &tg::Graph,
    options: BatchOptions,
    reference: &[u32],
) -> Result<tg::BfsExecution> {
    let mut cursor = 0;
    let stats = graph.bfs_batches(0, options, |start, batch| {
        assert_eq!(start, cursor);
        assert!(!batch.is_empty() && batch.len() <= 1024);
        cursor += batch.len();
        assert_eq!(batch, &reference[start..cursor]);
        Ok(())
    })?;
    assert_eq!(cursor, reference.len());
    assert_eq!(stats.output_batches, cursor.div_ceil(1024));
    assert_eq!(
        stats.work.visited_nodes,
        reference.iter().filter(|&&v| v != u32::MAX).count()
    );
    assert!(stats.work.chunk_cache_peak_bytes <= stats.plan.chunk_cache_limit_bytes);
    Ok(stats)
}

#[path = "bfs_pages.rs"]
mod pages;

#[test]
fn alternating_blocks_reuse_and_mask_parity() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    for directed in [false, true] {
        let mut edges = Vec::new();
        let n = 131;
        for i in 0..64u32 {
            edges.push((i, i + 64, 1.));
            edges.push((i + 64, i + 1, 2.));
        }
        edges.extend([(0, 0, 3.), (0, 64, 1.), (129, 130, 4.)]);
        let expected = reference(n, &edges, directed);
        let mem = tg::import_edges(Some(n), &edges, directed)?;
        let dir = root.join(if directed { "directed" } else { "symmetric" });
        mem.export_graphar(&dir, 64)?;
        let prefix = dir.join("ipc");
        mem.export_ipc(&prefix)?;
        let full = tg::import_ipc(&prefix, 64, LoadMode::Full)?;
        let direct = compare(&full, BatchOptions::default(), &expected)?;
        assert_eq!(direct.work.chunks_read, 0);
        assert_eq!(direct.plan.chunk_cache_limit_bytes, 0);
        assert_eq!(direct.plan.storage, VertexStorage::Resident);
        let mask = tg::encode_roaring(&(0..128).filter(|&u| u != 47).collect::<Vec<_>>())?;
        let masked = mem.bfs_roaring(0, &mask)?;
        let sub = mem.subgraph_roaring(&[0], 21, &mask)?;
        for disk in [
            tg::import_ipc(&prefix, 64, LoadMode::Lazy)?,
            tg::import_graphar(&dir, LoadMode::Lazy)?,
        ] {
            let without = compare(
                &disk,
                BatchOptions {
                    chunk_cache_limit_bytes: Some(0),
                    ..Default::default()
                },
                &expected,
            )?;
            let automatic = compare(&disk, BatchOptions::default(), &expected)?;
            assert!(automatic.plan.chunk_cache_on_backtrack);
            assert_eq!(automatic.work.chunks_read, 4);
            assert_eq!(
                automatic.work.chunks_read + automatic.work.chunk_cache_hits,
                without.work.chunks_read
            );
            let cached = compare(
                &disk,
                BatchOptions {
                    chunk_cache_limit_bytes: Some(65536),
                    ..Default::default()
                },
                &expected,
            )?;
            assert_eq!(cached.work.chunks_read, 2);
            assert!(cached.work.chunk_cache_hits > 0);
            assert_eq!(
                cached.work.chunks_read + cached.work.chunk_cache_hits,
                without.work.chunks_read
            );
            assert_eq!(without.work.chunk_cache_peak_bytes, 0);
            assert_eq!(disk.bfs_on(0, Engine::Cpu)?, expected);
            assert_eq!(disk.bfs_roaring(0, &mask)?, masked);
            let actual = disk.subgraph_roaring(&[0], 21, &mask)?;
            assert_eq!(actual.num_nodes(), sub.num_nodes());
            assert_eq!(actual.num_edges(), sub.num_edges());
            assert!(
                disk.explain_bfs_batches(
                    0,
                    BatchOptions {
                        engine: Some(Engine::Gpu),
                        ..Default::default()
                    }
                )
                .is_err()
            );
            assert!(
                disk.explain_bfs_batches(
                    0,
                    BatchOptions {
                        engine: Some(Engine::named("unavailable_mesh")),
                        ..Default::default()
                    }
                )
                .is_err()
            );
        }
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn one_frame_hub_spills_cancels_and_respects_worker_limits() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("hub");
    let scratch = root.join("scratch");
    fs::create_dir(&scratch)?;
    fs::write(scratch.join("sentinel"), b"keep")?;
    let n = 65539;
    let mut edges = vec![(0, 0, 1.), (0, 1, 1.), (65538, 0, 3.)];
    for v in 1..=600u32 {
        edges.push((0, v, 1.));
        edges.push((v, 2048 + v, 1.));
        edges.push((2048 + v, 65538, 2.));
        if v > 1 {
            edges.push((v, v & (v - 1), 1.));
        }
    }
    let expected = reference(n, &edges, true);
    let mem = tg::import_edges(Some(n), &edges, true)?;
    mem.export_ipc(&prefix)?;
    {
        let disk = tg::import_ipc(&prefix, 128, LoadMode::Lazy)?;
        let flat = compare(&disk, BatchOptions::default(), &expected)?;
        let usable = flat.plan.window_bytes + flat.plan.frontier_bytes + 13000;
        let opts = BatchOptions {
            host_limit_bytes: Some((usable * 5).div_ceil(4)),
            scratch_dir: Some(scratch.clone()),
            ..Default::default()
        };
        let stats = compare(&disk, opts.clone(), &expected)?;
        assert_eq!(stats.plan.storage, VertexStorage::Paged);
        assert_eq!(stats.plan.max_frames, 1);
        assert_eq!(stats.io.peak_frames, 1);
        assert!(stats.io.writes > 0 && stats.io.reads > 0);
        assert!(stats.plan.peak_host_bytes <= usable);
        assert!(stats.work.dense_levels > 0 && stats.work.sparse_levels > 0);
        assert!(matches!(
            mem.explain_bfs_batches(0, opts.clone()),
            Err(Error::BudgetExceeded {
                resource: Resource::Host,
                ..
            })
        ));
        let rejected = BatchOptions {
            scratch_limit_bytes: Some(0),
            ..opts.clone()
        };
        assert!(matches!(
            disk.bfs_batches(0, rejected, |_, _| panic!("unexpected delivery")),
            Err(Error::BudgetExceeded {
                resource: Resource::Scratch(0),
                ..
            })
        ));
        let budget = tg::ResourceBudget::new(
            "cancel",
            [(Resource::Host, 1 << 20), (Resource::Scratch(0), 1 << 20)],
        );
        let planner = tg::ExecutionPlanner::new(Arc::clone(&budget));
        let err =
            planner.run_bfs_batches(&disk, 0, opts, |_, _| Err(Error::Runtime("stop".into())));
        assert!(matches!(err, Err(Error::Runtime(reason)) if reason == "stop"));
        for resource in [Resource::Host, Resource::Scratch(0)] {
            let used = budget.usage(resource)?;
            assert_eq!(used.reserved_bytes, 0);
            assert_eq!(used.resident_bytes, 0);
        }
        assert!(budget.usage(Resource::Host)?.peak_bytes <= usable);
        assert_eq!(fs::read_dir(&scratch)?.count(), 1);
        assert_eq!(fs::read(scratch.join("sentinel"))?, b"keep");
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn concurrent_delivery_keeps_the_shared_worker_reservation() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("chain");
    let edges: Vec<_> = (0..255u32).map(|u| (u, u + 1, 1.)).collect();
    tg::import_edges(Some(256), &edges, true)?.export_ipc(&prefix)?;
    {
        let graph = tg::import_ipc(&prefix, 32, LoadMode::Lazy)?;
        let opts = BatchOptions {
            engine: Some(Engine::Cpu),
            ..Default::default()
        };
        let minimum = graph
            .explain_bfs_batches(0, opts.clone())?
            .minimum_host_bytes;
        let budget = tg::ResourceBudget::new(
            "one-job",
            [
                (Resource::Host, (minimum * 5).div_ceil(4)),
                (Resource::Scratch(0), 1 << 20),
            ],
        );
        let planner = tg::ExecutionPlanner::new(Arc::clone(&budget));
        let first = planner.run_bfs_batches(&graph, 0, opts.clone(), |_, values| {
            assert_eq!(values[255], 255);
            let held = budget.usage(Resource::Host)?;
            assert_eq!(held.reserved_bytes, size_of_val(values));
            assert_eq!(held.resident_bytes, size_of_val(values));
            assert!(held.reserved_bytes < minimum);
            let concurrent = std::thread::scope(|scope| {
                scope
                    .spawn(|| planner.run_bfs_batches(&graph, 0, opts.clone(), |_, _| Ok(())))
                    .join()
            });
            assert!(matches!(
                concurrent,
                Ok(Err(Error::BudgetExceeded {
                    resource: Resource::Host,
                    ..
                }))
            ));
            Ok(())
        })?;
        assert_eq!(first.work.chunk_cache_peak_bytes, 0);
        assert_eq!(first.work.chunks_read, 8);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        // Two live results plus one traversal fit, but two traversals do not.
        let distances = 256 * size_of::<u32>();
        let overlap = minimum + distances;
        assert!(overlap < minimum * 2);
        budget.set_limit(Resource::Host, Some((overlap * 5).div_ceil(4)))?;
        let mut first = planner.open_bfs_cursor(&graph, 0, opts.clone())?;
        let (_, held) = first
            .next_batch()?
            .ok_or_else(|| Error::Internal("missing first result".into()))?;
        let second = planner.open_bfs_cursor(&graph, 0, opts.clone())?;
        assert_eq!(held[255], 255);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, distances * 2);
        drop(second);
        assert_eq!(budget.usage(Resource::Host)?.resident_bytes, distances);
        drop(first);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        assert_eq!(budget.usage(Resource::Host)?.resident_bytes, 0);
        budget.set_limit(Resource::Host, Some(1 << 20))?;
        let next = planner.run_bfs_batches(&graph, 0, opts, |_, _| Ok(()))?;
        assert!(next.plan.chunk_cache_on_backtrack);
        assert_eq!(next.work.chunk_cache_peak_bytes, 0);
        assert_eq!(next.work.chunks_read, 8);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn paged_cursor_releases_the_graph_window_before_delivery() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("snapshot");
    let scratch = staging_dir(&root)?;
    tg::import_edges(Some(8193), &[(0, 2048, 1.), (2048, 8192, 1.)], true)?.export_ipc(&prefix)?;
    {
        let graph = tg::import_ipc(&prefix, 128, LoadMode::Lazy)?;
        let budget = tg::ResourceBudget::new(
            "paged-result",
            [(Resource::Host, 20_000), (Resource::Scratch(0), 1 << 20)],
        );
        let planner = tg::ExecutionPlanner::new(Arc::clone(&budget));
        let options = BatchOptions {
            engine: Some(Engine::Cpu),
            scratch_dir: Some(scratch.clone()),
            chunk_cache_limit_bytes: Some(0),
            ..Default::default()
        };
        let plan = planner.explain_bfs_batches(&graph, 0, options.clone())?;
        assert_eq!(plan.storage, VertexStorage::Paged);
        assert_eq!(plan.max_frames, 1);
        let token = options.cancellation.clone();
        let mut cursor = planner.open_bfs_cursor(&graph, 0, options)?;
        let host = budget.usage(Resource::Host)?;
        assert_eq!(
            host.reserved_bytes,
            plan.minimum_host_bytes - plan.frontier_bytes - plan.window_bytes
        );
        assert_eq!(host.resident_bytes, host.reserved_bytes);
        assert_eq!(
            budget.usage(Resource::Scratch(0))?.reserved_bytes,
            plan.scratch_bytes
        );
        let (_, page) = cursor
            .next_batch()?
            .ok_or_else(|| Error::Internal("missing distance page".into()))?;
        token.cancel();
        assert_eq!(page[0], 0);
        assert!(matches!(cursor.next_batch(), Err(Error::Cancelled)));
        assert!(cursor.report().is_err());
        drop(cursor);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
        assert_eq!(fs::read_dir(&scratch)?.count(), 0);
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn cancelling_one_paged_reader_keeps_a_second_source_live() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let scratch = staging_dir(&root)?;
    let prefix = root.join("two-starts");
    let edges = [
        (0, 2048, 1.),
        (6, 4096, 1.),
        (2048, 8192, 1.),
        (4096, 8192, 1.),
    ];
    let nodes = 8193;
    tg::import_edges(Some(nodes), &edges, true)?.export_ipc(&prefix)?;
    {
        let graph = tg::import_ipc(&prefix, 128, LoadMode::Lazy)?;
        let budget = tg::ResourceBudget::new(
            "overlapping-readers",
            [(Resource::Host, 50_000), (Resource::Scratch(0), 1 << 20)],
        );
        let planner = tg::ExecutionPlanner::new(Arc::clone(&budget));
        let options = || BatchOptions {
            engine: Some(Engine::Cpu),
            host_limit_bytes: Some(20_000),
            scratch_dir: Some(scratch.clone()),
            ..Default::default()
        };
        let left = options();
        let cancel = left.cancellation.clone();
        // Both callbacks must own a different live page at the moment of
        // cancellation. A dropped channel also wakes a peer on test failure.
        let (ready, started) = std::sync::mpsc::channel();
        let (resume, paused) = std::sync::mpsc::channel();
        std::thread::scope(|scope| -> Result<()> {
            let worker = &planner;
            let shared = &graph;
            let first = scope.spawn(move || {
                worker.run_bfs_batches(shared, 0, left, |first, batch| {
                    assert_eq!(first, 0);
                    ready.send(()).map_err(|e| Error::Runtime(e.to_string()))?;
                    paused.recv().map_err(|e| Error::Runtime(e.to_string()))?;
                    assert_eq!((batch[0], batch[6]), (0, u32::MAX));
                    Ok(())
                })
            });
            started.recv().map_err(|e| Error::Runtime(e.to_string()))?;
            let mut seen = 0;
            let report = planner.run_bfs_batches(&graph, 6, options(), move |first, values| {
                if first == 0 {
                    cancel.cancel();
                    resume.send(()).map_err(|e| Error::Runtime(e.to_string()))?;
                }
                assert_eq!(first, seen);
                for &value in values {
                    let expected = match seen {
                        6 => 0,
                        4096 => 1,
                        8192 => 2,
                        _ => u32::MAX,
                    };
                    assert_eq!(value, expected);
                    seen += 1;
                }
                Ok(())
            })?;
            assert_eq!(report.output_batches, 9);
            assert_eq!(report.io.peak_frames, 1);
            assert!(matches!(first.join(), Ok(Err(Error::Cancelled))));
            Ok(())
        })?;
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
        assert_eq!(fs::read_dir(&scratch)?.count(), 0);
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn pinned_versions_cross_compaction_and_recovery_without_changing_bfs() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let cluster = tg::register_inproc_cluster(3, Some("w6-snapshot-inproc"))?;
    let mut engines = vec![cluster.engine()];
    #[cfg(feature = "flight")]
    let mut workers = (0..3)
        .map(|_| tg::WorkerServer::spawn("127.0.0.1:0", Engine::Cpu))
        .collect::<Result<Vec<_>>>()?;
    #[cfg(feature = "flight")]
    let remote = {
        let hosts = workers.iter().map(|w| w.local_addr().to_string()).collect();
        let remote = tg::connect_cluster(hosts, Some("w6-snapshot-flight"))?;
        remote.ping_all()?;
        engines.push(remote.engine());
        remote
    };
    if tg::has_gpu_backend() {
        engines.push(Engine::Gpu);
    }
    for n in [8, 1032] {
        let mut edges = vec![
            (0, 1, 1.),
            (0, 2, 1.),
            (1, 3, 1.),
            (1, 4, 1.),
            (2, 3, 1.),
            (2, 4, 1.),
            (3, 5, 1.),
            (4, 5, 1.),
            (5, 5, 1.),
            (6, 0, 1.),
        ];
        if n > 8 {
            // Keep the eight-node distances, add a hub and a decreasing fanout tail.
            for u in 8..n as u32 {
                edges.push((0, u, 1.));
                for k in 1..=(1024 / (u - 7)).min(16) {
                    edges.push((u, 8 + (u - 8 + k) % 1024, 1.));
                }
            }
            edges.push((0, 1, 2.));
        }
        let original = reference(n, &edges, true);
        assert_eq!(original[5], 3);
        let typed: Vec<_> = edges
            .iter()
            .enumerate()
            .map(|(i, &(u, v, w))| (u, v, w, 1, i as i64 + 1))
            .collect();
        let base = tg::CsrGraph::from_typed_edges(Some(n), &typed, None, true)?;
        let manager = tg::SpaceManager::new(root.join(n.to_string()), None, 1, 60_000);
        manager.mount_space("versions", base, 1, None, None)?;
        let sp = manager.get_or_wake_space("versions")?;
        let old = sp.load();
        let shortcut = tg::DeltaEdgeRecord {
            src: 2,
            dst: 5,
            weight: 1.,
            timestamp_ms: Some(123),
            edge_type: 2,
            edge_seq_id: 7000,
        };
        let v2 = sp.apply_delta(2, &[shortcut], &[], &[], None)?;
        let mut expected_edges = edges.clone();
        expected_edges.push((2, 5, 1.));
        let current = reference(n, &expected_edges, true);
        assert_eq!(current[5], 2);
        let check = |snap: &tg::GraphSnapshot, expected: &[u32]| -> Result<()> {
            let csr = snap.materialize_csr_arc()?;
            let graph = tg::Graph::from_csr_arc(Arc::clone(&csr));
            assert_eq!(graph.bfs_on(0, Engine::Cpu)?, expected);
            if n > 8 {
                assert!(csr.cached_incoming_csc().is_some());
            }
            compare(&graph, BatchOptions::default(), expected)?;
            for engine in &engines {
                assert_eq!(graph.bfs_on(0, engine.clone())?, expected);
            }
            Ok(())
        };
        check(&old, &original)?;
        check(&v2, &current)?;
        if n > 8 {
            let v3 = sp.remove_edges_by_id(
                &v2,
                3,
                &[tg::EdgeIdentity {
                    src: 0,
                    dst: 1,
                    edge_seq_id: typed.len() as i64,
                }],
            )?;
            assert_eq!(v3.edge_counts().entries, edges.len());
            assert_eq!(v2.edge_counts().entries, edges.len() + 1);
            check(&v3, &current)?;
        }
        let path = root.join(format!("v-{n}"));
        let (merged, _) = sp.compact(false, 0.5, 1, None, Some(&path))?;
        assert_eq!(
            merged.edge_counts().entries,
            if n == 8 { 11 } else { edges.len() }
        );
        let lazy = tg::import_ipc(&path, 3, LoadMode::Lazy)?;
        assert_eq!(lazy.bfs_on(0, Engine::Cpu)?, current);
        assert!(
            compare(&lazy, BatchOptions::default(), &current)?
                .work
                .chunks_read
                > 0
        );
        assert!(manager.hibernate_space("versions")?);
        let recovered = manager.get_or_wake_space("versions")?.load();
        check(&recovered, &current)?;
        check(&old, &original)?;
    }
    cluster.unregister();
    #[cfg(feature = "flight")]
    {
        remote.unregister();
        for w in &mut workers {
            w.shutdown();
        }
    }
    fs::remove_dir_all(root)?;
    Ok(())
}
