use std::{collections::VecDeque, fs, sync::Arc};
use tg_core::artifact::staging_dir;
use tidegraph::{
    self as tg, BatchOptions, Engine, Error, LoadMode, Resource, Result, VertexStorage,
};

// Independent undirected flood fill. IDs follow the first unvisited node.
fn reference(n: usize, edges: &[(u32, u32, f32)]) -> (Vec<u32>, usize) {
    let mut neighbors = vec![Vec::new(); n];
    for &(u, v, _) in edges {
        neighbors[u as usize].push(v as usize);
        neighbors[v as usize].push(u as usize);
    }
    let mut labels = vec![u32::MAX; n];
    let mut queue = VecDeque::new();
    let mut next = 0;
    for seed in 0..n {
        if labels[seed] != u32::MAX {
            continue;
        }
        queue.push_back(seed);
        labels[seed] = next;
        while let Some(u) = queue.pop_front() {
            for &v in &neighbors[u] {
                if labels[v] == u32::MAX {
                    labels[v] = next;
                    queue.push_back(v);
                }
            }
        }
        next += 1;
    }
    (labels, next as usize)
}

fn compare(
    graph: &tg::Graph,
    opts: BatchOptions,
    expected: &(Vec<u32>, usize),
) -> Result<tg::wcc::Execution> {
    let plan = graph.explain_wcc_batches(opts.clone())?;
    let mut next = 0;
    let report = graph.wcc_batches(opts, |first, values| {
        assert_eq!(first, next);
        next += values.len();
        assert_eq!(values, &expected.0[first..next]);
        Ok(())
    })?;
    assert_eq!(next, graph.num_nodes());
    assert_eq!(report.output_batches, next.div_ceil(1024));
    assert_eq!(report.plan.binding, plan.binding);
    assert_eq!(report.work.components, expected.1);
    assert_eq!(report.work.entries, graph.num_edges());
    Ok(report)
}

fn cap(usable: usize) -> usize {
    (usable * 5).div_ceil(4)
}

#[test]
fn graphar_and_ipc_hub_spans_both_pointer_and_edge_pages_without_reassembly() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let scratch = staging_dir(&root)?;
    let dir = root.join("edges");
    let n = 65_573;
    let mut edges = vec![(0, 1, 0.5)];
    for v in 0..65_540 {
        edges.push((2, v, (v % 7) as f32));
    }
    for rank in 1..=32 {
        for v in 0..128 / rank {
            edges.push((32_765 + rank, v, 0.25));
        }
    }
    edges.extend([(65_567, 65_568, 0.75), (65_567, 65_568, 0.5)]);
    let expected = reference(n, &edges);
    let m = edges.len();
    let graph = tg::import_edges(Some(n), &edges, true)?;
    let csr = graph
        .as_csr()?
        .clone()
        .with_edge_types(Some((0..m).map(|i| (i % 11) as u16).collect()))?
        .with_edge_seq_ids(Some((0..m as i64).collect()))?
        .with_timestamps_ms(Some((0..m as i64).map(|v| 1000 - v).collect()))?;
    tg_core::export_graph_graphar(&csr, &dir, n)?;
    let prefix = root.join("mapped");
    tg_core::export_graph_ipc(&csr, &prefix)?;
    for disk in [
        tg::import_graphar(&dir, LoadMode::Lazy)?,
        tg::import_ipc(&prefix, 40_000, LoadMode::Lazy)?,
    ] {
        let catalog = disk
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("missing disk graph".into()))?;
        let scan = catalog.edge_scan();
        assert_eq!(scan.page_entries(), Some(32_768));
        let token = tg::CancellationToken::default();
        let mut calls = 0;
        let cancelled = scan.for_each_page(&token, |_| {
            calls += 1;
            token.cancel();
            Ok(())
        });
        assert!(matches!(cancelled, Err(Error::Cancelled)));
        assert_eq!(calls, 1);
        let mut visited = 0;
        let mut hub_pages = 0;
        let pages = scan.for_each_page(&Default::default(), |page| {
            assert_eq!(page.indptr.first(), Some(&0));
            assert_eq!(page.indptr.last(), Some(&(page.indices.len() as i64)));
            assert!(page.indices.len() <= 32_768);
            for (row, span) in page.indptr.windows(2).enumerate() {
                let u = page.start_node + row;
                if u == 2 && span[0] < span[1] {
                    hub_pages += 1;
                }
                for i in span[0] as usize..span[1] as usize {
                    assert!(
                        csr.indptr[u] <= visited as i64 && (visited as i64) < csr.indptr[u + 1]
                    );
                    assert_eq!(page.indices[i], csr.indices[visited]);
                    assert_eq!(page.weights[i], csr.weights[visited]);
                    assert_eq!(
                        page.edge_types
                            .ok_or_else(|| Error::Internal("missing edge_types".into()))?[i],
                        (visited % 11) as u16
                    );
                    assert_eq!(
                        page.edge_seq_ids
                            .ok_or_else(|| Error::Internal("missing edge_seq_ids".into()))?[i],
                        visited as i64
                    );
                    assert_eq!(
                        page.timestamps_ms
                            .ok_or_else(|| Error::Internal("missing timestamps_ms".into()))?[i],
                        1000 - visited as i64
                    );
                    visited += 1;
                }
            }
            Ok(())
        })?;
        assert_eq!(hub_pages, 3);
        assert_eq!(visited, m);
        let (ids, weights) = disk.neighbors(2)?;
        assert_eq!(ids, &csr.indices[1..65_541]);
        assert_eq!(weights, &csr.weights[1..65_541]);
        assert_eq!(disk.weighted_degree(2)?, csr.weighted_degree(2)?);
        assert_eq!(disk.edge_weight(2, 65_539)?, Some(weights[65_539]));
        assert_eq!(disk.edge_timestamp_ms(2, 65_539)?, Some(1000 - 65_540));
        assert_eq!(
            disk.edge_timestamp_ms(65_567, 65_568)?,
            Some(1000 - (m as i64 - 2))
        );
        assert_eq!(disk.neighbors(n - 1)?, (Vec::new(), Vec::new()));
        for (usable, state) in [
            (n * 4 + 65_536, VertexStorage::Resident),
            (98_304, VertexStorage::Paged),
        ] {
            let options = BatchOptions {
                engine: Some(Engine::Cpu),
                host_limit_bytes: Some(cap(usable)),
                scratch_dir: Some(scratch.clone()),
                ..Default::default()
            };
            let run = compare(&disk, options, &expected)?;
            assert_eq!(run.plan.storage, state);
            assert_eq!(run.work.chunks_read, catalog.num_chunks);
            assert!(run.work.pages_read > pages);
            assert!(run.plan.edge_page_entries.is_some_and(|size| size < 32_768));
            assert!(run.plan.peak_host_bytes <= usable);
            assert!(usable < catalog.single_window_bytes()?);
            eprintln!(
                "WCC {state:?} pages={} page_entries={:?} window={} peak={} full_window={}",
                run.work.pages_read,
                run.plan.edge_page_entries,
                run.plan.window_bytes,
                run.plan.peak_host_bytes,
                catalog.single_window_bytes()?
            );
            assert_eq!(fs::read_dir(&scratch)?.count(), 0);
        }
    }
    // Replace only the adjacency with a valid shorter Parquet file. The
    // source row that spans three pages still fits, the last row does not.
    let bad = root.join("short");
    let shorter = tg::import_edges(Some(n), &edges[..m - 1], true)?
        .as_csr()?
        .clone()
        .with_edge_types(Some(vec![0; m - 1]))?
        .with_edge_seq_ids(Some((0..m as i64 - 1).collect()))?
        .with_timestamps_ms(Some(vec![0; m - 1]))?;
    tg_core::export_graph_graphar(&shorter, &bad, n)?;
    let adj = "edge/node_sim_node/ordered_by_source/adj_list/chunk0.parquet";
    fs::copy(bad.join(adj), dir.join(adj))?;
    let broken = tg::import_graphar(&dir, LoadMode::Lazy)?;
    let mut delivered = false;
    let result = broken.wcc_batches(
        BatchOptions {
            engine: Some(Engine::Cpu),
            host_limit_bytes: Some(cap(98_304)),
            scratch_dir: Some(scratch.clone()),
            ..Default::default()
        },
        |_, _| {
            delivered = true;
            Ok(())
        },
    );
    assert!(matches!(result, Err(Error::InvalidArgument(_))));
    assert!(!delivered);
    assert_eq!(fs::read_dir(&scratch)?.count(), 0);
    drop(broken);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn hub_isolates_parallel_arcs_and_cross_page_hooks_match_flood_fill() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let scratch = staging_dir(&root)?;
    fs::write(scratch.join("sentinel"), b"keep")?;
    let n = 8195;
    let mut edges = vec![
        (3, 3, 1.),
        (12, 13, 2.),
        (12, 13, 3.),
        (8194, 4097, 1.),
        (4097, 2981, 1.),
        (2981, 11, 1.),
        (3022, 4097, 1.),
    ];
    for v in 32..800u32 {
        edges.push((5, v, 1.));
        edges.push((v, v & (v - 1), 2.));
        if v % 32 == 0 {
            edges.push((v + 1024, v, 1.));
        }
    }
    for v in 5100..5900u32 {
        edges.push((v, v - 1, 1.));
    }
    let expected = reference(n, &edges);
    for directed in [false, true] {
        let resident = tg::import_edges(Some(n), &edges, directed)?;
        let opts = BatchOptions {
            engine: Some(Engine::Cpu),
            ..Default::default()
        };
        let stats = compare(&resident, opts.clone(), &expected)?;
        assert_eq!(stats.plan.binding.kernel, "wcc_cpu_rayon");
        assert_eq!(stats.plan.peak_host_bytes, 4 * n);
        assert_eq!(resident.wcc_on(Engine::Cpu)?, expected.0);
        let dir = root.join(if directed { "directed" } else { "symmetric" });
        resident.export_graphar(&dir, 256)?;
        let prefix = dir.join("ipc");
        resident.export_ipc(&prefix)?;
        for disk in [
            tg::import_ipc(&prefix, 256, LoadMode::Lazy)?,
            tg::import_graphar(&dir, LoadMode::Lazy)?,
        ] {
            let prefetch = compare(&disk, opts.clone(), &expected)?;
            assert_eq!(prefetch.plan.binding.kernel, "wcc_ooc_prefetch");
            assert_eq!(prefetch.work.chunks_read, n.div_ceil(256));
            assert_eq!(disk.wcc_on(Engine::Cpu)?, expected.0);
            let window = prefetch.plan.window_bytes / 2;
            let single = compare(
                &disk,
                BatchOptions {
                    host_limit_bytes: Some(cap(window + 4 * n)),
                    ..opts.clone()
                },
                &expected,
            )?;
            assert_eq!(single.plan.binding.kernel, "wcc_ooc_stream");
            assert_eq!(single.io.writes, 0);
            let paged = BatchOptions {
                host_limit_bytes: Some(cap(window + 17_000)),
                scratch_dir: Some(scratch.clone()),
                ..opts.clone()
            };
            let stats = compare(&disk, paged.clone(), &expected)?;
            assert_eq!(stats.plan.binding.kernel, "wcc_ooc_paged");
            assert_eq!(stats.plan.storage, VertexStorage::Paged);
            assert_eq!(stats.io.peak_frames, 1);
            assert!(stats.io.writes > 0 && stats.io.reads > 0);
            assert_eq!(stats.work.chunks_read, n.div_ceil(256));
            assert!(stats.plan.peak_host_bytes <= window + 17_000);
            let blocked = BatchOptions {
                scratch_limit_bytes: Some(0),
                ..paged
            };
            assert!(matches!(
                disk.wcc_cursor(blocked),
                Err(Error::BudgetExceeded {
                    resource: Resource::Scratch(0),
                    ..
                })
            ));
            assert_eq!(fs::read_dir(&scratch)?.count(), 1);
        }
    }
    assert_eq!(fs::read(scratch.join("sentinel"))?, b"keep");
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn concurrent_outputs_hold_only_their_own_column_and_cancel_releases_pages() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("isolates");
    let scratch = staging_dir(&root)?;
    let n = 8193;
    let graph = tg::import_edges(Some(n), &[(8192, 0, 1.)], true)?;
    let budget = tg::ResourceBudget::new(
        "wcc",
        [
            (Resource::Host, cap(4 * n)),
            (Resource::Scratch(0), 1 << 20),
        ],
    );
    let planner = tg::ExecutionPlanner::new(Arc::clone(&budget));
    let held = planner.open_wcc_cursor(&graph, Default::default())?;
    assert_eq!(budget.usage(Resource::Host)?.resident_bytes, 4 * n);
    assert!(matches!(
        planner.open_wcc_cursor(&graph, Default::default()),
        Err(Error::BudgetExceeded { .. })
    ));
    drop(held);
    assert_eq!(budget.usage(Resource::Host)?.resident_bytes, 0);
    graph.export_ipc(&prefix)?;
    let disk = tg::import_ipc(&prefix, 128, LoadMode::Lazy)?;
    let options = BatchOptions {
        host_limit_bytes: Some(23000),
        scratch_dir: Some(scratch.clone()),
        ..Default::default()
    };
    let stop = options.cancellation.clone();
    let mut cursor = planner.open_wcc_cursor(&disk, options.clone())?;
    assert!(cursor.report().is_err());
    assert!(cursor.next_batch()?.is_some());
    stop.cancel();
    assert!(matches!(cursor.next_batch(), Err(Error::Cancelled)));
    drop(cursor);
    assert!(matches!(
        planner.open_wcc_cursor(&disk, options),
        Err(Error::Cancelled)
    ));
    let failure = planner.run_wcc_batches(
        &disk,
        BatchOptions {
            host_limit_bytes: Some(23000),
            scratch_dir: Some(scratch.clone()),
            ..Default::default()
        },
        |_, _| Err(Error::Runtime("stop".into())),
    );
    assert!(matches!(failure,Err(Error::Runtime(reason)) if reason=="stop"));
    for r in [Resource::Host, Resource::Scratch(0)] {
        assert_eq!(budget.usage(r)?.reserved_bytes, 0);
        assert_eq!(budget.usage(r)?.resident_bytes, 0);
    }
    assert_eq!(fs::read_dir(&scratch)?.count(), 0);
    drop(disk);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn high_degree_parent_is_read_once_across_output_pages() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("hub");
    let n = 8195;
    let edges: Vec<_> = (1..n as u32).step_by(8).map(|u| (u, 0, 1.)).collect();
    let expected = reference(n, &edges);
    tg::import_edges(Some(n), &edges, true)?.export_ipc(&prefix)?;
    let disk = tg::import_ipc(&prefix, 128, LoadMode::Lazy)?;
    let opts = BatchOptions {
        host_limit_bytes: Some(23000),
        ..Default::default()
    };
    let stats = compare(&disk, opts, &expected)?;
    let pages = n.div_ceil(1024) as u64;
    assert_eq!(stats.io.peak_frames, 1);
    // One scan of parents to compact and one of labels to deliver.
    assert_eq!(stats.io.reads, 2 * pages);
    assert_eq!(stats.io.writes, 2 * pages);
    drop(disk);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn empty_no_callback_and_explicit_unsupported_route() -> Result<()> {
    let graph = tg::import_edges(Some(0), &[], true)?;
    let stats = graph.wcc_batches(Default::default(), |_, _| panic!("unexpected rows"))?;
    assert_eq!((stats.output_batches, stats.work.components), (0, 0));
    let graph = tg::import_edges(Some(1), &[(0, 0, 1.)], false)?;
    assert!(matches!(
        graph.wcc_cursor(BatchOptions {
            engine: Some(Engine::Gpu),
            ..Default::default()
        }),
        Err(Error::BackendUnsupported { .. } | Error::BackendNotAvailable { .. })
    ));
    assert!(matches!(
        graph.wcc_cursor(BatchOptions {
            host_limit_bytes: Some(0),
            ..Default::default()
        }),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(graph.wcc()?, [0]);
    Ok(())
}
