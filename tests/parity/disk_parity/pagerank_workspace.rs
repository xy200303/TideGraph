use std::{fs, sync::Arc};
use tg_core::artifact::staging_dir;
use tidegraph::{
    self as tg, BatchOptions, Engine, Error, LoadMode, PageRankParams, PageRankStorage, Resource,
    Result,
};

type Edge = (u32, u32, f32);

// A separate, destination-oriented implementation with explicit duplicate edges.
// Neither the input CSR order nor the production traversal is reused.
fn reference(
    nodes: usize,
    edges: &[Edge],
    directed: bool,
    params: PageRankParams,
) -> (Vec<f32>, f32, u32) {
    let mut incoming = vec![Vec::new(); nodes];
    let mut degree = vec![0.0; nodes];
    for &(u, v, w) in edges {
        let (u, v, w) = (u as usize, v as usize, f64::from(w));
        incoming[v].push((u, w));
        degree[u] += w;
        if !directed && u != v {
            incoming[u].push((v, w));
            degree[v] += w;
        }
    }
    let mut rank = vec![1.0 / nodes as f32; nodes];
    let mut residual = 0.0;
    for i in 1..=params.max_iters {
        let dangling: f64 = (0..nodes)
            .filter(|&u| degree[u] == 0.0)
            .map(|u| f64::from(rank[u]))
            .sum();
        let a = f64::from(params.alpha);
        let mut next = vec![0.0; nodes];
        for (v, edges) in incoming.iter().enumerate() {
            let mut sum = 0.0;
            for &(u, w) in edges {
                if degree[u] != 0.0 {
                    sum += f64::from(rank[u]) * w / degree[u];
                }
            }
            next[v] = ((1.0 - a) / nodes as f64 + a * (sum + dangling / nodes as f64)) as f32;
        }
        residual = rank
            .iter()
            .zip(&next)
            .map(|(&x, &y)| f64::from((x - y).abs()))
            .sum::<f64>() as f32;
        rank = next;
        if residual <= params.tol_l1 {
            return (rank, residual, i);
        }
    }
    (rank, residual, params.max_iters)
}

fn compare(
    graph: &tg::Graph,
    params: PageRankParams,
    opts: BatchOptions,
    expected: &(Vec<f32>, f32, u32),
) -> Result<tg::PageRankExecution> {
    let mut count = 0;
    let report = graph.pagerank_batches(params, opts, |first, values| {
        assert_eq!(first, count);
        assert!(!values.is_empty() && values.len() <= tg::PAGE_NODES);
        for &v in values {
            assert!(
                (v - expected.0[count]).abs() < 1e-7,
                "node {count}: {v} vs {}",
                expected.0[count]
            );
            count += 1;
        }
        Ok(())
    })?;
    assert_eq!(count, graph.num_nodes());
    assert_eq!(report.output_batches, count.div_ceil(tg::PAGE_NODES));
    assert_eq!(report.work.iterations, expected.2);
    assert!((report.work.residual_l1 - expected.1).abs() < 1e-6);
    assert_eq!(report.work.converged, expected.1 <= params.tol_l1);
    assert!((report.work.score_sum - 1.).abs() < 1e-6);
    assert_eq!(
        report.work.edges_scanned,
        graph.num_edges() as u64 * u64::from(expected.2)
    );
    assert!(report.work.chunk_cache_peak_bytes <= report.plan.chunk_cache_limit_bytes);
    Ok(report)
}

fn fixture() -> Vec<Edge> {
    let mut edges = vec![
        (0, 0, 2.),
        (0, 6, 1.),
        (0, 6, 2.),
        (6, 8192, 1.),
        (8192, 1, 0.),
        (3000, 2, 1.),
    ];
    for u in 1..=4096u32 {
        edges.push((u, u & (u - 1), 1.));
    }
    for page in 1..=8 {
        edges.push((0, page * 1024, 2.));
        edges.push((page * 1024, 0, 1.));
    }
    edges
}

fn opts(cap: usize, scratch: &std::path::Path) -> BatchOptions {
    BatchOptions {
        engine: Some(Engine::Cpu),
        host_limit_bytes: Some((cap * 5).div_ceil(4)),
        chunk_cache_limit_bytes: Some(0),
        scratch_dir: Some(scratch.to_owned()),
        ..Default::default()
    }
}

#[test]
fn weighted_rounds_match_pull_on_all_state_layouts() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let scratch = staging_dir(&root)?;
    let n = 8193;
    let edges = fixture();
    let params = PageRankParams {
        max_iters: 4,
        tol_l1: 0.,
        ..Default::default()
    };
    for directed in [true, false] {
        let expected = reference(n, &edges, directed, params);
        let mem = tg::import_edges(Some(n), &edges, directed)?;
        let cpu = compare(&mem, params, BatchOptions::default(), &expected)?;
        assert_eq!(cpu.plan.binding.kernel, "pagerank_push_cpu");
        assert_eq!(cpu.plan.minimum_host_bytes, 12 * n);
        assert!(matches!(
            mem.explain_pagerank_batches(params, opts(12 * n - 1, &scratch)),
            Err(Error::BudgetExceeded { .. })
        ));
        let dir = root.join(if directed { "directed" } else { "undirected" });
        mem.export_graphar(&dir, 512)?;
        let prefix = dir.join("ipc");
        mem.export_ipc(&prefix)?;
        for graph in [
            tg::import_ipc(&prefix, 512, LoadMode::Lazy)?,
            tg::import_graphar(&dir, LoadMode::Lazy)?,
        ] {
            let direct =
                graph.pagerank_on(params.alpha, params.max_iters, params.tol_l1, Engine::Cpu)?;
            for (&a, &b) in direct.scores.iter().zip(&expected.0) {
                assert!((a - b).abs() < 1e-7);
            }
            let cached = compare(&graph, params, BatchOptions::default(), &expected)?;
            assert_eq!(cached.plan.storage, PageRankStorage::Resident);
            assert_eq!(cached.work.chunks_read, 17);
            assert_eq!(cached.work.chunk_cache_hits, 51);
            let window = cached.plan.window_bytes;
            let flat = compare(&graph, params, opts(window + 12 * n, &scratch), &expected)?;
            assert_eq!(flat.work.chunks_read, 68);
            assert_eq!(flat.work.chunk_cache_hits, 0);
            let hybrid = compare(&graph, params, opts(8 * n + 13000, &scratch), &expected)?;
            assert_eq!(hybrid.plan.storage, PageRankStorage::PagedScores);
            assert_eq!(hybrid.io.peak_frames, 1);
            assert!(hybrid.io.reads > 0 && hybrid.io.writes > 0);
            assert_eq!(hybrid.work.accumulator_io.writes, 0);
            let both = compare(&graph, params, opts(38000, &scratch), &expected)?;
            assert_eq!(both.plan.storage, PageRankStorage::Paged);
            assert_eq!(both.io.peak_frames, 1);
            assert_eq!(both.work.accumulator_io.peak_frames, 1);
            assert!(both.work.accumulator_io.writes > 0 && both.work.accumulator_io.reads > 0);
            assert_eq!(
                both.work.accumulator_io.written_bytes,
                both.work.accumulator_io.writes * 8192
            );
            assert!(both.plan.peak_host_bytes <= 38000);
            assert_eq!(both.plan.scratch_bytes, 9 * 1024 * 12);
            assert_eq!(fs::read_dir(&scratch)?.count(), 0);
        }
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn weighted_hubs_cross_pages_and_parquet_row_groups() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let scratch = staging_dir(&root)?;
    let n = 8193;
    let mut edges = vec![(2, 17, 1.), (2, 12, 3.), (4095, 0, 2.)];
    for u in [17, 19, 20, 4111] {
        let count = if u == 17 { 33001 } else { 371 };
        for i in 0..count {
            // Nonuniform weights, repeated destinations and an all-zero
            // source. Several split rows share a decoder and then change chunks.
            let w = if u == 19 { 0.0 } else { (i % 7 + 1) as f32 };
            edges.push((u, (i % 100) + 10, w));
        }
    }
    let params = PageRankParams {
        alpha: 0.75,
        max_iters: 3,
        tol_l1: 0.,
    };
    let expected = reference(n, &edges, true, params);
    let mem = tg::import_edges(Some(n), &edges, true)?;
    let dir = root.join("ga");
    let prefix = root.join("ipc");
    mem.export_graphar(&dir, 4096)?;
    mem.export_ipc(&prefix)?;
    let seeds = [17, 17, 19, 20, 4111, 8192];
    for catalog in [
        tg_core::DiskGraphCatalog::scan_ipc(&prefix, 4096)?,
        tg_core::DiskGraphCatalog::scan_graphar(&dir)?,
    ] {
        let budget = tg::ResourceBudget::new(
            "rank",
            [(Resource::Host, 1 << 24), (Resource::Scratch(0), 1 << 20)],
        );
        let graph = tg::Graph::from_catalog(catalog.retain_mount(
            budget.reserve(&[(Resource::Host, 1)])?,
            1,
            budget.clone(),
        )?);
        let ppr = graph
            .ppr_on(&seeds, 0.75, 3, 0., Engine::Cpu)?
            .scores
            .into_vec();
        let rank = graph
            .pagerank_on(0.75, 3, 0., Engine::Cpu)?
            .scores
            .into_vec();
        for (cap, layout) in [
            (12 * n + 1024, PageRankStorage::Resident),
            (8 * n + 13_200, PageRankStorage::PagedScores),
            (38_000, PageRankStorage::Paged),
        ] {
            let mut options = opts(cap, &scratch);
            if layout == PageRankStorage::Resident {
                options.scratch_limit_bytes = Some(0);
            }
            let report = compare(&graph, params, options, &expected)?;
            assert_eq!(report.plan.binding.contract_version, 3);
            assert_eq!(report.plan.storage, layout);
            assert!(report.plan.peak_host_bytes <= cap);
            assert!(report.plan.edge_page_entries.is_some_and(|n| n <= 64));
            assert!(report.work.weights_read_ahead > 3 * 32_768);
            assert!(report.work.weights_read_ahead < report.work.edges_scanned);
            assert!(report.work.edge_pages_read > report.work.chunks_read);
            assert_eq!(report.plan.chunk_cache_limit_bytes, 0);
            assert_eq!(fs::read_dir(&scratch)?.count(), 0);
            assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 1);
        }
        budget.set_limit(Resource::Host, Some(((12 * n + 1025) * 5).div_ceil(4)))?;
        assert_eq!(graph.ppr_on(&seeds, 0.75, 3, 0., Engine::Cpu)?.scores, ppr);
        assert_eq!(graph.pagerank_on(0.75, 3, 0., Engine::Cpu)?.scores, rank);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 1);
        drop(graph);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn invalid_cross_page_suffix_never_delivers_a_partial_result() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let mut edges = vec![(0, 1, 1.); 1000];
    edges.push((0, 2, -1.));
    let graph = tg::import_edges(Some(3), &edges, true)?;
    graph.export_graphar(&root.join("ga"), 3)?;
    graph.export_ipc(&root.join("ipc"))?;
    for disk in [
        tg::import_graphar(&root.join("ga"), LoadMode::Lazy)?,
        tg::import_ipc(&root.join("ipc"), 3, LoadMode::Lazy)?,
    ] {
        let options = opts(512, &root);
        let plan = disk.explain_pagerank_batches(Default::default(), options.clone())?;
        assert!(plan.edge_page_entries.is_some());
        assert!(
            matches!(disk.pagerank_batches(Default::default(), options, |_,_| panic!("invalid result")),
            Err(Error::InvalidArgument(msg)) if msg.contains("non-negative"))
        );
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn delivery_owns_only_scores_and_aborts_cleanly() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let scratch = staging_dir(&root)?;
    let prefix = root.join("snapshot");
    let params = PageRankParams {
        max_iters: 3,
        ..Default::default()
    };
    tg::import_edges(Some(8193), &fixture(), true)?.export_ipc(&prefix)?;
    {
        let disk = tg::import_ipc(&prefix, 256, LoadMode::Lazy)?;
        let window = disk
            .explain_pagerank_batches(params, BatchOptions::default())?
            .window_bytes;
        let options = opts(window + 38000, &scratch);
        let plan = disk.explain_pagerank_batches(params, options.clone())?;
        let budget = tg::ResourceBudget::new(
            "rank",
            [
                (Resource::Host, 1 << 20),
                (Resource::Scratch(0), plan.scratch_bytes),
            ],
        );
        let planner = tg::ExecutionPlanner::new(Arc::clone(&budget));
        let clean = || -> Result<()> {
            assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
            assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
            assert_eq!(fs::read_dir(&scratch)?.count(), 0);
            Ok(())
        };
        let rejected = BatchOptions {
            scratch_limit_bytes: Some(plan.scratch_bytes - 1),
            ..options.clone()
        };
        assert!(matches!(
            planner.open_pagerank_cursor(&disk, params, rejected),
            Err(Error::BudgetExceeded {
                resource: Resource::Scratch(0),
                ..
            })
        ));
        // The graph reader can shrink after the original plan. Reject only
        // below one IPC entry, one offset and two local pointers.
        let minimum = plan.minimum_host_bytes - plan.window_bytes + 32;
        let rejected = opts(minimum - 1, &scratch);
        assert!(matches!(
            planner.open_pagerank_cursor(&disk, params, rejected),
            Err(Error::BudgetExceeded {
                resource: Resource::Host,
                ..
            })
        ));
        clean()?;
        let result = planner.run_pagerank_batches(&disk, params, options.clone(), |first, _| {
            assert_eq!(first, 0);
            assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 9 * 4096);
            assert!(
                budget.usage(Resource::Host)?.reserved_bytes < plan.minimum_host_bytes - window
            );
            assert_eq!(fs::read_dir(&scratch)?.count(), 1);
            Err(Error::Runtime("consumer stopped".into()))
        });
        assert!(matches!(result,Err(Error::Runtime(msg)) if msg=="consumer stopped"));
        clean()?;
        let token = options.cancellation.clone();
        let mut cursor = planner.open_pagerank_cursor(&disk, params, options.clone())?;
        assert!(cursor.report().is_err());
        assert!(cursor.next_batch()?.is_some());
        token.cancel();
        assert!(matches!(cursor.next_batch(), Err(Error::Cancelled)));
        drop(cursor);
        assert!(matches!(
            planner.open_pagerank_cursor(&disk, params, options),
            Err(Error::Cancelled)
        ));
        clean()?;
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn dangling_convergence_empty_input_validation_and_strict_engines() -> Result<()> {
    let edges = [(0, 1, 0.), (2, 1, 0.)];
    let graph = tg::import_edges(Some(4), &edges, true)?;
    let params = PageRankParams::default();
    let report = compare(
        &graph,
        params,
        BatchOptions::default(),
        &reference(4, &edges, true, params),
    )?;
    assert!(report.work.converged);
    assert_eq!(report.work.iterations, 1);
    assert_eq!(report.work.dangling_mass, 1.0);
    let empty = tg::import_edges(Some(0), &[], true)?;
    let result = empty.pagerank_batches(params, BatchOptions::default(), |_, _| {
        panic!("empty graph")
    })?;
    assert!(result.work.converged && result.work.iterations == 0 && result.output_batches == 0);
    for p in [
        PageRankParams {
            alpha: 1.,
            ..params
        },
        PageRankParams {
            alpha: f32::NAN,
            ..params
        },
        PageRankParams {
            tol_l1: -1.,
            ..params
        },
        PageRankParams {
            max_iters: 0,
            ..params
        },
    ] {
        assert!(matches!(
            graph.explain_pagerank_batches(p, BatchOptions::default()),
            Err(Error::InvalidArgument(_))
        ));
    }
    for engine in [Engine::Gpu, Engine::named("missing-rank-backend")] {
        let options = BatchOptions {
            engine: Some(engine),
            ..Default::default()
        };
        assert!(matches!(
            graph.pagerank_cursor(params, options),
            Err(Error::BackendUnsupported { .. } | Error::BackendNotAvailable { .. })
        ));
    }
    let negative = tg::import_edges(Some(3), &[(0, 1, -1.)], true)?;
    assert!(matches!(
        negative.pagerank_cursor(params, BatchOptions::default()),
        Err(Error::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn personalized_restart_keeps_seed_multiplicity_and_large_finite_weights() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("rank");
    {
        // The two outgoing weights are finite but their sum cannot fit f32.
        // Seed 3 is dangling, and vertex 0 receives two of four restart shares.
        let edges = [(0, 1, f32::MAX), (0, 2, f32::MAX), (1, 0, 1.), (3, 2, 0.)];
        let mem = tg::import_edges(Some(4), &edges, true)?;
        mem.export_graphar(&root.join("ga"), 2)?;
        mem.export_ipc(&prefix)?;
        let params = PageRankParams {
            alpha: 0.5,
            max_iters: 1,
            tol_l1: 0.0,
        };
        let expected = reference(4, &edges, true, params);
        for graph in [
            mem,
            tg::import_ipc(&prefix, 1, LoadMode::Lazy)?,
            tg::import_graphar(&root.join("ga"), LoadMode::Lazy)?,
        ] {
            let rank = graph.pagerank_on(0.5, 1, 0., Engine::Cpu)?;
            assert_eq!(rank.scores, expected.0);
            // Start [1/2,1/4,0,1/4]. Restart mass is 1/2 + 1/2 * 1/4.
            let ppr = graph.ppr_on(&[0, 3, 1, 0], 0.5, 1, 0., Engine::Cpu)?;
            assert_eq!(ppr.scores, [0.4375, 0.28125, 0.125, 0.15625]);
            assert_eq!(ppr.iterations, 1);
            assert_eq!(ppr.residual_l1, 0.3125);
            for seeds in [&[][..], &[4][..]] {
                assert!(matches!(
                    graph.ppr_on(seeds, 0.5, 1, 0., Engine::Cpu),
                    Err(Error::InvalidArgument(_))
                ));
            }
            for (iterations, tol) in [(0, 0.), (1, -1.), (1, f32::NAN)] {
                assert!(matches!(
                    graph.ppr_on(&[0], 0.5, iterations, tol, Engine::Cpu),
                    Err(Error::InvalidArgument(_))
                ));
            }
        }
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn incoming_work_rebalances_skew_without_renumbering_vertices() -> tidegraph::Result<()> {
    use tidegraph::{Engine, PullPartitioning, register_inproc_cluster_with_pull_policy};
    let edges = (0..256u32)
        .flat_map(|u| (0..32u32).map(move |v| (u, v, 1. + (u % 3) as f32)))
        .collect::<Vec<_>>();
    let graph = tidegraph::import_edges(Some(257), &edges, true)?;
    let oracle = graph.pagerank_on(0.85, 7, 0., Engine::Cpu)?;
    let run = |policy| -> tidegraph::Result<_> {
        let c = register_inproc_cluster_with_pull_policy(
            4,
            Some("skewed-incoming-pull"),
            Engine::Cpu,
            policy,
        )?;
        let result = graph.pagerank_on(0.85, 7, 0., c.engine());
        let stats = c.pull_stats();
        assert_eq!(c.stats().messages_sent, 0);
        assert!(c.unregister());
        let result = result?;
        assert_eq!(oracle.scores.len(), result.scores.len());
        for (a, b) in oracle.scores.iter().zip(result.scores.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        Ok(stats)
    };
    let regular = run(PullPartitioning::Uniform)?;
    let balanced = run(PullPartitioning::IncomingWork)?;
    assert_eq!(regular.nonuniform_jobs, 0);
    assert_eq!(balanced.nonuniform_jobs, 1);
    assert_eq!(regular.max_shard_in_edges, 8192);
    assert_eq!(balanced.max_shard_in_edges, 2304);
    Ok(())
}
