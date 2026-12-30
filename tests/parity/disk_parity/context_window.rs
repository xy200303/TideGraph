//! Isolate the process-wide materialization limit from the rest of the suite.
use std::{fs, process::Command, sync::Arc};
use tg_core::{CatalogSource, Resource::Host, ResourceBudget, artifact::staging_dir};
use tidegraph::{self as tg, Error, Result};

fn mounted(source: CatalogSource<'_>, bytes: usize) -> Result<(tg::Graph, Arc<ResourceBudget>)> {
    let index = source.mount_bytes(source.index_bytes()?)?;
    let budget = ResourceBudget::new(
        "context window",
        [(Host, ((index + bytes) * 5).div_ceil(4))],
    );
    let quota = budget.reserve(&[(Host, index)])?;
    Ok((
        tg::Graph::from_catalog(
            source
                .open()?
                .retain_mount(quota, index, Arc::clone(&budget))?,
        ),
        budget,
    ))
}

#[test]
fn disk_context_reverse_and_temporal_without_materialization() -> Result<()> {
    const CHILD: &str = "TG_CONTEXT_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "context_window::disk_context_reverse_and_temporal_without_materialization",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
            .output()?;
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{} {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return Ok(());
    }
    let root = staging_dir(&std::env::temp_dir())?;
    let edges = (0u32..32)
        .map(|u| (u, 32, (u + 1) as f32, (u % 3 + 1) as u16, 100 + u as i64))
        .chain([(0, 32, 5., 3, 400), (0, 1, 2., 1, 500)])
        .collect::<Vec<_>>();
    let graph = tg::import_typed_edges(Some(34), &edges, Some((0u16..34).collect()), true)?;
    let opts = tg::ContextSubgraphOpts {
        anchors: vec![(32, 1.)],
        max_hops: 1,
        max_nodes: 34,
        max_edges: 48,
        reverse_weight_scale: 1.,
        bridge_anchors: false,
        ..Default::default()
    };
    let expected = graph.context_subgraph(&opts)?;
    assert_eq!(expected.nodes.len(), 33);
    assert!(
        expected
            .edges
            .iter()
            .any(|e| e.src == 31 && e.dst == 32 && e.edge_seq_id == 131)
    );
    let ipc = root.join("typed");
    let graphar = root.join("typed-graphar");
    graph.export_ipc(&ipc)?;
    graph.export_graphar(&graphar, 4)?;
    for source in [
        CatalogSource::Ipc {
            prefix: &ipc,
            chunk_nodes: 4,
        },
        CatalogSource::GraphAr { root_dir: &graphar },
    ] {
        let index = source.mount_bytes(source.index_bytes()?)?;
        let base = source.open()?.single_window_bytes()? + 34 * 4;
        for limit in [base + (64 << 10), base + (1 << 20)] {
            let (query, budget) = mounted(source, limit)?;
            let result = query.context_subgraph(&opts)?;
            assert_eq!(
                serde_json::to_value(&result.nodes)?,
                serde_json::to_value(&expected.nodes)?
            );
            assert_eq!(
                serde_json::to_value(&result.edges)?,
                serde_json::to_value(&expected.edges)?
            );
            let used = budget.usage(Host)?;
            assert!(used.resident_bytes > 0);
            assert_eq!(used.reserved_bytes, used.resident_bytes);
            assert!(Arc::ptr_eq(
                result.subgraph.as_csr()?.resource_budget(),
                &budget
            ));
            let forward = query.context_subgraph(&tg::ContextSubgraphOpts {
                reverse_weight_scale: 0.,
                ..opts.clone()
            })?;
            assert_eq!(forward.nodes.len(), 1);
            drop(forward);
            drop(query);
            assert_eq!(
                budget.usage(Host)?.reserved_bytes,
                used.resident_bytes - index
            );
            let transferred = result.nodes.into_vec();
            assert_eq!(transferred.len(), 33);
            let remaining = budget.usage(Host)?.resident_bytes;
            assert!(remaining > 0 && remaining < used.resident_bytes - index);
            drop(result.subgraph);
            let edge_bytes = budget.usage(Host)?.resident_bytes;
            assert!(edge_bytes > 0 && edge_bytes < remaining);
            let mut edges = result.edges.into_iter();
            assert!(edges.next().is_some());
            assert_eq!(budget.usage(Host)?.resident_bytes, edge_bytes);
            drop(edges);
            assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        }
        // Neither a short input window nor a window without result space suffices.
        for limit in [base - 1, base] {
            let (short, budget) = mounted(source, limit)?;
            assert!(matches!(
                short.context_subgraph(&opts),
                Err(Error::BudgetExceeded { .. })
            ));
            assert_eq!(budget.usage(Host)?.reserved_bytes, index);
            drop(short);
            assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        }
    }

    let graph = tg::import_temporal_edges(
        Some(32),
        &[
            (0, 24, 1., 10),
            (24, 5, 2., 11),
            (5, 16, 3., 9),
            (5, 17, 4., 12),
            (17, 30, 5., 12),
        ],
        true,
    )?;
    let opts = tg::CausalSubgraphOpts {
        seeds: vec![(0, None)],
        order: tg::CausalTimeOrder::StrictlyIncreasing,
        ..Default::default()
    };
    let expected = graph.causal_subgraph(&opts)?;
    assert!(expected.subgraph.has_timestamps());
    let mut reached: Vec<_> = expected.nodes.iter().map(|v| v.node_id).collect();
    reached.sort_unstable();
    assert_eq!(reached, [0, 5, 17, 24]);
    let ipc = root.join("timeline");
    let graphar = root.join("timeline-graphar");
    graph.export_ipc(&ipc)?;
    graph.export_graphar(&graphar, 4)?;
    for source in [
        CatalogSource::Ipc {
            prefix: &ipc,
            chunk_nodes: 4,
        },
        CatalogSource::GraphAr { root_dir: &graphar },
    ] {
        let index = source.mount_bytes(source.index_bytes()?)?;
        let base = source.open()?.single_window_bytes()?;
        for limit in [base + (64 << 10), base + (1 << 20)] {
            let (query, budget) = mounted(source, limit)?;
            let got = query.causal_subgraph(&opts)?;
            assert_eq!(got.subgraph.as_timestamps_ms()?, Some(&[10, 11, 12][..]));
            let replay = got.subgraph.causal_subgraph(&opts)?;
            assert_eq!(replay.edges.len(), 3);
            assert_eq!(
                serde_json::to_value(&got.nodes)?,
                serde_json::to_value(&expected.nodes)?
            );
            assert_eq!(
                serde_json::to_value(&got.edges)?,
                serde_json::to_value(&expected.edges)?
            );
            assert!(Arc::ptr_eq(
                got.subgraph.as_csr()?.resource_budget(),
                &budget
            ));
            let used = budget.usage(Host)?;
            assert_eq!(used.reserved_bytes, used.resident_bytes);
            drop(query);
            drop(got);
            assert!(budget.usage(Host)?.resident_bytes > 0);
            drop(replay);
            assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        }
        // Neither a short input window nor a window without result space suffices.
        for limit in [base - 1, base] {
            let (short, budget) = mounted(source, limit)?;
            assert!(matches!(
                short.causal_subgraph(&opts),
                Err(Error::BudgetExceeded { .. })
            ));
            assert_eq!(budget.usage(Host)?.reserved_bytes, index);
            drop(short);
            assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        }
    }
    // The implicit materialization limit is zero in this process. Explicit Full
    // still has its own admission check, and must own all rows after it succeeds.
    let resident = [
        tg::import_ipc(&ipc, 4, tg::LoadMode::Full)?,
        tg::import_graphar(&graphar, tg::LoadMode::Full)?,
    ];
    fs::remove_dir_all(root)?;
    for full in resident {
        assert!(!full.is_disk_scanned());
        assert_eq!(full.as_indices()?, graph.as_indices()?);
        assert_eq!(full.as_timestamps_ms()?, graph.as_timestamps_ms()?);
        let got = full.causal_subgraph_on(&opts, tg::Engine::Cpu)?;
        assert_eq!(
            serde_json::to_value(&got.edges)?,
            serde_json::to_value(&expected.edges)?
        );
    }
    Ok(())
}

#[test]
fn compact_subgraphs_preserve_parallel_observations() -> Result<()> {
    for directed in [true, false] {
        let graph = tg::import_temporal_edges(
            Some(3),
            &[
                (0, 1, 2., 21),
                (0, 1, 4., 17),
                (0, 1, 2., 21),
                (1, 2, 3., 30),
            ],
            directed,
        )?;
        let causal = graph.causal_subgraph(&tg::CausalSubgraphOpts {
            seeds: vec![(0, None)],
            ..Default::default()
        })?;
        let context = graph.context_subgraph(&tg::ContextSubgraphOpts {
            anchors: vec![(0, 1.), (1, 1.), (2, 1.)],
            bridge_anchors: false,
            ..Default::default()
        })?;
        for sub in [causal.subgraph, context.subgraph] {
            assert_eq!(sub.logical_num_edges(), 4);
            let csr = sub.as_csr()?;
            let stamps = sub
                .as_timestamps_ms()?
                .ok_or_else(|| Error::Internal("timestamps missing".into()))?;
            let mut pairs: Vec<_> = csr
                .weights
                .iter()
                .zip(stamps)
                .map(|(&w, &t)| (w as u32, t))
                .collect();
            pairs.sort_unstable();
            let mut expected = vec![(2, 21), (2, 21), (3, 30), (4, 17)];
            if !directed {
                expected.extend_from_within(..);
                expected.sort_unstable();
            }
            assert_eq!(pairs, expected);
        }
    }
    Ok(())
}

#[test]
fn query_dispatch_checks_layout_and_engine_before_traversal() -> Result<()> {
    use tg::Engine;
    let mut graph = tg::import_temporal_edges(Some(4), &[(0, 1, 1., 3)], true)?;
    graph.add_temporal_edges(&[(1, 2, 2., 4), (2, 3, 3., 5)])?;
    assert_eq!(graph.pending_delta_edges(), 2);
    let causal = tg::CausalSubgraphOpts {
        seeds: vec![(0, None)],
        ..Default::default()
    };
    let context = tg::ContextSubgraphOpts {
        anchors: vec![(3, 1.)],
        ..Default::default()
    };
    for engine in [
        Engine::Gpu,
        Engine::GpuCuda,
        Engine::GpuWgpu,
        Engine::named("distributed"),
    ] {
        tg::with_engine(engine, || -> Result<()> {
            assert!(matches!(
                graph.causal_subgraph(&causal),
                Err(Error::BackendNotAvailable { .. } | Error::BackendUnsupported { .. })
            ));
            assert!(matches!(
                graph.context_subgraph(&context),
                Err(Error::BackendNotAvailable { .. } | Error::BackendUnsupported { .. })
            ));
            let found = graph.causal_subgraph_on(&causal, Engine::Cpu)?;
            assert_eq!(found.nodes.len(), 4);
            assert_eq!(found.subgraph.as_timestamps_ms()?, Some(&[3, 4, 5][..]));
            let found = graph.context_subgraph_on(&context, Engine::Cpu)?;
            assert!(found.nodes.iter().any(|node| node.node_id == 2));
            Ok(())
        })?;
    }
    assert_eq!(graph.pending_delta_edges(), 2);
    Ok(())
}

#[test]
fn hub_replay_keeps_parallel_weights_and_respects_output_cap() -> Result<()> {
    for count in [127, 128, 129, 4097] {
        let edges = (0..count)
            .map(|i| (0, 1, (i + 1) as f32, i as i64))
            .collect::<Vec<_>>();
        for directed in [true, false] {
            let g = tg::import_temporal_edges(Some(3), &edges, directed)?;
            let opts = tg::ContextSubgraphOpts {
                anchors: vec![(1, 1.)],
                max_hops: 1,
                max_edges: 3,
                max_nodes: 2,
                reverse_weight_scale: 1.,
                time_half_life_ms: Some(120),
                ..Default::default()
            };
            let sub = g.context_subgraph(&opts)?;
            assert_eq!(sub.nodes.len(), 2);
            assert!((sub.nodes[1].ppr_score - 0.85 * 0.15).abs() < 1e-5);
            assert_eq!(
                sub.edges.iter().map(|e| e.timestamp_ms).collect::<Vec<_>>(),
                (count - 3..count)
                    .rev()
                    .map(|i| Some(i as i64))
                    .collect::<Vec<_>>()
            );
            assert_eq!(sub.subgraph.logical_num_edges(), 3);
        }
    }
    Ok(())
}

#[test]
fn causal_seed_limit_counts_distinct_seeds() -> Result<()> {
    let g = tg::import_temporal_edges(Some(3), &[(0, 1, 1., 10)], true)?;
    let mut opts = tg::CausalSubgraphOpts {
        seeds: vec![(0, Some(8)), (0, None)],
        max_nodes: 1,
        ..Default::default()
    };
    assert_eq!(g.causal_subgraph(&opts)?.nodes.len(), 1);
    opts.seeds.push((1, None));
    assert!(matches!(
        g.causal_subgraph(&opts),
        Err(Error::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn live_result_competes_with_next_query_until_released() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let graph = tg::import_temporal_edges(Some(3), &[(0, 1, 3., 9), (1, 2, 1., 11)], true)?;
    let opts = tg::CausalSubgraphOpts {
        seeds: vec![(0, None)],
        ..Default::default()
    };
    let ipc = root.join("single");
    let graphar = root.join("single-graphar");
    graph.export_ipc(&ipc)?;
    graph.export_graphar(&graphar, 3)?;
    for source in [
        CatalogSource::Ipc {
            prefix: &ipc,
            chunk_nodes: 3,
        },
        CatalogSource::GraphAr { root_dir: &graphar },
    ] {
        // A single forward block avoids optional cache differences between runs.
        let (warm, budget) = mounted(source, source.open()?.single_window_bytes()? + (64 << 10))?;
        let index = budget.usage(Host)?.reserved_bytes;
        drop(warm.causal_subgraph(&opts)?);
        let peak = budget.usage(Host)?.peak_bytes;
        assert_eq!(budget.usage(Host)?.reserved_bytes, index);
        drop(warm);
        let (short, budget) = mounted(source, peak - index - 1)?;
        assert!(matches!(
            short.causal_subgraph(&opts),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(budget.usage(Host)?.reserved_bytes, index);
        drop(short);
        let (query, budget) = mounted(source, peak - index)?;
        let first = query.causal_subgraph(&opts)?;
        let held = budget.usage(Host)?.reserved_bytes;
        assert!(held > index);
        let rejected = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    matches!(
                        query.causal_subgraph(&opts),
                        Err(Error::BudgetExceeded { .. })
                    )
                })
                .join()
        });
        assert!(matches!(rejected, Ok(true)));
        assert_eq!(budget.usage(Host)?.reserved_bytes, held);
        assert_eq!(first.subgraph.as_timestamps_ms()?, Some(&[9, 11][..]));
        drop(first);
        assert_eq!(budget.usage(Host)?.reserved_bytes, index);
        assert_eq!(query.causal_subgraph(&opts)?.edges.len(), 2);
        assert_eq!(budget.usage(Host)?.peak_bytes, peak);
        drop(query);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn cancelled_and_contending_hub_queries_do_not_publish_or_leak() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("hub");
    let edges = (1..8193u32).map(|v| (0, v, 1., 0, 100)).collect::<Vec<_>>();
    tg::import_typed_edges(Some(8193), &edges, None, true)?.export_ipc(&prefix)?;
    let source = CatalogSource::Ipc {
        prefix: &prefix,
        chunk_nodes: 32,
    };
    let (graph, budget) = mounted(source, 32 << 20)?;
    let base = budget.usage(Host)?.reserved_bytes;
    let opts = tg::ContextSubgraphOpts {
        anchors: vec![(0, 1.)],
        reverse_weight_scale: 0.,
        max_nodes: 3,
        max_edges: 2,
        max_hops: 1,
        bridge_anchors: false,
        ..Default::default()
    };
    let cancelled = tg::ContextSubgraphOpts {
        cancellation: opts.cancellation.child(),
        ..opts.clone()
    };
    cancelled.cancellation.cancel();
    assert!(matches!(
        graph.context_subgraph(&cancelled),
        Err(Error::Cancelled)
    ));
    let causal = tg::CausalSubgraphOpts {
        cancellation: cancelled.cancellation,
        seeds: vec![(0, None)],
        ..Default::default()
    };
    assert!(matches!(
        graph.causal_subgraph(&causal),
        Err(Error::Cancelled)
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    let expected = graph.context_subgraph(&opts)?;
    let expected_ids = expected
        .nodes
        .iter()
        .map(|nd| nd.node_id)
        .collect::<Vec<_>>();
    assert!(expected_ids.len() <= 3);
    drop(expected);
    let peak = budget.usage(Host)?.peak_bytes;
    assert!(peak > base);
    // The high-water mark includes optional caches. Leave space for I/O
    // and a small search but not the residuals of all 8,192 neighbors.
    let small = base + source.open()?.single_window_bytes()? + (64 << 10);
    assert!(peak > small);
    budget.set_limit(Host, Some((small * 5).div_ceil(4)))?;
    assert!(matches!(
        graph.context_subgraph(&opts),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    budget.set_limit(Host, Some((peak * 2 * 5).div_ceil(4)))?;
    std::thread::scope(|scope| -> Result<()> {
        let query = || graph.context_subgraph(&opts);
        let first = scope.spawn(query);
        let second = query()?;
        let first = first
            .join()
            .map_err(|_| Error::Internal("query thread".into()))??;
        for out in [first, second] {
            assert_eq!(
                out.nodes.iter().map(|nd| nd.node_id).collect::<Vec<_>>(),
                expected_ids
            );
        }
        Ok(())
    })?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    drop(graph);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    fs::remove_dir_all(root)?;
    Ok(())
}
