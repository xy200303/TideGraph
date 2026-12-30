use super::*;
use tg::{
    BinaryOp, CandidateBlocking, EdgeDirectionMode, EdgeKernelSpec, KernelExpr as Expr,
    NodeFeatureTable, NodeSide, RuleWork,
};

mod pages;

fn options(dir: &Temp, name: &str, spec: &EdgeKernelSpec) -> BuildOpts {
    BuildOpts::from_rule(spec)
        .with_out_dir(dir.0.join(name))
        .with_work_dir(dir.0.join("commits"))
}

fn compare_rows(graph: &tg::Graph, expected: &tg::Graph) -> Result<()> {
    let csr = expected.as_csr()?;
    let catalog = graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("expected GraphAr".into()))?;
    assert_eq!(catalog.directed, csr.directed);
    assert_eq!(graph.load_node_names()?, csr.node_names);
    assert_eq!(catalog.num_edges, csr.num_edges());
    let mut seen = 0;
    for i in 0..catalog.num_chunks {
        let tile = catalog.read_chunk(i)?;
        assert_eq!(tile.start_node, seen);
        for u in seen..seen + tile.num_nodes {
            let range = csr.indptr[u] as usize..csr.indptr[u + 1] as usize;
            let (ids, weights) = tile.neighbors_of_global(u);
            assert_eq!(ids, &csr.indices[range.clone()]);
            assert_eq!(weights, &csr.weights[range]);
        }
        seen += tile.num_nodes;
    }
    assert_eq!(seen, csr.num_nodes);
    Ok(())
}

fn weighted() -> EdgeKernelSpec {
    EdgeKernelSpec::new(Expr::node_attr(NodeSide::V, "score"))
        .with_where(Expr::binary(
            BinaryOp::Eq,
            Expr::node_attr(NodeSide::U, "group"),
            Expr::node_attr(NodeSide::V, "group"),
        ))
        .with_top_k(2)
        .with_threshold_tau(1.5)
        .with_tile_nodes(3)
}

#[test]
fn projection_preserves_row_ids_across_empty_rows_and_parallel_pages() -> Result<()> {
    use arrow_array::Float32Array;
    let n = 8195;
    // Pairs of adjacent vertices alternate with an isolated row. Output is
    // longer than the 4096-edge evaluation page.
    let group = (0..n)
        .map(|i| (2 * (i / 3) + usize::from(i % 3 == 2)) as i64)
        .collect();
    let nodes = NodeFeatureTable::new(n)
        .with_i64_col("group", group)?
        .with_f32_col("id", (0..n).map(|u| u as f32).collect())?;
    let spec = EdgeKernelSpec::new(Expr::constant(1.))
        .with_top_k(1)
        .with_blocking(CandidateBlocking::BucketBy {
            col: "group".into(),
        })
        .with_edge_attr("source", Expr::node_attr(NodeSide::U, "id"))
        .with_edge_attr("target", Expr::node_attr(NodeSide::V, "id"));
    let cluster = tg::register_inproc_cluster(3, Some("edge_attrs_paged"))?;
    for engine in [
        Engine::Auto,
        Engine::Cpu,
        Engine::CpuRoaring,
        cluster.engine(),
    ] {
        let graph = tg::build_from_kernel_on(&nodes, &spec, engine)?;
        let csr = graph.as_csr()?;
        let batch = csr
            .edge_properties
            .as_ref()
            .ok_or_else(|| Error::Internal("missing edge projection".into()))?;
        assert_eq!(batch.num_rows(), 2 * n.div_ceil(3));
        for (column, delta) in [("source", 0), ("target", 1)] {
            let values = batch
                .column_by_name(column)
                .and_then(|a| a.as_any().downcast_ref::<Float32Array>())
                .ok_or_else(|| Error::Internal("missing projected column".into()))?;
            for i in 0..batch.num_rows() {
                assert_eq!(values.value(i), (3 * (i / 2) + ((i % 2) ^ delta)) as f32);
            }
        }
    }
    Ok(())
}

fn table() -> Result<NodeFeatureTable> {
    NodeFeatureTable::new(7)
        .with_node_names((0..7).map(|u| format!("人-{u}")).collect())?
        .with_i64_col("group", vec![1, 1, 1, 2, 1, 2, 3])?
        .with_f32_col("score", vec![3., 2., 2., 0., 4., 5., 8.])?
        .with_f32_col("unused", vec![0.; 7])
}

#[test]
fn bounded_rule_compiles_once_and_checks_every_relevant_input() -> Result<()> {
    let root = Temp::new("rule-resume")?;
    let mut nodes = table()?;
    let mut spec = weighted();
    let budget = budget();
    let planner = ExecutionPlanner::new(budget.clone());
    let first = TopKSource::Rule {
        nodes: &nodes,
        spec: &spec,
    };
    let opts = options(&root, "first", &spec);
    let work = RuleWork::current();
    let plan = planner.plan_top_k_stream(first, &opts, None)?;
    assert_eq!(plan.tiles, 3);
    assert!(plan.kernel_bytes > 0);
    assert_eq!(work.since(), RuleWork::default());
    let limit = (plan.peak_host_bytes * 5).div_ceil(4);
    budget.set_limit(Host, Some(limit - 1))?;
    assert!(matches!(
        planner.build_top_k_stream(first, &opts, None, &CancellationToken::default()),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(fs::read_dir(&root.0)?.count(), 0);
    assert_eq!(work.since(), RuleWork::default());
    budget.set_limit(Host, Some(limit))?;
    let result = planner.build_top_k_stream(first, &opts, None, &CancellationToken::default())?;
    assert_eq!(
        (work.since().expressions_compiled, work.since().tile_pairs),
        (2, 9)
    );
    assert_eq!((result.checkpoint_hits, result.written_tiles), (0, 3));
    let reference = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?;
    assert_eq!(reference.as_csr()?.indptr, [0, 2, 4, 6, 7, 9, 9, 9]);
    assert_eq!(reference.as_csr()?.indices, [1, 4, 0, 4, 0, 4, 5, 0, 1]);
    compare_rows(&result.graph, &reference)?;
    drop(result);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    budget.set_limit(Host, Some(128 << 20))?;
    let run = |nodes: &NodeFeatureTable,
               spec: &EdgeKernelSpec,
               name: &str,
               expected: usize|
     -> Result<()> {
        let work = RuleWork::current();
        let result = planner.build_top_k_stream(
            TopKSource::Rule { nodes, spec },
            &options(&root, name, spec),
            Some(Engine::Cpu),
            &CancellationToken::default(),
        )?;
        assert_eq!(result.checkpoint_hits, expected);
        assert_eq!(work.since().tile_pairs, ((3 - expected) * 3) as u64);
        assert_eq!(
            work.since().expressions_compiled,
            if expected == 3 { 0 } else { 2 }
        );
        compare_rows(
            &result.graph,
            &tg::build_from_kernel_on(nodes, spec, Engine::Cpu)?,
        )
    };
    nodes.f32_cols[1].1[0] = 42.;
    run(&nodes, &spec, "unused", 3)?;
    nodes.f32_cols[0].1[4] = 1.;
    run(&nodes, &spec, "weight", 0)?;
    nodes.i64_cols[0].1[3] = 1;
    run(&nodes, &spec, "group", 0)?;
    spec.direction = EdgeDirectionMode::Reverse;
    run(&nodes, &spec, "reverse", 0)?;
    spec.weight_expr = Expr::constant(2.);
    run(&nodes, &spec, "program", 0)?;
    nodes.node_names = None;
    run(&nodes, &spec, "names", 0)?;
    Ok(())
}

#[test]
fn indexed_rules_use_global_ids_and_one_index_for_three_partitions() -> Result<()> {
    let root = Temp::new("rule-shared")?;
    let t = 1_i64 << 55;
    let ticks = [t + 2, t, t + 1, t + 1, t + 4, t + 5, t + 7];
    let nodes = table()?
        .with_i64_col("tick", ticks.to_vec())?
        .with_f32_col("bit_key", vec![-0., 0., -0., 0., 1., 1., 2.])?;
    let planner = ExecutionPlanner::new(budget());
    let cluster = tg::register_inproc_cluster(3, Some("shared_rule_owners"))?;
    for (i, blocking) in [
        CandidateBlocking::BucketBy {
            col: "bit_key".into(),
        },
        CandidateBlocking::WindowBy {
            col: "tick".into(),
            window: 1.,
            forward_only: true,
        },
        CandidateBlocking::WindowBy {
            col: "score".into(),
            window: 1.,
            forward_only: false,
        },
    ]
    .into_iter()
    .enumerate()
    {
        for direction in [
            EdgeDirectionMode::Forward,
            EdgeDirectionMode::Reverse,
            EdgeDirectionMode::Undirected,
        ] {
            let spec = EdgeKernelSpec::new(Expr::constant(1.))
                .with_blocking(blocking.clone())
                .with_top_k(6)
                .with_tile_nodes(3)
                .with_direction(direction);
            let reference = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?;
            if i == 0 {
                assert_eq!(reference.as_csr()?.indices, [2, 3, 0, 1, 5, 4]);
            } else if i == 1 && direction == EdgeDirectionMode::Forward {
                assert_eq!(reference.as_csr()?.indices, [2, 3, 0, 3, 0, 5]);
            }
            let opts = options(&root, &format!("graph-{i}-{direction:?}"), &spec);
            let src = TopKSource::Rule {
                nodes: &nodes,
                spec: &spec,
            };
            let single = planner.plan_top_k_stream(src, &opts, Some(Engine::Cpu))?;
            let before = RuleWork::current();
            let result = planner.build_top_k_stream(
                src,
                &opts,
                Some(Engine::named(cluster.name())),
                &CancellationToken::default(),
            )?;
            assert_eq!(before.since().expressions_compiled, 1);
            assert_eq!(result.plan.kernel_bytes, single.kernel_bytes);
            assert!(result.plan.kernel_bytes >= 7 * 4);
            assert_eq!(result.partitions.len(), 3);
            assert_eq!(
                result
                    .partitions
                    .iter()
                    .map(|p| p.num_nodes)
                    .collect::<Vec<_>>(),
                [3, 3, 1]
            );
            assert_eq!(result.checkpoint_hits, 0);
            compare_rows(&result.graph, &reference)?;

            // A local retry with identical tile boundaries can consume the
            // workers' committed rows without constructing the global index.
            let before = RuleWork::current();
            let restored = planner.build_top_k_stream(
                src,
                &options(&root, &format!("local-{i}-{direction:?}"), &spec),
                Some(Engine::Cpu),
                &CancellationToken::default(),
            )?;
            assert_eq!(restored.checkpoint_hits, 3);
            assert_eq!(before.since(), RuleWork::default());
            compare_rows(&restored.graph, &reference)?;
        }
    }
    assert!(cluster.unregister());
    Ok(())
}

#[test]
fn streamed_undirected_rule_matches_weighted_resident_rows() -> Result<()> {
    let root = Temp::new("rule-union")?;
    let nodes = table()?;
    let spec = weighted().with_direction(EdgeDirectionMode::Undirected);
    let opts = options(&root, "out", &spec);
    let result = ExecutionPlanner::new(budget()).build_top_k_stream(
        TopKSource::Rule {
            nodes: &nodes,
            spec: &spec,
        },
        &opts,
        Some(Engine::Cpu),
        &CancellationToken::default(),
    )?;
    assert_eq!(result.plan.neighbors, tg::NeighborPolicy::Union);
    compare_rows(
        &result.graph,
        &tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?,
    )
}

#[test]
fn projected_edges_follow_global_source_rows_after_restore() -> Result<()> {
    let root = Temp::new("projected")?;
    let nodes = table()?;
    let planner = ExecutionPlanner::new(budget());
    for (i, spec) in [weighted(), weighted().with_threshold_tau(1000.)]
        .into_iter()
        .enumerate()
    {
        let spec = spec
            .with_edge_attr("source", Expr::node_attr(NodeSide::U, "score"))
            .with_edge_attr("target", Expr::node_attr(NodeSide::V, "score"))
            .with_edge_attr("weight", Expr::EdgeWeight);
        let expected = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?;
        for attempt in 0..2 {
            let opts = options(&root, &format!("g-{i}-{attempt}"), &spec);
            let run = planner.build_top_k_stream(
                TopKSource::Rule {
                    nodes: &nodes,
                    spec: &spec,
                },
                &opts,
                Some(Engine::Cpu),
                &CancellationToken::default(),
            )?;
            compare_rows(&run.graph, &expected)?;
            assert_eq!(run.graph.edge_properties()?, expected.edge_properties()?);
            assert_eq!(run.checkpoint_hits, attempt * run.plan.tiles);
            let again = tg::import_graphar(
                opts.out_dir
                    .as_deref()
                    .ok_or_else(|| Error::Internal("missing test path".into()))?,
                tg::LoadMode::Full,
            )?;
            assert_eq!(again.edge_properties()?, expected.edge_properties()?);
        }
    }
    Ok(())
}

#[test]
fn stream_rejects_conflicts_and_missing_capabilities_before_writing() -> Result<()> {
    let root = Temp::new("rule-errors")?;
    let nodes = table()?;
    let planner = ExecutionPlanner::new(budget());
    let base = weighted();
    let check = |spec: &EdgeKernelSpec, opts: &BuildOpts, engine: Engine| {
        planner.build_top_k_stream(
            TopKSource::Rule {
                nodes: &nodes,
                spec,
            },
            opts,
            Some(engine),
            &CancellationToken::default(),
        )
    };
    for invalid in [
        base.clone().with_top_k(0),
        base.clone()
            .with_direction(EdgeDirectionMode::Undirected)
            .with_edge_attr("weight2", Expr::constant(2.)),
    ] {
        assert!(matches!(
            check(&invalid, &options(&root, "bad", &invalid), Engine::Cpu),
            Err(Error::InvalidArgument(_) | Error::BackendUnsupported { .. })
        ));
    }
    let opts = options(&root, "bad", &base);
    assert!(matches!(
        check(
            &base,
            &opts.clone().with_neighbors(tg::NeighborPolicy::Mutual),
            Engine::Cpu
        ),
        Err(Error::InvalidArgument(_))
    ));
    for engine in [Engine::GpuCuda, Engine::GpuWgpu, Engine::Gpu] {
        assert!(matches!(
            check(&base, &opts, engine),
            Err(Error::BackendUnsupported { .. } | Error::BackendNotAvailable { .. })
        ));
    }
    assert!(matches!(
        check(&base, &opts.clone().with_tile_nodes(2), Engine::Cpu),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(fs::read_dir(&root.0)?.count(), 0);
    Ok(())
}

#[test]
fn interrupted_rule_keeps_only_complete_tiles_and_isolates_kernel_versions() -> Result<()> {
    struct Interrupt(&'static str);
    static PREPARES: AtomicUsize = AtomicUsize::new(0);
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    const NAME: &str = "test_interrupted_rule";
    impl tg::KernelPlugin for Interrupt {
        fn name(&self) -> &str {
            NAME
        }
        fn tier(&self) -> tg::BackendTier {
            tg::BackendTier::LocalCpu
        }
        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }
        fn supports_kernel(&self, op: tg::KernelOp) -> tg::Support {
            if op == tg::KernelOp::StreamEdgeKernel {
                tg::Support::Full
            } else {
                tg::Support::None("only streamed rules")
            }
        }
        fn rule_stream_entry(&self) -> Option<tg::RuleStreamEntry> {
            Some(tg::RuleStreamEntry {
                identity: self.0,
                workspace_bytes: |_, _, used| Ok(used.vm_program_bytes()),
                prepare: |nodes, spec| {
                    PREPARES.fetch_add(1, Relaxed);
                    let cpu = tg::global_registry().resolve_kernel(
                        &Engine::Cpu,
                        tg::KernelOp::StreamEdgeKernel,
                        0,
                        spec.top_k,
                    )?;
                    let entry = cpu
                        .rule_stream_entry()
                        .ok_or_else(|| Error::Internal("missing CPU rule".into()))?;
                    let rows = (entry.prepare)(nodes, spec)?;
                    Ok(Box::new(move |ws, cancel| {
                        rows(ws, cancel)?;
                        if CALLS.fetch_add(1, Relaxed) == 2 {
                            cancel.cancel();
                        }
                        Ok(())
                    }))
                },
            })
        }
    }
    let owner = tg::register_kernel_plugin(Arc::new(Interrupt("audit/v1")))?;
    let root = Temp::new("rule-interrupt")?;
    let budget = budget();
    let planner = ExecutionPlanner::new(budget.clone());
    let nodes = table()?;
    let spec = weighted();
    let reference = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?;
    let source = TopKSource::Rule {
        nodes: &nodes,
        spec: &spec,
    };
    let run = |name: &str| {
        planner.build_top_k_stream(
            source,
            &options(&root, name, &spec),
            Some(Engine::named(NAME)),
            &CancellationToken::default(),
        )
    };
    assert!(matches!(run("result"), Err(Error::Cancelled)));
    assert!(!root.0.join("result").exists());
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    let recovered = run("result")?;
    assert_eq!(recovered.checkpoint_hits, 2);
    assert_eq!(CALLS.load(Relaxed), 4);
    compare_rows(&recovered.graph, &reference)?;
    assert_eq!(PREPARES.load(Relaxed), 2);
    let restored = run("restored")?;
    assert_eq!(restored.checkpoint_hits, 3);
    assert_eq!(PREPARES.load(Relaxed), 2);
    assert_eq!(CALLS.load(Relaxed), 4);
    compare_rows(&restored.graph, &reference)?;
    let next = tg::global_registry().replace(
        &owner,
        tg::BackendPlugins::kernel(Arc::new(Interrupt("audit/v2"))),
    )?;
    let fresh = run("fresh")?;
    assert_eq!(fresh.checkpoint_hits, 0);
    assert_eq!(CALLS.load(Relaxed), 7);
    compare_rows(&fresh.graph, &reference)?;
    assert!(tg::unregister_plugin(&next));
    Ok(())
}

#[test]
fn rule_checkpoint_tracks_prepared_vectors_and_sparse_weights() -> Result<()> {
    let root = Temp::new("rule-features")?;
    let planner = ExecutionPlanner::new(budget());
    let run = |name: &str, nodes: &NodeFeatureTable, expr: Expr, hits: usize| -> Result<()> {
        let spec = EdgeKernelSpec::new(expr).with_top_k(2).with_tile_nodes(2);
        let out = planner.build_top_k_stream(
            TopKSource::Rule { nodes, spec: &spec },
            &options(&root, name, &spec),
            Some(Engine::Cpu),
            &CancellationToken::default(),
        )?;
        assert_eq!(out.checkpoint_hits, hits);
        compare_rows(
            &out.graph,
            &tg::build_from_kernel_on(nodes, &spec, Engine::Cpu)?,
        )
    };
    let dense = NodeFeatureTable::new(3).with_raw_vectors(2, vec![1., 0., 1., 0., 0., 1.])?;
    run("cosine", &dense, Expr::SimCosine, 0)?;
    run("cosine-reuse", &dense, Expr::SimCosine, 2)?;
    let changed = NodeFeatureTable::new(3).with_raw_vectors(2, vec![1., 0., 0., 1., 0., 1.])?;
    run("cosine-updated", &changed, Expr::SimCosine, 0)?;
    for (id, weight, hits) in [(0, 1., 0), (1, 1., 2), (2, 3., 0)] {
        let features = tg::BipartiteFeatureSet::new(
            3,
            2,
            vec![0, 1, 3, 4],
            vec![0, 0, 1, 1],
            vec![weight, 1.],
            None,
            None,
        )?;
        let table = NodeFeatureTable::new(3).with_sparse_feature_set(Arc::new(features))?;
        run(&format!("sparse-{id}"), &table, Expr::SimJaccard, hits)?;
    }
    Ok(())
}
