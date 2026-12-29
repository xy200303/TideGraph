use std::borrow::Cow;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tidegraph::{
    self as tg, BinaryOp, CandidateBlocking, CatalogSource, CsrGraph, EdgeKernelSpec, Engine,
    Error, Graph, KernelExpr as Expr, NodeFeatureTable, NodeSide, PropagateSpec, Result, RuleWork,
};

fn pairs() -> EdgeKernelSpec {
    EdgeKernelSpec::new(Expr::constant(1.))
        .with_where(Expr::binary(
            BinaryOp::Eq,
            Expr::node_attr(NodeSide::U, "group"),
            Expr::node_attr(NodeSide::V, "group"),
        ))
        .with_top_k(1)
        .with_tile_nodes(2)
}

#[test]
fn compile_once_per_expression_and_reuse_tail_tile() -> Result<()> {
    let nodes = NodeFeatureTable::new(8)
        .with_i64_col("group", vec![0, 1, 2, 3, 0, 1, 2, 3])?
        .with_f32_col("unused", vec![0.; 8])?;
    assert!(matches!(nodes.prepared()?, Cow::Borrowed(_)));
    for (size, tiles) in [(2, 16), (3, 9)] {
        let spec = pairs().with_tile_nodes(size);
        let start = RuleWork::current();
        let graph = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?;
        let work = start.since();
        assert_eq!(work.expressions_compiled, 2);
        assert_eq!(work.tile_pairs, tiles);
        let csr = graph.as_csr()?;
        assert_eq!(csr.indptr, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(csr.indices, [4, 5, 6, 7, 0, 1, 2, 3]);
        assert_eq!(csr.weights, [1.; 8]);
    }
    Ok(())
}

#[test]
fn approximate_float_equality_cannot_imply_bitwise_buckets() -> Result<()> {
    let nodes = NodeFeatureTable::new(4).with_f32_col("group", vec![0., -0., 1., 1.0000005])?;
    let exact = tg::build_from_kernel_on(&nodes, &pairs(), Engine::Cpu)?;
    assert_eq!(exact.as_csr()?.indices, [1, 0, 3, 2]);
    let restricted = pairs().with_blocking(CandidateBlocking::BucketBy {
        col: "group".into(),
    });
    let graph = tg::build_from_kernel_on(&nodes, &restricted, Engine::Cpu)?;
    assert!(graph.as_csr()?.indices.is_empty());
    Ok(())
}

#[test]
fn invalid_programs_fail_before_backend_probing() -> Result<()> {
    let nodes = NodeFeatureTable::new(2);
    let mut unknown = EdgeKernelSpec::new(Expr::constant(1.));
    let json = unknown.to_json()?;
    assert!(matches!(
        EdgeKernelSpec::from_json(&json.replace("\"ir_version\":1,", "")),
        Err(Error::InvalidArgument(_))
    ));
    unknown.ir_version += 1;
    assert!(matches!(
        EdgeKernelSpec::from_json(&unknown.to_json()?),
        Err(Error::InvalidArgument(_))
    ));
    let mut deep = Expr::constant(1.);
    for _ in 0..50 {
        deep = Expr::Unary {
            func: tg::UnaryOp::Abs,
            arg: Box::new(deep),
        };
    }
    for spec in [
        unknown,
        pairs(),
        EdgeKernelSpec::new(deep),
        EdgeKernelSpec::new(Expr::EdgeWeight),
    ] {
        assert!(matches!(
            tg::build_from_kernel_on(&nodes, &spec, Engine::Gpu),
            Err(Error::InvalidArgument(_))
        ));
    }
    let graph = Graph::from_csr(CsrGraph::from_edges(Some(2), &[(0, 1, 1.)], true)?);
    for expr in [
        Expr::State {
            side: NodeSide::U,
            channel: 1,
        },
        Expr::EdgeTimestamp,
    ] {
        let spec = PropagateSpec::new(vec![1., 0.], expr);
        assert!(matches!(
            graph.propagate_on(&spec, Engine::Gpu),
            Err(Error::InvalidArgument(_))
        ));
    }
    Ok(())
}

#[test]
fn timestamp_columns_follow_source_chunks() -> Result<()> {
    use tg::PropagateDirection::{InToOut, OutToIn};
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let graph = Graph::from_csr(CsrGraph::from_temporal_edges(
        Some(7),
        &[
            (0, 1, 1., 10),
            (0, 2, 1., 20),
            (2, 3, 1., -40),
            (6, 1, 1., 80),
        ],
        true,
    )?);
    let prefix = root.join("snapshot");
    let ar = root.join("graphar");
    graph.export_ipc(&prefix)?;
    graph.export_graphar(&ar, 2)?;
    for (dir, expected) in [
        (OutToIn, [0., 90., 20., -40., 0., 0., 0.]),
        (InToOut, [30., 0., -40., 0., 0., 0., 80.]),
    ] {
        let spec = PropagateSpec::new(vec![0.; 7], Expr::EdgeTimestamp)
            .with_direction(dir)
            .with_max_iters(1);
        for engine in [Engine::Cpu]
            .into_iter()
            .chain(tg::has_wgpu_backend().then_some(Engine::GpuWgpu))
        {
            assert_eq!(graph.propagate_on(&spec, engine.clone())?.states, expected);
            for source in [
                CatalogSource::Ipc {
                    prefix: &prefix,
                    chunk_nodes: 2,
                },
                CatalogSource::GraphAr { root_dir: &ar },
            ] {
                let disk = Graph::from_catalog(source.open()?);
                let start = tg::ExecutionWork::current();
                let result = disk.propagate_on(&spec, engine.clone())?;
                assert_eq!(result.states, expected, "{dir:?} {engine:?}");
                let work = start.since();
                assert_eq!(work.full_materializations, 0);
                if engine == Engine::GpuWgpu {
                    assert_eq!(work.cpu_kernel_calls, 0);
                    // Four timestamps. Push transmits source/target pairs.
                    // Pull includes 11 pointers and one empty weight binding.
                    assert_eq!(work.gpu_upload_bytes, if dir == OutToIn { 80 } else { 112 });
                }
            }
        }
    }
    if tg::has_wgpu_backend() {
        use tg::Resource::{Device, Host};
        let source = CatalogSource::Ipc {
            prefix: &prefix,
            chunk_nodes: 2,
        };
        let index = source.mount_bytes(source.index_bytes()?)?;
        let budget = tg::ResourceBudget::new("time-window", [(Host, 1 << 20)]);
        let disk = Graph::from_catalog(source.open()?.retain_mount(
            budget.reserve(&[(Host, index)])?,
            index,
            budget.clone(),
        )?);
        for (dir, required) in [(InToOut, 248), (OutToIn, 300)] {
            let spec = PropagateSpec::new(vec![0.; 7], Expr::EdgeTimestamp)
                .with_direction(dir)
                .with_max_iters(1);
            budget.set_limit(Device(0), Some(required * 5 / 4 - 1))?;
            let start = tg::ExecutionWork::current();
            assert!(
                matches!(disk.propagate_on(&spec,Engine::GpuWgpu),Err(Error::BackendUnsupported{algorithm,..}) if algorithm=="propagate")
            );
            assert_eq!(start.since().gpu_upload_bytes, 0);
            assert_eq!(budget.usage(Host)?.reserved_bytes, index);
            budget.set_limit(Device(0), Some(required * 5 / 4))?;
            assert_eq!(
                disk.propagate_on(&spec, Engine::GpuWgpu)?.states,
                graph.propagate_on(&spec, Engine::Cpu)?.states
            );
            assert_eq!(budget.usage(Device(0))?.peak_bytes, required);
            assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
        }
    }
    let ambiguous = PropagateSpec::new(vec![0.; 7], Expr::EdgeTimestamp)
        .with_direction(tg::PropagateDirection::Undirected);
    for engine in [Engine::Cpu, Engine::GpuWgpu] {
        assert!(matches!(
            graph.propagate_on(&ambiguous, engine),
            Err(Error::InvalidArgument(_))
        ));
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn timestamp_predicate_compares_against_integer_node_column() -> Result<()> {
    use tg::PropagateDirection::{InToOut, OutToIn};
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let base = 1_735_000_000_000i64;
    let graph = Graph::from_csr(CsrGraph::from_temporal_edges(
        Some(7),
        &[
            (0, 1, 1., base),
            (0, 2, 1., base + 1),
            (2, 3, 1., base + 2),
            (6, 1, 1., base + 3),
        ],
        true,
    )?);
    let prefix = root.join("events");
    graph.export_ipc(&prefix)?;
    let disk = tg::import_ipc(&prefix, 2, tg::LoadMode::Lazy)?;
    for (dir, expected) in [
        (OutToIn, [0., 1., 0., 1., 0., 0., 0.]),
        (InToOut, [1., 0., 1., 0., 0., 0., 0.]),
    ] {
        let cutoffs = vec![base + 1, base + 1, base + 2, base + 2, base, base, base + 4];
        let nodes = NodeFeatureTable::new(7).with_i64_col("cutoff", cutoffs)?;
        let spec = PropagateSpec::new(vec![0.; 7], Expr::constant(1.))
            .with_active_expr(Expr::binary(
                BinaryOp::Ge,
                Expr::EdgeTimestamp,
                Expr::node_attr(NodeSide::V, "cutoff"),
            ))
            .with_node_features(nodes)
            .with_direction(dir)
            .with_max_iters(2);
        for engine in [Engine::Cpu]
            .into_iter()
            .chain(tg::has_wgpu_backend().then_some(Engine::GpuWgpu))
        {
            for g in [&graph, &disk] {
                let result = g.propagate_on(&spec, engine.clone())?;
                assert_eq!(result.states, expected, "{dir:?} {engine:?}");
                assert_eq!(result.iterations, 2);
            }
        }
    }
    drop(disk);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

pub(super) fn temporal_rules(root: &std::path::Path) -> Result<()> {
    let graph = Graph::from_csr(CsrGraph::from_temporal_edges(
        Some(3),
        &[(0, 1, 1., 10), (1, 2, 1., 20), (2, 0, 1., 30)],
        true,
    )?);
    let ipc = root.join("rules_time");
    let ar = root.join("rules_ar");
    graph.export_ipc(&ipc)?;
    graph.export_graphar(&ar, 2)?;
    let product = Expr::binary(
        BinaryOp::Mul,
        Expr::CurrentState { side: NodeSide::U },
        Expr::EdgeWeight,
    );
    for source in [
        CatalogSource::GraphAr { root_dir: &ar },
        CatalogSource::Ipc {
            prefix: &ipc,
            chunk_nodes: 1,
        },
    ] {
        let disk = Graph::from_catalog(source.open()?);
        for (message, rounds, expected, passes) in [
            (product.clone(), 3, [1., 0., 0.], 3),
            (Expr::EdgeTimestamp, 1, [30., 10., 20.], 1),
            (Expr::InDegree { side: NodeSide::U }, 1, [1., 1., 1.], 2),
        ] {
            let spec = PropagateSpec::new(vec![1., 0., 0.], message)
                .with_max_iters(rounds)
                .with_tol_l1(0.);
            let local = graph.propagate_on(&spec, Engine::Cpu)?;
            assert_eq!(local.states, expected);
            let start = RuleWork::current();
            let actual = disk.propagate_on(&spec, Engine::Cpu)?;
            assert_eq!(start.since().disk_passes, passes);
            assert_eq!(actual.iterations, rounds);
            assert_eq!(actual.states, expected);
        }
    }
    Ok(())
}

#[derive(Default)]
struct TestPlugin {
    prepared: AtomicUsize,
    calls: AtomicUsize,
}

impl tg::KernelPlugin for TestPlugin {
    fn name(&self) -> &str {
        "custom_bound_rule_test"
    }
    fn tier(&self) -> tg::BackendTier {
        tg::BackendTier::LocalCpu
    }
    fn check_available(&self) -> std::result::Result<(), String> {
        Ok(())
    }
    fn supports_kernel(&self, op: tg::KernelOp) -> tg::Support {
        match op {
            tg::KernelOp::CustomEdgeKernel | tg::KernelOp::MapEdges => tg::Support::Full,
            _ => tg::Support::None("test plugin"),
        }
    }
    fn prepare_edge_tile<'a>(
        &'a self,
        _: &'a NodeFeatureTable,
        _: &'a EdgeKernelSpec,
    ) -> Result<tg::EdgeTile<'a>> {
        self.prepared.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(move |_, _, _| {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }))
    }
}

#[test]
fn named_plugin_cannot_run_unregistered_entries() -> Result<()> {
    let plugin = Arc::new(TestPlugin::default());
    let name = tg::KernelPlugin::name(plugin.as_ref());
    let owner = tg::register_kernel_plugin(plugin.clone())?;
    let info = tg::list_backends()
        .into_iter()
        .find(|b| b.name == name)
        .ok_or_else(|| Error::Internal("test kernel missing".into()))?;
    assert_eq!(info.kernel_ops, ["build_edges"]);
    let nodes = NodeFeatureTable::new(5);
    let spec = EdgeKernelSpec::new(Expr::constant(1.)).with_tile_nodes(2);
    let graph = tg::build_from_kernel_on(&nodes, &spec, Engine::named(name))?;
    assert!(graph.as_csr()?.indices.is_empty());
    assert_eq!(plugin.prepared.load(Ordering::Relaxed), 1);
    assert_eq!(plugin.calls.load(Ordering::Relaxed), 9);
    assert!(matches!(
        tg::build_from_kernel_on(&nodes, &spec.clone().with_top_k(0), Engine::named(name)),
        Err(Error::BackendUnsupported { .. })
    ));
    assert!(matches!(
        graph.map_edges_kernel_on(None, &spec, Engine::named(name)),
        Err(Error::BackendUnsupported { .. })
    ));
    assert!(tg::unregister_plugin(&owner));
    assert!(tg::build_from_kernel_on(&nodes, &spec, Engine::named(name)).is_err());
    assert_eq!(plugin.calls.load(Ordering::Relaxed), 9);
    Ok(())
}

#[test]
fn candidate_kernels_keep_global_ids_and_compute_only_owned_rows() -> Result<()> {
    let names: Vec<_> = (0..7).map(|v| v.to_string()).collect();
    let features = tg::encode_features_slice(&names, &vec![vec!["shared".to_owned()]; 7], false)?;
    let nodes = NodeFeatureTable::new(7)
        .with_node_names(names.clone())?
        .with_i64_col("group", vec![0, 1, 2, 0, 1, 2, 3])?
        .with_sparse_feature_set(features.to_bipartite_arc()?)?
        .with_raw_vectors(1, vec![1.; 7])?;
    let _mesh = tg::register_inproc_cluster(3, Some("rules_mesh"))?;
    for blocking in [
        CandidateBlocking::AllPairs,
        CandidateBlocking::BucketBy {
            col: "group".into(),
        },
        CandidateBlocking::WindowBy {
            col: "group".into(),
            window: 0.,
            forward_only: false,
        },
        CandidateBlocking::SharedFeatures { min_shared: 1 },
        CandidateBlocking::SimHashLsh {
            num_tables: 2,
            bits_per_table: 3,
            seed: 42,
        },
    ] {
        for k in [0, 1] {
            let spec = pairs()
                .with_blocking(blocking.clone())
                .with_top_k(k)
                .with_edge_attr("score", Expr::EdgeWeight);
            let tile = tg_runtime::build_rule_rows(&Engine::Cpu, &nodes, &spec, 1..3)?;
            assert_eq!(tile.num_nodes, 2);
            assert_eq!(tile.indptr, [0, 1, 2]);
            assert_eq!(tile.indices, [4, 5]);
            assert!(tile.node_names.is_none() && tile.edge_properties.is_none());
            for direction in [
                tg::EdgeDirectionMode::Forward,
                tg::EdgeDirectionMode::Undirected,
            ] {
                let directed = spec.clone().with_direction(direction);
                for engine in [Engine::Cpu, Engine::named("rules_mesh")] {
                    let graph = tg::build_from_kernel_on(&nodes, &directed, engine)?;
                    let csr = graph.as_csr()?;
                    assert_eq!(csr.node_names.as_ref(), Some(&names));
                    assert_eq!(csr.indptr, [0, 1, 2, 3, 4, 5, 6, 6]);
                    assert_eq!(csr.indices, [3, 4, 5, 0, 1, 2]);
                    assert_eq!(csr.weights, [1.; 6]);
                    assert_eq!(graph.num_edges(), 6);
                    assert_eq!(
                        graph.logical_num_edges(),
                        if direction == tg::EdgeDirectionMode::Forward {
                            6
                        } else {
                            3
                        }
                    );
                    assert_eq!(csr.edge_properties.as_ref().map(|t| t.num_rows()), Some(6));
                }
            }
        }
    }
    assert!(tg_runtime::build_rule_rows(&Engine::Cpu, &nodes, &pairs(), 3..8).is_err());
    Ok(())
}

#[test]
fn time_window_keeps_adjacent_i64_ticks_distinct() -> Result<()> {
    let t = 1_i64 << 55;
    let nodes = NodeFeatureTable::new(4).with_i64_col("tick", vec![t + 2, t, t + 1, t + 1])?;
    let spec = EdgeKernelSpec::new(Expr::constant(1.))
        .with_top_k(0)
        .with_blocking(CandidateBlocking::WindowBy {
            col: "tick".into(),
            window: 1.,
            forward_only: true,
        });
    let graph = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?;
    assert_eq!(graph.as_csr()?.indptr, [0, 0, 2, 4, 5]);
    assert_eq!(graph.as_csr()?.indices, [2, 3, 0, 3, 0]);
    Ok(())
}

#[test]
fn versioned_three_node_rule_pipeline() -> Result<()> {
    let nodes = NodeFeatureTable::new(3);
    let build = EdgeKernelSpec::from_json(
        r#"{"ir_version":1,"weight_expr":{"op":"const","val":1},"top_k":1,"tile_nodes":2}"#,
    )?;
    let map = EdgeKernelSpec::from_json(
        r#"{"ir_version":1,"weight_expr":{"op":"binary","func":"mul","lhs":{"op":"edge_weight"},"rhs":{"op":"const","val":2}}}"#,
    )?;
    let prop = PropagateSpec::from_json(
        r#"{"ir_version":1,"message_expr":{"op":"binary","func":"mul","lhs":{"op":"current_state","side":"u"},"rhs":{"op":"edge_weight"}},"init_state":[1,2,3],"max_iters":1}"#,
    )?;
    let graph = tg::build_from_kernel_on(&nodes, &build, Engine::Cpu)?;
    assert_eq!(graph.as_csr()?.indices, [1, 0, 0]);
    let mapped = graph.map_edges_kernel_on(None, &map, Engine::Cpu)?;
    assert_eq!(mapped.as_csr()?.weights, [2.; 3]);
    let result = mapped.propagate_on(&prop, Engine::Cpu)?;
    assert_eq!(result.states, [10., 2., 0.]);
    Ok(())
}

#[test]
fn documentation_event_rules() -> Result<()> {
    let nodes = NodeFeatureTable::from_json(include_str!("../../fixtures/operators/nodes.json"))?;
    let spec = EdgeKernelSpec::from_json(include_str!("../../fixtures/operators/next_event.json"))?;
    let prop = PropagateSpec::from_json(include_str!("../../fixtures/operators/propagate.json"))?;
    let graph = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?;
    assert_eq!(graph.as_csr()?.indices, [1, 2]);
    assert_eq!(
        graph.propagate_on(&prop, Engine::Cpu)?.states,
        [1., 0.5, 0.25]
    );
    Ok(())
}
