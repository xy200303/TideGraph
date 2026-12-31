//! Programmable edge kernels, candidate blocking, implicit graphs, and semiring propagation parity.
#![allow(unused_imports)]

use std::sync::Arc;

use super::fixtures::*;
use super::reference::*;
use tidegraph::{
    self as tg, AnalyticsOp, AnalyticsPlugin, BackendTier, BackingKind, BuildOpts, CsrGraph,
    Engine, Error, FeatureSet, GraphView, PageRankResult, QualityObjective, Support,
    UNREACHABLE_HOP, WorkerServer,
};

#[test]
fn implicit_rank_columns_match_the_graph_even_below_four_slots() -> tg::Result<()> {
    for n in [0, 1, 2, 3, 4, 5, 513] {
        let factors = [1., 0., 0.9, 0.1, 0., 1.];
        let input: Vec<_> = factors.into_iter().cycle().take(2 * n).collect();
        let graph = tg::ImplicitGraph::from_factors(
            n,
            2,
            &input,
            None,
            tg::ImplicitFeatureMap::ShiftedCosine,
            None,
        )?;
        let rank = graph.pagerank(0.85, 50, 1e-6)?;
        let ppr = graph.ppr(&[0], 0.85, 50, 1e-6)?;
        let hits = graph.hits(10, 1e-6)?;
        let eigen = graph.eigenvector_centrality(10, 1e-6)?;
        let katz = graph.katz_centrality(0.001, 1.0, 10, 1e-6)?;
        for column in [
            &rank.scores,
            &ppr.scores,
            &hits.hubs,
            &hits.authorities,
            &eigen.scores,
            &katz.scores,
        ] {
            assert_eq!((column.len(), column.capacity()), (n, n));
            assert!(column.iter().all(|x| x.is_finite()));
        }
        if n > 0 {
            for scores in [&rank.scores, &ppr.scores] {
                assert!((scores.iter().sum::<f32>() - 1.).abs() < 1e-5);
            }
        }
    }
    Ok(())
}

#[test]
fn parity_programmable_edge_kernel_blocking_and_implicit_graph() {
    use tidegraph::{
        BinaryOp, CandidateBlocking, EdgeDirectionMode, EdgeKernelSpec, ImplicitFeatureMap,
        ImplicitGraph, KernelExpr, NodeFeatureTable, NodeSide, UnaryOp,
    };

    let n = 48_usize;
    let sparse_fs = generate_powerlaw_feature_dataset(n, true);
    let dim = 8_usize;
    let mut raw_vecs = vec![0.0_f32; n * dim];
    let mut lats = Vec::with_capacity(n);
    let mut lons = Vec::with_capacity(n);
    let mut ts_ms = Vec::with_capacity(n);
    let mut buckets = Vec::with_capacity(n);
    for i in 0..n {
        raw_vecs[i * dim + (i % 4)] = 1.0;
        raw_vecs[i * dim + ((i + 1) % dim)] = 0.4 + ((i % 5) as f32) * 0.08;
        raw_vecs[i * dim + 7] = ((i % 7) as f32) * 0.1;
        lats.push(31.20 + (i as f32) * 0.01);
        lons.push(121.40 + ((i % 6) as f32) * 0.01);
        // Large 64-bit epoch timestamps where f32 would lose precision without exact i64 compare:
        ts_ms.push(1_735_000_000_000_i64 + (i as i64) * 500);
        buckets.push(format!("GRP_{}", i % 4));
    }

    let nodes = NodeFeatureTable::new(n)
        .with_f32_col("lat", lats)
        .unwrap()
        .with_f32_col("lon", lons)
        .unwrap()
        .with_i64_col("ts_ms", ts_ms)
        .unwrap()
        .with_str_col("group", &buckets)
        .unwrap()
        .with_raw_vectors(dim, raw_vecs.clone())
        .unwrap()
        .with_sparse_feature_set(sparse_fs.to_bipartite_arc().unwrap())
        .unwrap();

    // Multi-modal causal edge kernel:
    // where: v.ts_ms >= u.ts_ms && u.group == v.group
    // let s0 = 0.65 * cosine(u, v) + 0.35 * jaccard(u, v)
    // weight = s0 * exp(-0.02 * haversine(u, v))
    // edge_attr("raw_sim") = s0
    let where_expr = KernelExpr::binary(
        BinaryOp::And,
        KernelExpr::binary(
            BinaryOp::Ge,
            KernelExpr::node_attr(NodeSide::V, "ts_ms"),
            KernelExpr::node_attr(NodeSide::U, "ts_ms"),
        ),
        KernelExpr::binary(
            BinaryOp::Eq,
            KernelExpr::node_attr(NodeSide::U, "group"),
            KernelExpr::node_attr(NodeSide::V, "group"),
        ),
    );
    let sim_blend = KernelExpr::binary(
        BinaryOp::Add,
        KernelExpr::binary(
            BinaryOp::Mul,
            KernelExpr::constant(0.65),
            KernelExpr::SimCosine,
        ),
        KernelExpr::binary(
            BinaryOp::Mul,
            KernelExpr::constant(0.35),
            KernelExpr::SimJaccard,
        ),
    );
    let geo_decay = KernelExpr::unary(
        UnaryOp::Exp,
        KernelExpr::binary(
            BinaryOp::Mul,
            KernelExpr::constant(-0.02),
            KernelExpr::DistHaversine {
                lat_col: "lat".into(),
                lon_col: "lon".into(),
            },
        ),
    );
    let weight_expr = KernelExpr::Let {
        slot: 0,
        value: Box::new(sim_blend.clone()),
        body: Box::new(KernelExpr::binary(
            BinaryOp::Mul,
            KernelExpr::Local { slot: 0 },
            geo_decay,
        )),
    };

    let spec = EdgeKernelSpec::new(weight_expr.clone())
        .with_where(where_expr.clone())
        .with_top_k(5)
        .with_threshold_tau(0.20)
        .with_tile_nodes(16)
        .with_direction(EdgeDirectionMode::Forward)
        .with_edge_attr("raw_sim", sim_blend.clone());

    let g_cpu = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu).unwrap();
    assert!(g_cpu.num_edges() > 0);
    assert_eq!(
        g_cpu
            .as_csr()
            .unwrap()
            .edge_properties
            .as_ref()
            .unwrap()
            .num_rows(),
        g_cpu.num_edges()
    );

    // BucketBy("group") is exact for a kernel whose `where` requires `u.group == v.group`!
    let spec_bucket = spec.clone().with_blocking(CandidateBlocking::BucketBy {
        col: "group".into(),
    });
    let g_bucket = tg::build_from_kernel_on(&nodes, &spec_bucket, Engine::Cpu).unwrap();
    assert_csr_graphs_equal(
        g_cpu.as_csr().unwrap(),
        g_bucket.as_csr().unwrap(),
        "AllPairs vs BucketBy exact parity",
    );

    // WindowBy("ts_ms", 5000, forward_only=true), SharedFeatures, and SimHashLsh:
    let spec_win = EdgeKernelSpec::new(sim_blend.clone())
        .with_blocking(CandidateBlocking::WindowBy {
            col: "ts_ms".into(),
            window: 3_000.0,
            forward_only: true,
        })
        .with_top_k(4)
        .with_threshold_tau(0.10);
    let g_win = tg::build_from_kernel_on(&nodes, &spec_win, Engine::Cpu).unwrap();
    for u in 0..n {
        let (nbrs, _) = g_win.neighbors(u).unwrap();
        for &v in &nbrs {
            assert!((v as usize) > u && (v as usize) - u <= 6);
        }
    }

    let spec_sf = EdgeKernelSpec::new(KernelExpr::SimTversky {
        alpha: 0.7,
        beta: 0.3,
    })
    .with_blocking(CandidateBlocking::SharedFeatures { min_shared: 2 })
    .with_top_k(4)
    .with_threshold_tau(0.15);
    let g_sf = tg::build_from_kernel_on(&nodes, &spec_sf, Engine::Cpu).unwrap();
    assert!(g_sf.num_edges() > 0);

    let spec_lsh = EdgeKernelSpec::new(KernelExpr::SimCosine)
        .with_blocking(CandidateBlocking::SimHashLsh {
            num_tables: 6,
            bits_per_table: 6,
            seed: 42,
        })
        .with_top_k(4)
        .with_threshold_tau(0.2);
    let g_lsh = tg::build_from_kernel_on(&nodes, &spec_lsh, Engine::Cpu).unwrap();
    assert!(g_lsh.num_edges() > 0);

    // Two-stage `map_edges_kernel` refinement:
    let refine_spec = EdgeKernelSpec::new(KernelExpr::binary(
        BinaryOp::Mul,
        KernelExpr::EdgeWeight,
        KernelExpr::constant(2.0),
    ))
    .with_where(KernelExpr::binary(
        BinaryOp::Ge,
        KernelExpr::EdgeAttr {
            col: "raw_sim".into(),
        },
        KernelExpr::constant(0.35),
    ))
    .with_top_k(3);
    let g_refined = g_cpu.map_edges_kernel(Some(&nodes), &refine_spec).unwrap();
    assert!(g_refined.num_edges() <= g_cpu.num_edges());

    // Distributed 3-worker CPU parity on `build_from_kernel`:
    let mut cpu_workers: Vec<WorkerServer> = Vec::new();
    let cpu_cluster = if tg::has_flight_transport() {
        cpu_workers = (0..3)
            .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Cpu).unwrap())
            .collect();
        let cpu_addrs: Vec<String> = cpu_workers
            .iter()
            .map(|w| w.local_addr().to_string())
            .collect();
        tg::connect_cluster(cpu_addrs, Some("dist_kernel_cpu")).unwrap()
    } else {
        tg::register_inproc_cluster(3, Some("dist_kernel_cpu_inproc")).unwrap()
    };
    let g_dist_cpu = tg::build_from_kernel_on(&nodes, &spec, cpu_cluster.engine()).unwrap();
    assert_csr_graphs_equal(
        g_cpu.as_csr().unwrap(),
        g_dist_cpu.as_csr().unwrap(),
        "CPU vs 3-Worker Distributed build_from_kernel",
    );
    assert_eq!(
        g_cpu.as_csr().unwrap().edge_properties,
        g_dist_cpu.as_csr().unwrap().edge_properties
    );
    let symmetric = spec.clone().with_direction(EdgeDirectionMode::Undirected);
    let local = tg::build_from_kernel_on(&nodes, &symmetric, Engine::Cpu).unwrap();
    let remote = tg::build_from_kernel_on(&nodes, &symmetric, cpu_cluster.engine()).unwrap();
    assert!(!local.is_directed() && !remote.is_directed());
    let (a, b) = (local.as_csr().unwrap(), remote.as_csr().unwrap());
    assert_csr_graphs_equal(a, b, "undirected rule choices");
    assert_eq!(a.edge_properties, b.edge_properties);
    assert_eq!(a.node_names, b.node_names);
    for w in &mut cpu_workers {
        w.shutdown();
    }

    // Physical GPU & 3-worker Distributed GPU parity (or fail-fast when GPU absent):
    if tg::has_gpu_backend() {
        // GPU scoring has no on-device edge property evaluator. Never
        // turn this explicit request into an unannounced CPU projection.
        assert!(matches!(
            tg::build_from_kernel_on(&nodes, &spec, Engine::Gpu),
            Err(Error::BackendUnsupported { .. })
        ));
        let mut score_only = spec.clone();
        score_only.edge_attrs.clear();
        let g_gpu = tg::build_from_kernel_on(&nodes, &score_only, Engine::Gpu).unwrap();
        assert_csr_graphs_equal(
            g_cpu.as_csr().unwrap(),
            g_gpu.as_csr().unwrap(),
            "CPU vs Physical GPU runtime WGSL build_from_kernel",
        );

        let mut gpu_workers: Vec<WorkerServer> = Vec::new();
        let gpu_cluster = if tg::has_flight_transport() {
            gpu_workers = (0..3)
                .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Gpu).unwrap())
                .collect();
            let gpu_addrs: Vec<String> = gpu_workers
                .iter()
                .map(|w| w.local_addr().to_string())
                .collect();
            tg::connect_cluster(gpu_addrs, Some("dist_kernel_gpu")).unwrap()
        } else {
            tg::register_inproc_cluster_with_engine(3, Some("dist_kernel_gpu_inproc"), Engine::Gpu)
                .unwrap()
        };
        let g_dist_gpu = tg::build_from_kernel_on(&nodes, &spec, gpu_cluster.engine()).unwrap();
        assert_csr_graphs_equal(
            g_cpu.as_csr().unwrap(),
            g_dist_gpu.as_csr().unwrap(),
            "CPU vs 3-Worker Distributed GPU build_from_kernel",
        );
        for w in &mut gpu_workers {
            w.shutdown();
        }
    } else {
        assert!(matches!(
            tg::build_from_kernel_on(&nodes, &spec, Engine::Gpu).unwrap_err(),
            Error::BackendNotAvailable { .. }
        ));
    }

    // Zero-Edge `ImplicitGraph` ($O(N \cdot D)$) exact parity vs materialized $N(N-1)$ explicit Graph:
    let m_nodes = 32_usize;
    let m_dim = 6_usize;
    let mut q_fac = Vec::with_capacity(m_nodes * m_dim);
    let mut k_fac = Vec::with_capacity(m_nodes * m_dim);
    for i in 0..m_nodes {
        for d in 0..m_dim {
            q_fac.push(0.15 + (((i * 7 + d * 3) % 11) as f32) * 0.1);
            k_fac.push(0.10 + (((i * 5 + d * 11 + 2) % 13) as f32) * 0.08);
        }
    }
    let ig = ImplicitGraph::from_factors(
        m_nodes,
        m_dim,
        &q_fac,
        Some(&k_fac),
        ImplicitFeatureMap::Identity,
        None,
    )
    .unwrap();

    let mut dense_edges = Vec::with_capacity(m_nodes * (m_nodes - 1));
    for u in 0..m_nodes {
        for v in 0..m_nodes {
            if u == v {
                continue;
            }
            let mut dot = 0.0_f32;
            for d in 0..m_dim {
                dot += q_fac[u * m_dim + d] * k_fac[v * m_dim + d];
            }
            dense_edges.push((u as u32, v as u32, dot));
        }
    }
    let g_explicit = tg::import_edges(Some(m_nodes), &dense_edges, true).unwrap();

    assert_f32_slices_close(
        &g_explicit
            .pagerank_on(0.85, 60, 1e-7, Engine::Cpu)
            .unwrap()
            .scores,
        &ig.pagerank(0.85, 60, 1e-7).unwrap().scores,
        1e-5,
        "ImplicitGraph vs Explicit N(N-1) PageRank",
    );
    assert_f32_slices_close(
        &g_explicit
            .ppr_on(&[0, 5], 0.85, 60, 1e-7, Engine::Cpu)
            .unwrap()
            .scores,
        &ig.ppr(&[0, 5], 0.85, 60, 1e-7).unwrap().scores,
        1e-5,
        "ImplicitGraph vs Explicit N(N-1) PPR",
    );
    let hits_exp = g_explicit.hits_on(60, 1e-7, Engine::Cpu).unwrap();
    let hits_ig = ig.hits(60, 1e-7).unwrap();
    assert_f32_slices_close(
        &hits_exp.hubs,
        &hits_ig.hubs,
        1e-5,
        "ImplicitGraph HITS hubs",
    );
    assert_f32_slices_close(
        &hits_exp.authorities,
        &hits_ig.authorities,
        1e-5,
        "ImplicitGraph HITS authorities",
    );
    assert_f32_slices_close(
        &g_explicit
            .eigenvector_centrality_on(80, 1e-7, Engine::Cpu)
            .unwrap()
            .scores,
        &ig.eigenvector_centrality(80, 1e-7).unwrap().scores,
        1e-5,
        "ImplicitGraph Eigenvector Centrality",
    );
    assert_f32_slices_close(
        &g_explicit
            .katz_centrality_on(0.005, 1.0, 60, 1e-7, Engine::Cpu)
            .unwrap()
            .scores,
        &ig.katz_centrality(0.005, 1.0, 60, 1e-7).unwrap().scores,
        1e-5,
        "ImplicitGraph Katz Centrality",
    );

    // Also verify `ShiftedCosine` & FAVOR+ `PositiveRandomRbf` produce valid Markov distributions:
    let ig_rbf = ImplicitGraph::from_factors(
        m_nodes,
        m_dim,
        &q_fac,
        None,
        ImplicitFeatureMap::PositiveRandomRbf {
            out_dim: 32,
            gamma: 0.5,
            seed: 2026,
        },
        None,
    )
    .unwrap();
    let pr_rbf = ig_rbf.pagerank(0.85, 50, 1e-6).unwrap().scores;
    assert!((pr_rbf.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    let top_g = ig.materialize_topk(4, 0.0).unwrap();
    assert_eq!(top_g.num_edges(), m_nodes * 4);
}

#[test]
fn parity_programmable_propagate_semirings_cpu_ooc_gpu_and_distributed() {
    use tidegraph::{
        BinaryOp, KernelExpr, NodeFeatureTable, NodeSide, PropagateDirection, PropagateReduceOp,
        PropagateSpec,
    };

    // Power-law super-hub graph (`in_degree(0) = 74 >= 64`, `out_degree(0) = 74 >= 64`) + isolated node 89:
    let n = 90_usize;
    let mut edges = Vec::new();
    for leaf in 1..=74_u32 {
        let w_in = 0.25 + ((leaf % 7) as f32) * 0.08;
        let w_out = 0.20 + ((leaf % 5) as f32) * 0.10;
        edges.push((leaf, 0, w_in));
        edges.push((0, leaf, w_out));
        if leaf < 74 {
            edges.push((leaf, leaf + 1, 0.45));
        }
    }
    for extra in 75..89_u32 {
        edges.push((extra, (extra % 10) + 1, 0.55));
        edges.push(((extra % 10) + 1, extra, 0.35));
    }
    let g_mem = tg::import_edges(Some(n), &edges, true).unwrap();

    let root = tg_core::artifact::staging_dir(&std::env::temp_dir()).unwrap();
    let gar_dir = root.join("propagation");
    g_mem.export_graphar(&gar_dir, 20).unwrap();
    let g_ooc = tg::import_graphar(&gar_dir, tg::LoadMode::Lazy).unwrap();
    assert!(g_ooc.is_disk_scanned());

    let mut base_risk = vec![0.0_f32; n];
    base_risk[0] = 0.90;
    base_risk[12] = 0.75;
    let suscept: Vec<f32> = (0..n).map(|i| 0.3 + ((i % 5) as f32) * 0.1).collect();
    let nt = NodeFeatureTable::new(n)
        .with_f32_col("suscept", suscept)
        .unwrap();

    // 1. Noisy-OR Risk Contagion:
    // msg(u -> v) = u.state * clamp(e.weight * 0.5, 0, 1) * v.suscept
    // reduce = NoisyOr
    // update(v) = max(v.init, agg)
    let noisy_spec = PropagateSpec::new(
        base_risk.clone(),
        KernelExpr::binary(
            BinaryOp::Mul,
            KernelExpr::CurrentState { side: NodeSide::U },
            KernelExpr::binary(
                BinaryOp::Mul,
                KernelExpr::clamp(
                    KernelExpr::binary(
                        BinaryOp::Mul,
                        KernelExpr::EdgeWeight,
                        KernelExpr::constant(0.5),
                    ),
                    KernelExpr::constant(0.0),
                    KernelExpr::constant(1.0),
                ),
                KernelExpr::node_attr(NodeSide::V, "suscept"),
            ),
        ),
    )
    .with_node_features(nt)
    .with_reduce_op(PropagateReduceOp::NoisyOr)
    .with_update_expr(KernelExpr::binary(
        BinaryOp::Max,
        KernelExpr::InitStateV,
        KernelExpr::Agg,
    ))
    .with_max_iters(15)
    .with_tol_l1(1e-6);

    // 2. Max-Min Widest Bottleneck Capacity Path from source 0:
    let mut cap_init = vec![0.0_f32; n];
    cap_init[0] = 100.0;
    let widest_spec = PropagateSpec::new(
        cap_init,
        KernelExpr::binary(
            BinaryOp::Min,
            KernelExpr::CurrentState { side: NodeSide::U },
            KernelExpr::EdgeWeight,
        ),
    )
    .with_active_expr(KernelExpr::binary(
        BinaryOp::Gt,
        KernelExpr::CurrentState { side: NodeSide::U },
        KernelExpr::constant(0.0),
    ))
    .with_reduce_op(PropagateReduceOp::Max)
    .with_update_expr(KernelExpr::select(
        KernelExpr::HasMsg,
        KernelExpr::binary(
            BinaryOp::Max,
            KernelExpr::CurrentState { side: NodeSide::V },
            KernelExpr::Agg,
        ),
        KernelExpr::CurrentState { side: NodeSide::V },
    ))
    .with_max_iters(12)
    .with_tol_l1(1e-6);

    // 3. Multi-Channel (`channels = 2`) Undirected GCN Mean Feature Diffusion:
    let mut gcn_init = Vec::with_capacity(n * 2);
    for i in 0..n {
        gcn_init.push(((i % 7) as f32) * 0.2);
        gcn_init.push(((i % 11) as f32) * 0.1);
    }
    let gcn_spec = PropagateSpec::new(gcn_init, KernelExpr::CurrentState { side: NodeSide::U })
        .with_channels(2)
        .with_direction(PropagateDirection::Undirected)
        .with_reduce_op(PropagateReduceOp::Mean)
        .with_update_expr(KernelExpr::select(
            KernelExpr::HasMsg,
            KernelExpr::binary(
                BinaryOp::Add,
                KernelExpr::binary(
                    BinaryOp::Mul,
                    KernelExpr::constant(0.3),
                    KernelExpr::InitStateV,
                ),
                KernelExpr::binary(BinaryOp::Mul, KernelExpr::constant(0.7), KernelExpr::Agg),
            ),
            KernelExpr::InitStateV,
        ))
        .with_max_iters(8)
        .with_tol_l1(1e-6);

    // 4. Reverse `InToOut` discounted reward pull:
    let mut rev_init = vec![0.0_f32; n];
    rev_init[50] = 10.0;
    let rev_spec = PropagateSpec::new(
        rev_init,
        KernelExpr::binary(
            BinaryOp::Mul,
            KernelExpr::constant(0.5),
            KernelExpr::CurrentState { side: NodeSide::U },
        ),
    )
    .with_direction(PropagateDirection::InToOut)
    .with_reduce_op(PropagateReduceOp::Max)
    .with_update_expr(KernelExpr::select(
        KernelExpr::HasMsg,
        KernelExpr::binary(BinaryOp::Max, KernelExpr::InitStateV, KernelExpr::Agg),
        KernelExpr::InitStateV,
    ))
    .with_max_iters(10)
    .with_tol_l1(1e-6);

    let mut cpu_workers: Vec<WorkerServer> = Vec::new();
    let dist_cpu = if tg::has_flight_transport() {
        cpu_workers = (0..3)
            .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Cpu).unwrap())
            .collect();
        let cpu_addrs: Vec<String> = cpu_workers
            .iter()
            .map(|w| w.local_addr().to_string())
            .collect();
        tg::connect_cluster(cpu_addrs, Some("dist_prop_cpu")).unwrap()
    } else {
        tg::register_inproc_cluster(3, Some("dist_prop_cpu_inproc")).unwrap()
    };

    let mut gpu_workers: Vec<WorkerServer> = Vec::new();
    let dist_gpu = if tg::has_gpu_backend() {
        if tg::has_flight_transport() {
            gpu_workers = (0..3)
                .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Gpu).unwrap())
                .collect();
            let addrs: Vec<String> = gpu_workers
                .iter()
                .map(|w| w.local_addr().to_string())
                .collect();
            Some(tg::connect_cluster(addrs, Some("dist_prop_gpu")).unwrap())
        } else {
            Some(
                tg::register_inproc_cluster_with_engine(
                    3,
                    Some("dist_prop_gpu_inproc"),
                    Engine::Gpu,
                )
                .unwrap(),
            )
        }
    } else {
        None
    };

    let shared = tg::register_inproc_cluster(7, Some("propagate_shared_cpu")).unwrap();
    for (spec_name, spec) in [
        ("Noisy-OR Risk Contagion", &noisy_spec),
        ("Max-Min Widest Bottleneck", &widest_spec),
        ("2-Channel Undirected GCN Mean", &gcn_spec),
        ("InToOut Reverse Discounted Pull", &rev_spec),
    ] {
        let ref_cpu = g_mem.propagate_on(spec, Engine::Cpu).unwrap();
        let res_ooc = g_ooc.propagate_on(spec, Engine::Cpu).unwrap();
        assert_f32_slices_close(
            &ref_cpu.states,
            &res_ooc.states,
            1e-5,
            &format!("{spec_name}: CPU InMemory vs CPU DiskScanned OOC"),
        );

        for graph in [&g_mem, &g_ooc] {
            let actual = graph.propagate_on(spec, shared.engine()).unwrap();
            assert_f32_slices_close(&ref_cpu.states, &actual.states, 1e-5, spec_name);
            assert_eq!(actual.iterations, ref_cpu.iterations);
        }
        assert_eq!(shared.stats(), Default::default());
        let res_dist_mem = g_mem.propagate_on(spec, dist_cpu.engine()).unwrap();
        let res_dist_ooc = g_ooc.propagate_on(spec, dist_cpu.engine()).unwrap();
        assert_f32_slices_close(
            &ref_cpu.states,
            &res_dist_mem.states,
            1e-5,
            &format!("{spec_name}: CPU vs 3-Worker TCP Distributed CPU (InMemory)"),
        );
        assert_f32_slices_close(
            &ref_cpu.states,
            &res_dist_ooc.states,
            1e-5,
            &format!("{spec_name}: CPU vs 3-Worker TCP Distributed CPU (DiskScanned)"),
        );

        if tg::has_gpu_backend() {
            let res_gpu_mem = g_mem.propagate_on(spec, Engine::Gpu).unwrap();
            let res_gpu_ooc = g_ooc.propagate_on(spec, Engine::Gpu).unwrap();
            assert_f32_slices_close(
                &ref_cpu.states,
                &res_gpu_mem.states,
                1e-4,
                &format!("{spec_name}: CPU vs Physical GPU InMemory"),
            );
            assert_f32_slices_close(
                &ref_cpu.states,
                &res_gpu_ooc.states,
                1e-4,
                &format!("{spec_name}: CPU vs Physical GPU DiskScanned OOC"),
            );
            if let Some(ref dg) = dist_gpu {
                let res_dgpu = g_mem.propagate_on(spec, dg.engine()).unwrap();
                assert_f32_slices_close(
                    &ref_cpu.states,
                    &res_dgpu.states,
                    1e-4,
                    &format!("{spec_name}: CPU vs 3-Worker TCP Distributed GPU"),
                );
            }
        }
    }

    shared.unregister();

    // Temporal causal earliest-arrival path (`e.ts_ms >= u.state`) on temporal graph (`CPU == GPU`):
    let temp_edges = vec![
        (0_u32, 1_u32, 5.0_f32, 100_i64),
        (1, 2, 5.0, 120),  // valid: 120 >= 105 -> arrives at 2 at 125
        (1, 3, 5.0, 90),   // invalid causal edge: 90 < 105 (must be skipped!)
        (2, 3, 10.0, 130), // valid via 2: 130 >= 125 -> arrives at 3 at 140
    ];
    let g_temp = tg::import_temporal_edges(Some(4), &temp_edges, true).unwrap();
    let inf = 1.0e15_f32;
    let temp_spec = PropagateSpec::new(
        vec![0.0, inf, inf, inf],
        KernelExpr::binary(
            BinaryOp::Add,
            KernelExpr::EdgeTimestamp,
            KernelExpr::EdgeWeight,
        ),
    )
    .with_active_expr(KernelExpr::binary(
        BinaryOp::And,
        KernelExpr::binary(
            BinaryOp::Lt,
            KernelExpr::CurrentState { side: NodeSide::U },
            KernelExpr::constant(1.0e14),
        ),
        KernelExpr::binary(
            BinaryOp::Ge,
            KernelExpr::EdgeTimestamp,
            KernelExpr::CurrentState { side: NodeSide::U },
        ),
    ))
    .with_reduce_op(PropagateReduceOp::Min)
    .with_update_expr(KernelExpr::select(
        KernelExpr::HasMsg,
        KernelExpr::binary(
            BinaryOp::Min,
            KernelExpr::CurrentState { side: NodeSide::V },
            KernelExpr::Agg,
        ),
        KernelExpr::CurrentState { side: NodeSide::V },
    ))
    .with_max_iters(6)
    .with_tol_l1(1e-5);

    let temp_cpu = g_temp.propagate_on(&temp_spec, Engine::Cpu).unwrap();
    assert_f32_slices_close(
        &temp_cpu.states,
        &[0.0, 105.0, 125.0, 140.0],
        1e-3,
        "Temporal causal earliest-arrival path",
    );
    if tg::has_gpu_backend() {
        let temp_gpu = g_temp.propagate_on(&temp_spec, Engine::Gpu).unwrap();
        assert_f32_slices_close(
            &temp_cpu.states,
            &temp_gpu.states,
            1e-3,
            "Temporal causal earliest-arrival CPU vs GPU",
        );
    }

    for w in &mut cpu_workers {
        w.shutdown();
    }
    for w in &mut gpu_workers {
        w.shutdown();
    }
    drop(g_ooc);
    std::fs::remove_dir_all(root).unwrap();
}
