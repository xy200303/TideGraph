//! Four-level `Engine` priority, explicit-GPU fail-fast, and CPU-vs-GPU VRAM/cluster parity.
#![allow(unused_imports)]

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use super::fixtures::*;
use super::reference::*;
use tidegraph::{
    self as tg, AnalyticsOp, AnalyticsPlugin, BackendTier, BackingKind, BuildOpts, CsrGraph,
    Engine, Error, FeatureSet, GraphView, PageRankResult, QualityObjective, Support,
    UNREACHABLE_HOP, WorkerServer,
};

#[test]
fn strict_explicit_gpu_fail_fast_and_four_level_engine_priority() {
    let g = tg::import_edges(Some(4), &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], false).unwrap();
    let feats = generate_powerlaw_feature_dataset(16, true);

    // 1. CPU-only exact algorithms MUST fail fast with BackendUnsupported when GPU is explicitly requested!
    assert!(matches!(
        feats
            .implicit_ppr_on(&[0], 0.85, 5, 1e-5, Engine::Gpu)
            .unwrap_err(),
        Error::BackendUnsupported { .. }
    ));
    let err_leiden = g
        .leiden_on(1.0, QualityObjective::Modularity, Engine::Gpu)
        .unwrap_err();
    assert!(matches!(err_leiden, Error::BackendUnsupported { .. }));

    let err_scc = g.scc_on(Engine::GpuWgpu).unwrap_err();
    assert!(matches!(err_scc, Error::BackendUnsupported { .. }));

    // In CPU-only builds (`not(feature = "gpu")`), GPU-supported operators (`build_jaccard`,
    // `triangles`, `lpa`, `k_core`) fail fast with `BackendNotAvailable` rather than silently
    // running on CPU:
    #[cfg(not(feature = "gpu"))]
    {
        assert!(matches!(
            feats
                .build_jaccard_on(&BuildOpts::new(4, 0.3), Engine::Gpu)
                .unwrap_err(),
            Error::BackendNotAvailable { .. }
        ));
        assert!(matches!(
            g.triangles_on(Engine::Gpu).unwrap_err(),
            Error::BackendNotAvailable { .. }
        ));
        assert!(matches!(
            g.lpa_on(4, Engine::GpuWgpu).unwrap_err(),
            Error::BackendNotAvailable { .. }
        ));
        assert!(matches!(
            g.k_core_on(Engine::Gpu).unwrap_err(),
            Error::BackendNotAvailable { .. }
        ));
    }

    // Operators with no GPU kernel must fail fast with BackendUnsupported on every machine.
    assert!(matches!(
        g.louvain_on(1.0, Engine::Gpu).unwrap_err(),
        Error::BackendUnsupported { .. }
    ));
    assert!(matches!(
        g.mst_on(Engine::Gpu).unwrap_err(),
        Error::BackendUnsupported { .. }
    ));
    assert!(matches!(
        g.degree_centrality_on(false, Engine::Gpu).unwrap_err(),
        Error::BackendUnsupported { .. }
    ));
    assert!(matches!(
        g.betweenness_centrality_on(Some(2), true, Engine::Gpu)
            .unwrap_err(),
        Error::BackendUnsupported { .. }
    ));
    assert!(matches!(
        g.closeness_centrality_on(None, Engine::Gpu).unwrap_err(),
        Error::BackendUnsupported { .. }
    ));
    assert!(matches!(
        g.harmonic_centrality_on(None, Engine::Gpu).unwrap_err(),
        Error::BackendUnsupported { .. }
    ));

    // Unattached GraphScope placeholder reports BackendUnsupported for unsupported ops and
    // BackendNotAvailable for supported ops when no session is attached:
    assert!(matches!(
        g.scc_on(Engine::named("graphscope")).unwrap_err(),
        Error::BackendUnsupported { .. }
    ));
    assert!(matches!(
        g.pagerank_on(0.85, 10, 1e-6, Engine::named("graphscope"))
            .unwrap_err(),
        Error::BackendNotAvailable { .. }
    ));

    // 2. Verify thread-local scoped `with_engine` priority (`single-call > with_engine > Auto`)
    // without mutating process-global state concurrently across parallel test threads:
    tg::with_engine(Engine::Gpu, || {
        assert_eq!(tg::current_engine().unwrap(), Engine::Gpu);
        // Under scoped Engine::Gpu, calling CPU-only `g.leiden(1.0)` must fail fast!
        assert!(g.leiden(1.0).is_err());

        // Inner scoped `with_engine(Engine::Cpu, ...)` overrides outer `Engine::Gpu`:
        let scoped_hops = tg::with_engine(Engine::Cpu, || {
            assert_eq!(tg::current_engine().unwrap(), Engine::Cpu);
            let leiden_ok = g.leiden(1.0).unwrap();
            assert!(leiden_ok.num_communities >= 1);
            g.bfs(0).unwrap()
        });
        assert_eq!(scoped_hops[3], 3);
        assert_ne!(scoped_hops[3], UNREACHABLE_HOP);

        // Single-call `_on(Engine::Cpu)` overrides active `Engine::Gpu`:
        let pr_cpu = g.pagerank_on(0.85, 20, 1e-6, Engine::Cpu).unwrap();
        assert_eq!(pr_cpu.scores.len(), 4);
    });
}

#[cfg(feature = "gpu")]
#[test]
fn parity_cpu_vs_gpu_kernels_and_persistent_vram_csr_cache() {
    if !tg::has_gpu_backend() {
        eprintln!("no physical adapter, GPU kernel parity not run");
        return;
    }
    let features = generate_powerlaw_feature_dataset(128, true);
    let opts = BuildOpts::new(8, 0.25).with_tile_nodes(64);

    // 1. DOPH MinHash & Exact PPJoin Rarity-Prefix Jaccard CPU == GPU
    let g_cpu = features.build_minhash_on(&opts, Engine::Cpu).unwrap();
    let g_gpu = features.build_minhash_on(&opts, Engine::Gpu).unwrap();
    assert_csr_graphs_equal(
        g_cpu.as_csr().unwrap(),
        g_gpu.as_csr().unwrap(),
        "DOPH MinHash Cpu vs Gpu",
    );

    let jac_opts = BuildOpts::new(8, 0.25).with_tile_nodes(40);
    let jac_w_cpu = features.build_jaccard_on(&jac_opts, Engine::Cpu).unwrap();
    let jac_w_gpu = features.build_jaccard_on(&jac_opts, Engine::Gpu).unwrap();
    assert_csr_graphs_equal(
        jac_w_cpu.as_csr().unwrap(),
        jac_w_gpu.as_csr().unwrap(),
        "Weighted IDF PPJoin Jaccard Cpu vs Gpu (multi-tile)",
    );

    let features_unweighted = generate_powerlaw_feature_dataset(96, false);
    let jac_u_cpu = features_unweighted
        .build_jaccard_on(&jac_opts, Engine::Cpu)
        .unwrap();
    let jac_u_gpu = features_unweighted
        .build_jaccard_on(&jac_opts, Engine::Gpu)
        .unwrap();
    assert_csr_graphs_equal(
        jac_u_cpu.as_csr().unwrap(),
        jac_u_gpu.as_csr().unwrap(),
        "Unweighted PPJoin Jaccard Cpu vs Gpu (multi-tile)",
    );

    // 2. Cosine KNN (f32 and f16 mixed-precision) CPU == GPU
    let mut flat = vec![0.0_f32; 64 * 17];
    for i in 0..64 {
        flat[i * 17 + (i % 4)] = 1.0;
        flat[i * 17 + ((i + 1) % 17)] = 0.25;
        flat[i * 17 + 16] = ((i % 7) as f32) * 0.05;
    }
    let vecs = tg::load_vectors(&flat, 17, None).unwrap();
    let knn_cpu = vecs
        .build_cosine_knn_on(&BuildOpts::new(5, 0.3), Engine::Cpu)
        .unwrap();
    let knn_gpu = vecs
        .build_cosine_knn_on(&BuildOpts::new(5, 0.3), Engine::Gpu)
        .unwrap();
    assert_csr_graphs_equal(
        knn_cpu.as_csr().unwrap(),
        knn_gpu.as_csr().unwrap(),
        "Cosine KNN f32 Cpu vs Gpu",
    );

    let f16_opts = BuildOpts::new(5, 0.3).with_tile_nodes(25).with_f16(true);
    let knn_f16_cpu = vecs.build_cosine_knn_on(&f16_opts, Engine::Cpu).unwrap();
    let knn_f16_gpu = vecs.build_cosine_knn_on(&f16_opts, Engine::Gpu).unwrap();
    assert_csr_graphs_equal(
        knn_f16_cpu.as_csr().unwrap(),
        knn_f16_gpu.as_csr().unwrap(),
        "Cosine KNN f16 Mixed-Precision Cpu vs Gpu (odd dim=17, multi-tile)",
    );

    // 2b. Physical GPU Triangles, Clustering Coefficient, K-Core & LPA parity on InMemory graph:
    let tri_cpu = jac_w_cpu.triangles_on(Engine::Cpu).unwrap();
    let tri_gpu = jac_w_cpu.triangles_on(Engine::Gpu).unwrap();
    assert_eq!(
        tri_cpu.total_triangles, tri_gpu.total_triangles,
        "Triangles total_triangles Cpu vs Gpu"
    );
    assert_eq!(
        tri_cpu.per_node_triangles, tri_gpu.per_node_triangles,
        "Triangles per_node_triangles Cpu vs Gpu"
    );
    assert_f32_slices_close(
        &tri_cpu.local_clustering,
        &tri_gpu.local_clustering,
        1e-5,
        "Triangles local_clustering Cpu vs Gpu",
    );
    assert!((tri_cpu.average_clustering - tri_gpu.average_clustering).abs() < 1e-5);
    assert!((tri_cpu.transitivity - tri_gpu.transitivity).abs() < 1e-5);

    let cc_cpu = jac_w_cpu.clustering_coefficient_on(Engine::Cpu).unwrap();
    let cc_gpu = jac_w_cpu.clustering_coefficient_on(Engine::Gpu).unwrap();
    assert_f32_slices_close(&cc_cpu, &cc_gpu, 1e-5, "ClusteringCoefficient Cpu vs Gpu");

    let kcore_cpu = jac_w_cpu.k_core_on(Engine::Cpu).unwrap();
    let kcore_gpu = jac_w_cpu.k_core_on(Engine::Gpu).unwrap();
    assert_eq!(kcore_cpu, kcore_gpu, "K-Core Cpu vs Gpu");

    let lpa_cpu = jac_w_cpu.lpa_on(25, Engine::Cpu).unwrap();
    let lpa_gpu = jac_w_cpu.lpa_on(25, Engine::Gpu).unwrap();
    assert_eq!(lpa_cpu.labels, lpa_gpu.labels, "LPA labels Cpu vs Gpu");
    assert_eq!(lpa_cpu.num_communities, lpa_gpu.num_communities);
    assert!(
        (lpa_cpu.modularity - lpa_gpu.modularity).abs() < 1e-5,
        "LPA modularity Cpu={} vs Gpu={}",
        lpa_cpu.modularity,
        lpa_gpu.modularity
    );

    // 3. Persistent VRAM CSR cache across PageRank -> Eigenvector -> Katz -> BFS -> SSSP -> WCC:
    assert!(!g_cpu.has_gpu_cache());
    let pr_gpu = g_cpu.pagerank_on(0.85, 50, 1e-6, Engine::Gpu).unwrap();
    assert!(
        g_cpu.has_gpu_cache(),
        "expected VRAM CSR handle cached after first GPU op"
    );
    let pr_ref = g_cpu.pagerank_on(0.85, 50, 1e-6, Engine::Cpu).unwrap();
    assert_f32_slices_close(&pr_ref.scores, &pr_gpu.scores, 1e-4, "PageRank Cpu vs Gpu");

    let bfs_gpu = g_cpu.bfs_on(0, Engine::Gpu).unwrap();
    let bfs_ref = g_cpu.bfs_on(0, Engine::Cpu).unwrap();
    assert_eq!(bfs_ref, bfs_gpu, "BFS Cpu vs Gpu");

    let sssp_gpu = g_cpu.sssp_on(0, 0.5, Engine::Gpu).unwrap();
    let sssp_ref = g_cpu.sssp_on(0, 0.5, Engine::Cpu).unwrap();
    assert_f32_slices_close(&sssp_ref, &sssp_gpu, 1e-4, "SSSP Cpu vs Gpu");

    let wcc_gpu = g_cpu.wcc_on(Engine::Gpu).unwrap();
    let wcc_ref = g_cpu.wcc_on(Engine::Cpu).unwrap();
    assert_eq!(wcc_ref, wcc_gpu, "WCC Cpu vs Gpu");

    g_cpu.clear_gpu_cache();
    assert!(!g_cpu.has_gpu_cache());

    // 4. Explicit super-hub graph (`in_degree == 96 >= HUB_DEGREE_THRESHOLD(64)`) exercising
    //    cooperative 64-thread workgroup WGSL shaders AND out-of-core `DiskScanned` GPU streaming:
    let mut hub_edges = Vec::new();
    for leaf in 1..=96_u32 {
        hub_edges.push((leaf, 0, 0.5 + ((leaf % 7) as f32) * 0.1));
        if leaf < 96 {
            hub_edges.push((leaf, leaf + 1, 0.3));
        }
    }
    hub_edges.push((0, 1, 1.0));
    let g_hub = tg::import_edges(Some(97), &hub_edges, true).unwrap();

    assert_f32_slices_close(
        &g_hub
            .pagerank_on(0.85, 60, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &g_hub
            .pagerank_on(0.85, 60, 1e-6, Engine::Gpu)
            .unwrap()
            .scores,
        1e-4,
        "Super-Hub Cooperative Workgroup PageRank Cpu vs Gpu",
    );
    let hits_hub_cpu = g_hub.hits_on(60, 1e-6, Engine::Cpu).unwrap();
    let hits_hub_gpu = g_hub.hits_on(60, 1e-6, Engine::Gpu).unwrap();
    assert_f32_slices_close(
        &hits_hub_cpu.authorities,
        &hits_hub_gpu.authorities,
        1e-4,
        "Super-Hub Cooperative Workgroup HITS Auth Cpu vs Gpu",
    );
    assert_f32_slices_close(
        &hits_hub_cpu.hubs,
        &hits_hub_gpu.hubs,
        1e-4,
        "Super-Hub Cooperative Workgroup HITS Hubs Cpu vs Gpu",
    );
    assert_eq!(
        g_hub.bfs_on(1, Engine::Cpu).unwrap(),
        g_hub.bfs_on(1, Engine::Gpu).unwrap(),
        "Super-Hub Cooperative Workgroup BFS Cpu vs Gpu",
    );
    assert_f32_slices_close(
        &g_hub.sssp_on(1, 0.5, Engine::Cpu).unwrap(),
        &g_hub.sssp_on(1, 0.5, Engine::Gpu).unwrap(),
        1e-4,
        "Super-Hub Cooperative Workgroup SSSP Cpu vs Gpu",
    );

    // 5. True out-of-core `DiskScanned` GPU streaming (`*_ooc_gpu_wgpu`, zero full-graph VRAM CSR cache):
    let gpu_tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let gpu_ooc_dir = std::env::temp_dir().join(format!("tidegraph_gpu_ooc_{}", gpu_tag));
    g_hub.export_graphar(&gpu_ooc_dir, 24).unwrap();
    let g_hub_scan = tg::import_graphar(&gpu_ooc_dir, tg::LoadMode::Lazy).unwrap();
    assert!(g_hub_scan.is_disk_scanned());

    let pr_ooc_gpu = g_hub_scan.pagerank_on(0.85, 60, 1e-6, Engine::Gpu).unwrap();
    assert!(
        !g_hub_scan.has_gpu_cache(),
        "DiskScanned out-of-core GPU streaming must not materialize full GpuCsrHandle"
    );
    assert_f32_slices_close(
        &g_hub
            .pagerank_on(0.85, 60, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &pr_ooc_gpu.scores,
        1e-4,
        "Out-of-Core DiskScanned GPU PageRank vs CPU",
    );
    assert_f32_slices_close(
        &g_hub
            .ppr_on(&[0, 10], 0.85, 60, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &g_hub_scan
            .ppr_on(&[0, 10], 0.85, 60, 1e-6, Engine::Gpu)
            .unwrap()
            .scores,
        1e-4,
        "Out-of-Core DiskScanned GPU PPR vs CPU",
    );
    // Fit both columns and a single GraphAr entry. Each two-edge source
    // needs one normalization factor shared across two pages.
    let mut segmented = Vec::with_capacity(97);
    let report = g_hub_scan
        .pagerank_batches(
            tg::PageRankParams {
                alpha: 0.85,
                max_iters: 60,
                tol_l1: 1e-6,
            },
            tg::BatchOptions {
                engine: Some(Engine::Cpu),
                host_limit_bytes: Some(1530),
                scratch_limit_bytes: Some(0),
                ..Default::default()
            },
            |_, batch| {
                segmented.extend_from_slice(batch);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(report.plan.edge_page_entries, Some(1));
    assert_eq!(
        report.work.weights_read_ahead,
        95 * u64::from(report.work.iterations)
    );
    assert_f32_slices_close(
        &segmented,
        &pr_ooc_gpu.scores,
        1e-4,
        "split GraphAr rows vs GPU",
    );
    eprintln!("verified CPU single-entry GraphAr pages against physical GPU PageRank");
    assert_f32_slices_close(
        &g_hub
            .katz_centrality_on(0.05, 1.0, 60, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &g_hub_scan
            .katz_centrality_on(0.05, 1.0, 60, 1e-6, Engine::Gpu)
            .unwrap()
            .scores,
        1e-4,
        "Out-of-Core DiskScanned GPU Katz vs CPU",
    );
    let hits_ooc_gpu = g_hub_scan.hits_on(60, 1e-6, Engine::Gpu).unwrap();
    assert_f32_slices_close(
        &hits_hub_cpu.authorities,
        &hits_ooc_gpu.authorities,
        1e-4,
        "Out-of-Core DiskScanned GPU HITS Auth vs CPU",
    );
    assert_eq!(
        g_hub.bfs_on(1, Engine::Cpu).unwrap(),
        g_hub_scan.bfs_on(1, Engine::Gpu).unwrap(),
        "Out-of-Core DiskScanned GPU BFS vs CPU",
    );
    assert_f32_slices_close(
        &g_hub.sssp_on(1, 0.5, Engine::Cpu).unwrap(),
        &g_hub_scan.sssp_on(1, 0.5, Engine::Gpu).unwrap(),
        1e-4,
        "Out-of-Core DiskScanned GPU SSSP vs CPU",
    );
    assert_eq!(
        g_hub.wcc_on(Engine::Cpu).unwrap(),
        g_hub_scan.wcc_on(Engine::Gpu).unwrap(),
        "Out-of-Core DiskScanned GPU WCC vs CPU",
    );
    assert_eq!(
        g_hub.k_core_on(Engine::Cpu).unwrap(),
        g_hub_scan.k_core_on(Engine::Gpu).unwrap(),
        "Out-of-Core DiskScanned GPU K-Core vs CPU",
    );
    assert_eq!(
        g_hub.triangles_on(Engine::Cpu).unwrap().total_triangles,
        g_hub_scan
            .triangles_on(Engine::Gpu)
            .unwrap()
            .total_triangles,
        "Out-of-Core DiskScanned GPU Triangles vs CPU",
    );
    assert_eq!(
        g_hub.lpa_on(20, Engine::Cpu).unwrap().labels,
        g_hub_scan.lpa_on(20, Engine::Gpu).unwrap().labels,
        "Out-of-Core DiskScanned GPU LPA vs CPU",
    );
    let _ = std::fs::remove_dir_all(&gpu_ooc_dir);
}

#[cfg(feature = "gpu")]
#[test]
fn parity_distributed_gpu_workers_tcp_and_inproc_all_17_ops() {
    use tidegraph::WorkerServer;

    // Power-law super-hub graph (`in_degree(0) >= 72`, `out_degree(0) >= 72` > 64-thread hub threshold)
    // with cross-partition triangles, weighted edges, and a dangling/isolated vertex (node 98):
    let mut edges = Vec::new();
    for leaf in 1..=76_u32 {
        let w_in = 0.4 + ((leaf % 9) as f32) * 0.1;
        let w_out = 0.3 + ((leaf % 5) as f32) * 0.15;
        edges.push((leaf, 0, w_in));
        edges.push((0, leaf, w_out));
        if leaf < 76 {
            edges.push((leaf, leaf + 1, 0.6));
            edges.push((leaf + 1, leaf, 0.5));
        }
        if leaf + 2 <= 76 && leaf % 3 == 0 {
            edges.push((leaf, leaf + 2, 0.45));
        }
    }
    for extra in 77..98_u32 {
        let anchor = (extra % 12) + 1;
        edges.push((extra, anchor, 0.7));
        edges.push((anchor, extra, 0.65));
        if extra + 1 < 98 {
            edges.push((extra, extra + 1, 0.5));
        }
    }
    // Node 98 is isolated (degree 0, testing dangling mass & isolated WCC/K-Core/Triangles/LPA)!
    let g_ref = tg::import_edges(Some(99), &edges, true).unwrap();

    if !tg::has_gpu_backend() {
        // Headless software-only environment: explicit GPU workers must fail fast with BackendNotAvailable!
        if tg::has_flight_transport() {
            let mut w = WorkerServer::spawn("127.0.0.1:0", Engine::Gpu).unwrap();
            let c = tg::connect_cluster(
                vec![w.local_addr().to_string()],
                Some("dist_headless_no_gpu"),
            )
            .unwrap();
            assert!(matches!(
                g_ref.pagerank_on(0.85, 20, 1e-6, c.engine()).unwrap_err(),
                Error::BackendNotAvailable { .. }
            ));
            w.shutdown();
        } else {
            let c = tg::register_inproc_cluster_with_engine(
                1,
                Some("dist_headless_no_gpu_inproc"),
                Engine::Gpu,
            )
            .unwrap();
            assert!(matches!(
                g_ref.pagerank_on(0.85, 20, 1e-6, c.engine()).unwrap_err(),
                Error::BackendNotAvailable { .. }
            ));
        }
        return;
    }

    let features = generate_powerlaw_feature_dataset(72, true);
    let mut flat_vecs = vec![0.0_f32; 54 * 16];
    for i in 0..54 {
        flat_vecs[i * 16 + (i % 5)] = 1.0;
        flat_vecs[i * 16 + ((i + 2) % 16)] = 0.35;
        flat_vecs[i * 16 + 15] = ((i % 9) as f32) * 0.06;
    }
    let vecs = tg::load_vectors(&flat_vecs, 16, None).unwrap();

    // Precompute single-node CPU reference outputs across all 17 distributed operators:
    let sim_opts = BuildOpts::new(6, 0.25).with_tile_nodes(24);
    let jac_cpu = features.build_jaccard_on(&sim_opts, Engine::Cpu).unwrap();
    let mh_cpu = features.build_minhash_on(&sim_opts, Engine::Cpu).unwrap();
    let knn_opts = BuildOpts::new(5, 0.25).with_tile_nodes(20);
    let knn_cpu = vecs.build_cosine_knn_on(&knn_opts, Engine::Cpu).unwrap();
    let ippr_cpu = features
        .implicit_ppr_on(&[0, 11], 0.85, 35, 1e-6, Engine::Cpu)
        .unwrap();

    let deg_u_cpu = g_ref.degree_centrality_on(false, Engine::Cpu).unwrap();
    let deg_w_cpu = g_ref.degree_centrality_on(true, Engine::Cpu).unwrap();
    let pr_cpu = g_ref.pagerank_on(0.85, 60, 1e-6, Engine::Cpu).unwrap();
    let ppr_cpu = g_ref.ppr_on(&[0, 25], 0.85, 60, 1e-6, Engine::Cpu).unwrap();
    let eig_cpu = g_ref
        .eigenvector_centrality_on(80, 1e-6, Engine::Cpu)
        .unwrap();
    let katz_cpu = g_ref
        .katz_centrality_on(0.01, 1.0, 60, 1e-6, Engine::Cpu)
        .unwrap();
    let hits_cpu = g_ref.hits_on(60, 1e-6, Engine::Cpu).unwrap();
    let bfs_cpu = g_ref.bfs_on(1, Engine::Cpu).unwrap();
    let sssp_cpu = g_ref.sssp_on(1, 0.5, Engine::Cpu).unwrap();
    let wcc_cpu = g_ref.wcc_on(Engine::Cpu).unwrap();
    let kcore_cpu = g_ref.k_core_on(Engine::Cpu).unwrap();
    let lpa_cpu = g_ref.lpa_on(25, Engine::Cpu).unwrap();
    let tri_cpu = g_ref.triangles_on(Engine::Cpu).unwrap();
    let cc_cpu = g_ref.clustering_coefficient_on(Engine::Cpu).unwrap();

    // Launch 3-worker InProc GPU cluster and (when `flight` feature is enabled) 3-worker Flight GPU cluster:
    let mut tcp_workers: Vec<WorkerServer> = Vec::new();
    let tcp_cluster = if tg::has_flight_transport() {
        tcp_workers = (0..3)
            .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Gpu).unwrap())
            .collect();
        let tcp_addrs: Vec<String> = tcp_workers
            .iter()
            .map(|w| w.local_addr().to_string())
            .collect();
        let c = tg::connect_cluster(tcp_addrs, Some("dist_tcp_gpu_all17")).unwrap();
        c.ping_all().unwrap();
        Some(c)
    } else {
        assert!(matches!(
            WorkerServer::spawn("127.0.0.1:0", Engine::Gpu),
            Err(Error::BackendNotAvailable { .. })
        ));
        None
    };

    let inproc_cluster =
        tg::register_inproc_cluster_with_engine(3, Some("dist_inproc_gpu_all17"), Engine::Gpu)
            .unwrap();

    let mut gpu_clusters: Vec<(&str, Engine)> =
        vec![("3-Worker InProc GPU", inproc_cluster.engine())];
    if let Some(ref c) = tcp_cluster {
        gpu_clusters.insert(0, ("3-Worker Flight GPU", c.engine()));
    }

    for (label, dist_eng) in gpu_clusters {
        // 1-3: Construction operators (`build_jaccard`, `build_minhash`, `build_cosine_knn`)
        let jac_dist = features
            .build_jaccard_on(&sim_opts, dist_eng.clone())
            .unwrap();
        assert_csr_graphs_equal(
            jac_cpu.as_csr().unwrap(),
            jac_dist.as_csr().unwrap(),
            &format!("{label}: build_jaccard"),
        );

        let mh_dist = features
            .build_minhash_on(&sim_opts, dist_eng.clone())
            .unwrap();
        assert_csr_graphs_equal(
            mh_cpu.as_csr().unwrap(),
            mh_dist.as_csr().unwrap(),
            &format!("{label}: build_minhash"),
        );

        let knn_dist = vecs
            .build_cosine_knn_on(&knn_opts, dist_eng.clone())
            .unwrap();
        assert_csr_graphs_equal(
            knn_cpu.as_csr().unwrap(),
            knn_dist.as_csr().unwrap(),
            &format!("{label}: build_cosine_knn"),
        );

        // 4: Bipartite `implicit_ppr`
        let ippr_dist = features
            .implicit_ppr_on(&[0, 11], 0.85, 35, 1e-6, dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(
            &ippr_cpu.node_scores,
            &ippr_dist.node_scores,
            1e-4,
            &format!("{label}: implicit_ppr node_scores"),
        );
        assert_f32_slices_close(
            &ippr_cpu.entity_scores,
            &ippr_dist.entity_scores,
            1e-4,
            &format!("{label}: implicit_ppr entity_scores"),
        );

        // 5-17: All 13 Graph topology/mining analytics operators
        assert_f32_slices_close(
            &deg_u_cpu,
            &g_ref.degree_centrality_on(false, dist_eng.clone()).unwrap(),
            1e-5,
            &format!("{label}: unweighted degree_centrality"),
        );
        assert_f32_slices_close(
            &deg_w_cpu,
            &g_ref.degree_centrality_on(true, dist_eng.clone()).unwrap(),
            1e-5,
            &format!("{label}: weighted degree_centrality"),
        );
        assert_f32_slices_close(
            &pr_cpu.scores,
            &g_ref
                .pagerank_on(0.85, 60, 1e-6, dist_eng.clone())
                .unwrap()
                .scores,
            1e-4,
            &format!("{label}: pagerank"),
        );
        assert_f32_slices_close(
            &ppr_cpu.scores,
            &g_ref
                .ppr_on(&[0, 25], 0.85, 60, 1e-6, dist_eng.clone())
                .unwrap()
                .scores,
            1e-4,
            &format!("{label}: ppr"),
        );
        assert_f32_slices_close(
            &eig_cpu.scores,
            &g_ref
                .eigenvector_centrality_on(80, 1e-6, dist_eng.clone())
                .unwrap()
                .scores,
            1e-4,
            &format!("{label}: eigenvector_centrality"),
        );
        assert_f32_slices_close(
            &katz_cpu.scores,
            &g_ref
                .katz_centrality_on(0.01, 1.0, 60, 1e-6, dist_eng.clone())
                .unwrap()
                .scores,
            1e-4,
            &format!("{label}: katz_centrality"),
        );
        let hits_dist = g_ref.hits_on(60, 1e-6, dist_eng.clone()).unwrap();
        assert_f32_slices_close(
            &hits_cpu.hubs,
            &hits_dist.hubs,
            1e-4,
            &format!("{label}: hits hubs"),
        );
        assert_f32_slices_close(
            &hits_cpu.authorities,
            &hits_dist.authorities,
            1e-4,
            &format!("{label}: hits authorities"),
        );
        assert_eq!(
            bfs_cpu,
            g_ref.bfs_on(1, dist_eng.clone()).unwrap(),
            "{label}: bfs"
        );
        assert_f32_slices_close(
            &sssp_cpu,
            &g_ref.sssp_on(1, 0.5, dist_eng.clone()).unwrap(),
            1e-4,
            &format!("{label}: sssp"),
        );
        assert_eq!(
            wcc_cpu,
            g_ref.wcc_on(dist_eng.clone()).unwrap(),
            "{label}: wcc"
        );
        assert_eq!(
            kcore_cpu,
            g_ref.k_core_on(dist_eng.clone()).unwrap(),
            "{label}: k_core"
        );

        let lpa_dist = g_ref.lpa_on(25, dist_eng.clone()).unwrap();
        assert_eq!(lpa_cpu.labels, lpa_dist.labels, "{label}: lpa labels");
        assert_eq!(lpa_cpu.num_communities, lpa_dist.num_communities);
        assert!(
            (lpa_cpu.modularity - lpa_dist.modularity).abs() < 1e-4,
            "{label}: lpa modularity cpu={} vs dist_gpu={}",
            lpa_cpu.modularity,
            lpa_dist.modularity
        );

        let tri_dist = g_ref.triangles_on(dist_eng.clone()).unwrap();
        assert_eq!(
            tri_cpu.total_triangles, tri_dist.total_triangles,
            "{label}: total_triangles"
        );
        assert_eq!(
            tri_cpu.per_node_triangles, tri_dist.per_node_triangles,
            "{label}: per_node_triangles"
        );
        assert_f32_slices_close(
            &tri_cpu.local_clustering,
            &tri_dist.local_clustering,
            1e-5,
            &format!("{label}: local_clustering"),
        );
        assert!((tri_cpu.average_clustering - tri_dist.average_clustering).abs() < 1e-5);
        assert!((tri_cpu.transitivity - tri_dist.transitivity).abs() < 1e-5);

        assert_f32_slices_close(
            &cc_cpu,
            &g_ref.clustering_coefficient_on(dist_eng).unwrap(),
            1e-5,
            &format!("{label}: clustering_coefficient"),
        );
    }

    // Also verify DiskScanned GraphAr partition delivery into persistent worker VRAM.
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let gar_dir = std::env::temp_dir().join(format!("tidegraph_dist_gpu_gar_{}", tag));
    g_ref.export_graphar(&gar_dir, 25).unwrap();
    let g_scan = tg::import_graphar(&gar_dir, tg::LoadMode::Lazy).unwrap();
    assert!(g_scan.is_disk_scanned());
    let active_gpu_cluster = tcp_cluster.as_ref().unwrap_or(&inproc_cluster);
    assert_f32_slices_close(
        &pr_cpu.scores,
        &g_scan
            .pagerank_on(0.85, 60, 1e-6, active_gpu_cluster.engine())
            .unwrap()
            .scores,
        1e-4,
        "3-Worker Distributed GPU DiskScanned GraphAr PageRank",
    );
    assert_eq!(
        tri_cpu.total_triangles,
        g_scan
            .triangles_on(active_gpu_cluster.engine())
            .unwrap()
            .total_triangles,
        "3-Worker Distributed GPU DiskScanned GraphAr Triangles",
    );
    let _ = std::fs::remove_dir_all(&gar_dir);

    if active_gpu_cluster.peers().is_empty() {
        assert!(active_gpu_cluster.pull_stats().boundary_value_bytes > 0);
        assert_eq!(active_gpu_cluster.pull_stats().peer_requests, 0);
    } else {
        assert!(active_gpu_cluster.stats().tx_bytes > 0);
    }
    for w in &mut tcp_workers {
        w.shutdown();
    }
}
