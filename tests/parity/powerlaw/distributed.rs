//! Single-node vs 3-worker distributed TCP Flight and in-process superstep mesh parity.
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
fn parity_single_node_vs_single_process_distributed_tcp_and_inproc_mesh() {
    let features = generate_powerlaw_feature_dataset(120, true);
    let top_k = 8;
    let tau = 0.35_f32;
    let opts = BuildOpts::new(top_k, tau).with_tile_nodes(120);

    let g_single = features.build_jaccard_on(&opts, Engine::Cpu).unwrap();
    let pr_cpu = g_single.pagerank_on(0.85, 50, 1e-6, Engine::Cpu).unwrap();
    let ippr_cpu = features
        .implicit_ppr_on(&[0, 15], 0.85, 40, 1e-6, Engine::Cpu)
        .unwrap();
    let hits_cpu = g_single.hits_on(60, 1e-6, Engine::Cpu).unwrap();
    let sssp_cpu = g_single.sssp_on(0, 0.5, Engine::Cpu).unwrap();
    let kcore_cpu = g_single.k_core_on(Engine::Cpu).unwrap();
    let lpa_cpu = g_single.lpa_on(30, Engine::Cpu).unwrap();
    let tri_cpu = g_single.triangles_on(Engine::Cpu).unwrap();
    let leiden_cpu = g_single
        .leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)
        .unwrap();

    let vec_n = 72_usize;
    let vec_dim = 24_usize;
    let mut vec_seed = 0x55AA_1234_9876_CAFE_u64;
    let mut flat_vecs = Vec::with_capacity(vec_n * vec_dim);
    for i in 0..vec_n {
        let cl = i % 4;
        for d in 0..vec_dim {
            let noise = ((next_rand(&mut vec_seed) % 1000) as f32 / 1000.0) - 0.5;
            let sig = if d / 6 == cl { 2.0 } else { 0.0 };
            flat_vecs.push(sig + noise * 0.25);
        }
    }
    let vecs = tg::load_vectors(&flat_vecs, vec_dim, None).unwrap();
    let knn_opts = BuildOpts::new(6, 0.40).with_tile_nodes(25);
    let g_knn_cpu = vecs.build_cosine_knn_on(&knn_opts, Engine::Cpu).unwrap();

    if !tg::has_flight_transport() {
        assert!(matches!(
            WorkerServer::spawn("127.0.0.1:0", Engine::Cpu),
            Err(Error::BackendNotAvailable { .. })
        ));
    } else {
        // 1. Spawn 3 Arrow Flight `DoExchange` workers (`WorkerServer::spawn`):
        let mut workers: Vec<WorkerServer> = (0..3)
            .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Cpu).unwrap())
            .collect();
        let peer_addrs: Vec<String> = workers.iter().map(|w| w.local_addr().to_string()).collect();

        let cluster = tg::connect_cluster(peer_addrs, Some("dist_tcp_test")).unwrap();
        cluster.ping_all().unwrap();
        let dist_eng = cluster.engine();

        // Distributed similarity & dense vector graph construction parity (Jaccard, MinHash, Cosine KNN):
        let g_dist = features.build_jaccard_on(&opts, dist_eng.clone()).unwrap();
        assert_csr_graphs_equal(
            g_single.as_csr().unwrap(),
            g_dist.as_csr().unwrap(),
            "SingleNode vs 3-Worker Arrow Flight Mesh Jaccard",
        );

        let g_mh_cpu = features.build_minhash_on(&opts, Engine::Cpu).unwrap();
        let g_mh_dist = features.build_minhash_on(&opts, dist_eng.clone()).unwrap();
        assert_csr_graphs_equal(
            g_mh_cpu.as_csr().unwrap(),
            g_mh_dist.as_csr().unwrap(),
            "SingleNode vs 3-Worker Arrow Flight Mesh MinHash",
        );

        let g_knn_dist = vecs
            .build_cosine_knn_on(&knn_opts, dist_eng.clone())
            .unwrap();
        assert_csr_graphs_equal(
            g_knn_cpu.as_csr().unwrap(),
            g_knn_dist.as_csr().unwrap(),
            "SingleNode vs 3-Worker Arrow Flight Mesh Cosine KNN",
        );

        // Distributed zero-materialization bipartite `implicit_ppr` parity (InMemory FeatureSet):
        let ippr_dist = features
            .implicit_ppr_on(&[0, 15], 0.85, 40, 1e-6, dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(
            &ippr_cpu.node_scores,
            &ippr_dist.node_scores,
            1e-5,
            "Implicit PPR node_scores SingleNode vs 3-Worker TCP Mesh",
        );
        assert_f32_slices_close(
            &ippr_cpu.entity_scores,
            &ippr_dist.entity_scores,
            1e-5,
            "Implicit PPR entity_scores SingleNode vs 3-Worker TCP Mesh",
        );

        // Distributed analytics parity (all 13 distributed graph operators):
        let pr_cpu = g_single.pagerank_on(0.85, 50, 1e-6, Engine::Cpu).unwrap();
        let pr_dist = g_single
            .pagerank_on(0.85, 50, 1e-6, dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(
            &pr_cpu.scores,
            &pr_dist.scores,
            1e-5,
            "PageRank SingleNode vs 3-Worker TCP Mesh",
        );

        let ppr_cpu = g_single
            .ppr_on(&[0, 15], 0.85, 50, 1e-6, Engine::Cpu)
            .unwrap();
        let ppr_dist = g_single
            .ppr_on(&[0, 15], 0.85, 50, 1e-6, dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(
            &ppr_cpu.scores,
            &ppr_dist.scores,
            1e-5,
            "PPR SingleNode vs 3-Worker TCP Mesh",
        );

        let eig_cpu = g_single
            .eigenvector_centrality_on(60, 1e-6, Engine::Cpu)
            .unwrap();
        let eig_dist = g_single
            .eigenvector_centrality_on(60, 1e-6, dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(
            &eig_cpu.scores,
            &eig_dist.scores,
            1e-5,
            "EigenvectorCentrality SingleNode vs 3-Worker TCP Mesh",
        );

        let katz_cpu = g_single
            .katz_centrality_on(0.05, 1.0, 60, 1e-6, Engine::Cpu)
            .unwrap();
        let katz_dist = g_single
            .katz_centrality_on(0.05, 1.0, 60, 1e-6, dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(
            &katz_cpu.scores,
            &katz_dist.scores,
            1e-5,
            "KatzCentrality SingleNode vs 3-Worker TCP Mesh",
        );

        let hits_cpu = g_single.hits_on(60, 1e-6, Engine::Cpu).unwrap();
        let hits_dist = g_single.hits_on(60, 1e-6, dist_eng.clone()).unwrap();
        assert_f32_slices_close(
            &hits_cpu.hubs,
            &hits_dist.hubs,
            1e-5,
            "HITS Hubs SingleNode vs 3-Worker TCP Mesh",
        );
        assert_f32_slices_close(
            &hits_cpu.authorities,
            &hits_dist.authorities,
            1e-5,
            "HITS Authorities SingleNode vs 3-Worker TCP Mesh",
        );

        let deg_cpu = g_single.degree_centrality_on(true, Engine::Cpu).unwrap();
        let deg_dist = g_single
            .degree_centrality_on(true, dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(&deg_cpu, &deg_dist, 1e-6, "DegreeCentrality TCP Mesh");

        assert_eq!(
            g_single.wcc_on(Engine::Cpu).unwrap(),
            g_single.wcc_on(dist_eng.clone()).unwrap(),
            "WCC SingleNode vs 3-Worker TCP Mesh"
        );
        assert_eq!(
            g_single.bfs_on(0, Engine::Cpu).unwrap(),
            g_single.bfs_on(0, dist_eng.clone()).unwrap(),
            "BFS SingleNode vs 3-Worker TCP Mesh"
        );

        let sssp_cpu = g_single.sssp_on(0, 0.5, Engine::Cpu).unwrap();
        let sssp_dist = g_single.sssp_on(0, 0.5, dist_eng.clone()).unwrap();
        assert_f32_slices_close(
            &sssp_cpu,
            &sssp_dist,
            1e-5,
            "SSSP SingleNode vs 3-Worker TCP Mesh",
        );

        // Negative edge weight in SSSP must return an error rather than silently looping:
        let neg_g = tg::import_edges(Some(3), &[(0, 1, 1.0), (1, 2, -0.5)], true).unwrap();
        assert!(neg_g.sssp_on(0, 0.5, dist_eng.clone()).is_err());

        let kcore_cpu = g_single.k_core_on(Engine::Cpu).unwrap();
        let kcore_dist = g_single.k_core_on(dist_eng.clone()).unwrap();
        assert_eq!(
            kcore_cpu, kcore_dist,
            "K-Core SingleNode vs 3-Worker TCP Mesh"
        );

        let lpa_cpu = g_single.lpa_on(30, Engine::Cpu).unwrap();
        let lpa_dist = g_single.lpa_on(30, dist_eng.clone()).unwrap();
        assert_eq!(
            lpa_cpu.labels, lpa_dist.labels,
            "LPA labels SingleNode vs 3-Worker TCP Mesh"
        );
        assert_eq!(lpa_cpu.num_communities, lpa_dist.num_communities);
        assert!(
            (lpa_cpu.modularity - lpa_dist.modularity).abs() < 1e-5,
            "LPA modularity mismatch: cpu={} vs dist={}",
            lpa_cpu.modularity,
            lpa_dist.modularity
        );

        let tri_cpu = g_single.triangles_on(Engine::Cpu).unwrap();
        let tri_dist = g_single.triangles_on(dist_eng.clone()).unwrap();
        assert_eq!(
            tri_cpu.total_triangles, tri_dist.total_triangles,
            "Triangles total_triangles SingleNode vs 3-Worker TCP Mesh"
        );
        assert_eq!(
            tri_cpu.per_node_triangles, tri_dist.per_node_triangles,
            "Triangles per_node_triangles SingleNode vs 3-Worker TCP Mesh"
        );
        assert_f32_slices_close(
            &tri_cpu.local_clustering,
            &tri_dist.local_clustering,
            1e-6,
            "Triangles local_clustering SingleNode vs 3-Worker TCP Mesh",
        );
        assert!((tri_cpu.average_clustering - tri_dist.average_clustering).abs() < 1e-6);
        assert!((tri_cpu.transitivity - tri_dist.transitivity).abs() < 1e-6);

        let cc_cpu = g_single.clustering_coefficient_on(Engine::Cpu).unwrap();
        let cc_dist = g_single
            .clustering_coefficient_on(dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(
            &cc_cpu,
            &cc_dist,
            1e-6,
            "ClusteringCoefficient SingleNode vs 3-Worker TCP Mesh",
        );

        // DiskScanned GraphAr streams one owned partition per worker with no shared mount.
        let dist_tag = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dist_tmp = std::env::temp_dir().join(format!("tidegraph_dist_graphar_{}", dist_tag));
        let dist_gar = dist_tmp.join("shard_direct.graphar");
        g_single.export_graphar(&dist_gar, 32).unwrap();
        let g_scan_dist = tg::import_graphar(&dist_gar, tg::LoadMode::Lazy).unwrap();
        assert!(g_scan_dist.is_disk_scanned());

        let pr_dist_gar = g_scan_dist
            .pagerank_on(0.85, 50, 1e-6, dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(
            &pr_cpu.scores,
            &pr_dist_gar.scores,
            1e-5,
            "PageRank DiskScanned GraphAr Owned Partition vs CPU",
        );
        assert_eq!(
            g_single.wcc_on(Engine::Cpu).unwrap(),
            g_scan_dist.wcc_on(dist_eng.clone()).unwrap(),
            "WCC DiskScanned GraphAr Owned Partition vs CPU",
        );
        assert_eq!(
            g_single.bfs_on(0, Engine::Cpu).unwrap(),
            g_scan_dist.bfs_on(0, dist_eng.clone()).unwrap(),
            "BFS DiskScanned GraphAr Owned Partition vs CPU",
        );
        let hits_scan_gar = g_scan_dist.hits_on(60, 1e-6, dist_eng.clone()).unwrap();
        assert_f32_slices_close(
            &hits_cpu.hubs,
            &hits_scan_gar.hubs,
            1e-5,
            "HITS Hubs DiskScanned GraphAr Owned Partition vs CPU",
        );
        assert_f32_slices_close(
            &hits_cpu.authorities,
            &hits_scan_gar.authorities,
            1e-5,
            "HITS Authorities DiskScanned GraphAr Owned Partition vs CPU",
        );
        assert_f32_slices_close(
            &sssp_cpu,
            &g_scan_dist.sssp_on(0, 0.5, dist_eng.clone()).unwrap(),
            1e-5,
            "SSSP DiskScanned GraphAr Owned Partition vs CPU",
        );
        assert_eq!(
            kcore_cpu,
            g_scan_dist.k_core_on(dist_eng.clone()).unwrap(),
            "K-Core DiskScanned GraphAr Owned Partition vs CPU",
        );
        let lpa_scan_gar = g_scan_dist.lpa_on(30, dist_eng.clone()).unwrap();
        assert_eq!(lpa_cpu.labels, lpa_scan_gar.labels);
        assert!((lpa_cpu.modularity - lpa_scan_gar.modularity).abs() < 1e-5);
        let tri_scan_gar = g_scan_dist.triangles_on(dist_eng.clone()).unwrap();
        assert_eq!(tri_cpu.total_triangles, tri_scan_gar.total_triangles);
        assert_eq!(tri_cpu.per_node_triangles, tri_scan_gar.per_node_triangles);

        // DiskSharded FeatureSet `implicit_ppr` across TCP workers:
        let dist_feat_csv = dist_tmp.join("dist_features.csv");
        let dist_feat_cache = dist_tmp.join("dist_feat_cache");
        let mut feat_csv_buf = String::from("node_id,items\n");
        for i in 0..36_usize {
            let c = i % 4;
            feat_csv_buf.push_str(&format!("N{:03},HUB_X;TAG_{};PAIR_{}_{}\n", i, c, c, i % 3));
        }
        std::fs::write(&dist_feat_csv, feat_csv_buf).unwrap();
        let f_scan_opts = tg::FeatureLoadOpts::new()
            .with_columns("node_id", "items")
            .with_item_sep(';')
            .with_weighted_idf(true)
            .with_tile_nodes(8)
            .with_cache_dir(&dist_feat_cache);
        let fs_disk =
            tg::load_features_csv(&dist_feat_csv, &f_scan_opts.with_mode(tg::LoadMode::Lazy))
                .unwrap();
        assert!(fs_disk.is_disk_scanned());
        let ippr_disk_cpu = fs_disk
            .implicit_ppr_on(&[0, 5], 0.85, 30, 1e-6, Engine::Cpu)
            .unwrap();
        let ippr_disk_dist = fs_disk
            .implicit_ppr_on(&[0, 5], 0.85, 30, 1e-6, dist_eng.clone())
            .unwrap();
        assert_f32_slices_close(
            &ippr_disk_cpu.node_scores,
            &ippr_disk_dist.node_scores,
            1e-5,
            "DiskSharded Implicit PPR node_scores vs 3-Worker TCP Mesh",
        );
        assert_f32_slices_close(
            &ippr_disk_cpu.entity_scores,
            &ippr_disk_dist.entity_scores,
            1e-5,
            "DiskSharded Implicit PPR entity_scores vs 3-Worker TCP Mesh",
        );

        // Multi-level coarsening distributed Leiden community detection over Arrow Flight workers:
        let leiden_dist = g_single
            .leiden_on(1.0, QualityObjective::Modularity, dist_eng.clone())
            .unwrap();
        assert_eq!(leiden_dist.labels.len(), g_single.num_nodes());
        assert!(
            leiden_dist.modularity >= leiden_cpu.modularity - 0.12,
            "Distributed Leiden modularity too low: dist={} vs cpu={}",
            leiden_dist.modularity,
            leiden_cpu.modularity
        );

        // Unsupported distributed operators must fail fast with BackendUnsupported:
        assert!(matches!(
            g_single.scc_on(dist_eng.clone()).unwrap_err(),
            Error::BackendUnsupported { .. }
        ));
        assert!(matches!(
            g_single.mst_on(dist_eng).unwrap_err(),
            Error::BackendUnsupported { .. }
        ));

        let stats = cluster.stats();
        assert!(stats.tx_bytes > 0 && stats.messages_sent > 0);
        for w in &mut workers {
            w.shutdown();
        }

        // 1b. Verify token authentication enforcement, persistent pooled sockets & checkpoint resume:
        let mut authed_workers: Vec<WorkerServer> = (0..2)
            .map(|_| {
                WorkerServer::spawn_with_token(
                    "127.0.0.1:0",
                    Engine::Cpu,
                    Some("tg-prod-secret-42".into()),
                )
                .unwrap()
            })
            .collect();
        let authed_addrs: Vec<String> = authed_workers
            .iter()
            .map(|w| w.local_addr().to_string())
            .collect();

        let bad_cluster = tg::connect_cluster_with_options(tg::ClusterOptions {
            peers: authed_addrs.clone(),
            name: Some("dist_bad_auth".into()),
            auth_token: Some("wrong-secret".into()),
            ..tg::ClusterOptions::default()
        })
        .unwrap();
        assert!(
            bad_cluster.ping_all().is_err(),
            "expected invalid cluster token to be rejected"
        );

        let ckpt_dir = dist_tmp.join("pull_ckpts");
        let authed_cluster = tg::connect_cluster_with_options(tg::ClusterOptions {
            peers: authed_addrs,
            name: Some("dist_authed_ckpt".into()),
            auth_token: Some("tg-prod-secret-42".into()),
            checkpoint_dir: Some(ckpt_dir.clone()),
            shared_root: None,
            checkpoint_interval: 2,
        })
        .unwrap();
        authed_cluster.ping_all().unwrap();
        // Extend only the iteration limit so the same solver can resume.
        let _partial = g_scan_dist
            .pagerank_on(0.85, 2, 1e-6, authed_cluster.engine())
            .unwrap();
        // Resume to convergence (max_iters=50, tol=1e-6) from saved checkpoint:
        let resumed = g_scan_dist
            .pagerank_on(0.85, 50, 1e-6, authed_cluster.engine())
            .unwrap();
        assert_eq!(
            authed_cluster.pull_stats().restored_bytes,
            4 * g_scan_dist.num_nodes() as u64
        );
        assert_f32_slices_close(
            &pr_cpu.scores,
            &resumed.scores,
            1e-5,
            "PageRank Authed + Checkpoint Resume Parity",
        );
        for w in &mut authed_workers {
            w.shutdown();
        }
        let _ = std::fs::remove_dir_all(&dist_tmp);
    }

    // 1c. Verify 2D Vertex-Cut Grid bounds super-hub mirror replication to <= 2*sqrt(P) - 1:
    let grid16 = tg::VertexCut2DGrid::from_world_size(16);
    assert_eq!((grid16.rows, grid16.cols), (4, 4));
    let hub_mirrors = grid16.mirror_ranks_for_vertex(0);
    assert_eq!(
        hub_mirrors.len(),
        7,
        "4 + 4 - 1 = 7 mirror ranks in 4x4 grid"
    );

    // 2. Verify 4-worker zero-socket InProcTransport sparse-boundary P2P mesh across all new ops:
    let inproc = tg::register_inproc_cluster(4, Some("dist_inproc_test")).unwrap();
    let inproc_eng = inproc.engine();
    let pr_inproc = g_single
        .pagerank_on(0.85, 50, 1e-6, inproc_eng.clone())
        .unwrap();
    assert_f32_slices_close(
        &pr_cpu.scores,
        &pr_inproc.scores,
        1e-5,
        "PageRank SingleNode vs 4-Worker InProc Sparse Boundary Mesh",
    );
    // Deduplicate source IDs per remote destination directly from the
    // original CSR, independently of the worker partitioner and transport.
    let graph = g_single.as_csr().unwrap();
    let width = graph.num_nodes.div_ceil(4);
    let mut slots = std::collections::HashSet::new();
    let mut pairs = std::collections::HashSet::new();
    for (src, span) in graph.indptr.windows(2).enumerate() {
        for &dst in &graph.indices[span[0] as usize..span[1] as usize] {
            let dest = dst as usize / width;
            if src / width != dest {
                slots.insert((src, dest));
                pairs.insert((src / width, dest));
            }
        }
    }
    let reads = inproc.pull_stats();
    assert!(!slots.is_empty());
    assert_eq!(reads.rounds, u64::from(pr_inproc.iterations));
    assert_eq!(
        reads.boundary_value_bytes,
        4 * reads.rounds * slots.len() as u64
    );
    assert_eq!(reads.boundary_batches, reads.rounds * pairs.len() as u64);
    assert_eq!(
        (
            reads.peer_requests,
            inproc.stats().tx_bytes,
            inproc.stats().rx_bytes
        ),
        (0, 0, 0)
    );
    let g_knn_inproc = vecs
        .build_cosine_knn_on(&knn_opts, inproc_eng.clone())
        .unwrap();
    assert_csr_graphs_equal(
        g_knn_cpu.as_csr().unwrap(),
        g_knn_inproc.as_csr().unwrap(),
        "Cosine KNN SingleNode vs 4-Worker InProc Mesh",
    );
    let ippr_inproc = features
        .implicit_ppr_on(&[0, 15], 0.85, 40, 1e-6, inproc_eng.clone())
        .unwrap();
    assert_f32_slices_close(
        &ippr_cpu.node_scores,
        &ippr_inproc.node_scores,
        1e-5,
        "Implicit PPR SingleNode vs 4-Worker InProc Mesh",
    );
    let hits_inproc = g_single.hits_on(60, 1e-6, inproc_eng.clone()).unwrap();
    assert_f32_slices_close(&hits_cpu.hubs, &hits_inproc.hubs, 1e-5, "HITS Hubs InProc");
    assert_f32_slices_close(
        &hits_cpu.authorities,
        &hits_inproc.authorities,
        1e-5,
        "HITS Authorities InProc",
    );
    assert_f32_slices_close(
        &sssp_cpu,
        &g_single.sssp_on(0, 0.5, inproc_eng.clone()).unwrap(),
        1e-5,
        "SSSP InProc",
    );
    assert_eq!(kcore_cpu, g_single.k_core_on(inproc_eng.clone()).unwrap());
    let lpa_inproc = g_single.lpa_on(30, inproc_eng.clone()).unwrap();
    assert_eq!(lpa_cpu.labels, lpa_inproc.labels);
    assert!((lpa_cpu.modularity - lpa_inproc.modularity).abs() < 1e-5);
    let tri_inproc = g_single.triangles_on(inproc_eng.clone()).unwrap();
    assert_eq!(tri_cpu.total_triangles, tri_inproc.total_triangles);
    assert_eq!(tri_cpu.per_node_triangles, tri_inproc.per_node_triangles);
    let leiden_inproc = g_single
        .leiden_on(1.0, QualityObjective::Modularity, inproc_eng.clone())
        .unwrap();
    assert_eq!(leiden_inproc.labels.len(), g_single.num_nodes());
    assert!(
        leiden_inproc.modularity >= leiden_cpu.modularity - 0.12,
        "InProc Distributed Leiden modularity too low: dist={} vs cpu={}",
        leiden_inproc.modularity,
        leiden_cpu.modularity
    );

    // 3. Verify dynamic custom AnalyticsPlugin registration & unregistration:
    struct ConstantMockBackend;
    impl AnalyticsPlugin for ConstantMockBackend {
        fn name(&self) -> &str {
            "mock_const"
        }
        fn tier(&self) -> BackendTier {
            BackendTier::ExternalPlugin
        }
        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }
        fn supports(&self, op: AnalyticsOp, _backing: BackingKind) -> Support {
            if op == AnalyticsOp::PageRank {
                Support::Full
            } else {
                Support::None("mock supports only pagerank")
            }
        }
        fn pagerank(
            &self,
            g: &GraphView<'_>,
            _alpha: f32,
            _max_iters: u32,
            _tol_l1: f32,
        ) -> tg::Result<PageRankResult> {
            let n = g.num_nodes();
            Ok(PageRankResult {
                scores: tg_core::process_budget()
                    .reserve_output::<f32>(n)?
                    .into_buffer(vec![0.42_f32; n])?,
                iterations: 1,
                residual_l1: 0.0,
            })
        }
    }

    let registration = tg::register_analytics_plugin(Arc::new(ConstantMockBackend)).unwrap();
    assert!(
        tg::list_backends()
            .iter()
            .any(|b| b.name == "mock_const" && b.available)
    );
    let mock_eng = Engine::parse_str("mock_const").unwrap();
    let mock_pr = g_single
        .pagerank_on(0.85, 10, 1e-6, mock_eng.clone())
        .unwrap();
    assert!((mock_pr.scores[0] - 0.42).abs() < 1e-6);
    assert!(matches!(
        g_single.wcc_on(mock_eng).unwrap_err(),
        Error::BackendUnsupported { .. }
    ));
    assert!(tg::unregister_plugin(&registration));
}

#[cfg(not(feature = "gpu"))]
#[test]
fn distributed_gpu_workers_fail_fast_without_gpu_feature() {
    use tidegraph::WorkerServer;

    let g = tg::import_edges(
        Some(6),
        &[
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 0, 1.0),
            (2, 3, 0.5),
            (3, 4, 1.0),
        ],
        false,
    )
    .unwrap();
    let fs = tg::encode_features_slice(
        &["N0".into(), "N1".into(), "N2".into(), "N3".into()],
        &[
            vec!["a".into(), "b".into()],
            vec!["a".into(), "b".into()],
            vec!["b".into(), "c".into()],
            vec!["c".into(), "d".into()],
        ],
        true,
    )
    .unwrap();
    let vs = tg::load_vectors(&[1.0, 0.0, 0.9, 0.1, 0.0, 1.0, 0.1, 0.9], 2, None).unwrap();

    // 1. In-process cluster configured with explicit `Engine::Gpu` must fail fast:
    let inproc_gpu =
        tg::register_inproc_cluster_with_engine(2, Some("dist_no_gpu_inproc"), Engine::Gpu)
            .unwrap();
    assert!(matches!(
        g.pagerank_on(0.85, 20, 1e-6, inproc_gpu.engine())
            .unwrap_err(),
        Error::BackendNotAvailable { .. }
    ));
    assert!(matches!(
        g.triangles_on(inproc_gpu.engine()).unwrap_err(),
        Error::BackendNotAvailable { .. }
    ));
    assert!(matches!(
        fs.implicit_ppr_on(&[0], 0.85, 10, 1e-6, inproc_gpu.engine())
            .unwrap_err(),
        Error::BackendNotAvailable { .. }
    ));
    assert!(matches!(
        vs.build_cosine_knn_on(&BuildOpts::new(2, 0.2), inproc_gpu.engine())
            .unwrap_err(),
        Error::BackendNotAvailable { .. }
    ));

    // Without Flight the transport fails before a remote GPU can be probed.
    if !tg::has_flight_transport() {
        assert!(matches!(
            WorkerServer::spawn("127.0.0.1:0", Engine::Gpu),
            Err(Error::BackendNotAvailable { backend, .. }) if backend == "flight"
        ));
        return;
    }

    // 2. Arrow Flight WorkerServer started with explicit `Engine::Gpu` must transmit typed
    //    `Error::BackendNotAvailable` over `DoExchange` rather than silently falling back to CPU:
    let mut w0 = WorkerServer::spawn("127.0.0.1:0", Engine::Gpu).unwrap();
    let mut w1 = WorkerServer::spawn("127.0.0.1:0", Engine::Gpu).unwrap();
    let tcp_gpu = tg::connect_cluster(
        vec![w0.local_addr().to_string(), w1.local_addr().to_string()],
        Some("dist_no_gpu_tcp"),
    )
    .unwrap();
    let err_pr = g.pagerank_on(0.85, 20, 1e-6, tcp_gpu.engine()).unwrap_err();
    assert!(
        matches!(err_pr, Error::BackendNotAvailable { .. }),
        "expected BackendNotAvailable for TCP GPU pagerank, got: {err_pr:?}"
    );
    let err_lpa = g.lpa_on(10, tcp_gpu.engine()).unwrap_err();
    assert!(
        matches!(err_lpa, Error::BackendNotAvailable { .. }),
        "expected BackendNotAvailable for TCP GPU lpa, got: {err_lpa:?}"
    );
    let err_ippr = fs
        .implicit_ppr_on(&[0], 0.85, 10, 1e-6, tcp_gpu.engine())
        .unwrap_err();
    assert!(
        matches!(err_ippr, Error::BackendNotAvailable { .. }),
        "expected BackendNotAvailable for TCP GPU implicit_ppr, got: {err_ippr:?}"
    );
    w0.shutdown();
    w1.shutdown();
}
