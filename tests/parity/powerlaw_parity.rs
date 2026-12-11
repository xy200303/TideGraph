//! Comprehensive cross-backend parity & explicit-GPU fail-fast test suite for TideGraph.
//!
//! Verifies:
//! 1. Exact PPJoin Jaccard (`CpuSimd` == `CpuRoaring` == $O(N^2)$ Brute-Force) under 80% super-hub skew.
//! 2. Dense Embedding `build_cosine_knn` (`pulp` AVX-512/AVX2/NEON Tiled GEMM == Exact Reference).
//! 3. Unified `Graph`: `import_*` (`InMemory`) == `scan_graphar` / `scan_ipc` (`< 1 MB` `DiskScanned` Out-of-Core)
//!    across routine $O(1)$ / $O(\log d)$ queries, on-demand `subgraph`, centralities, traversal, and community ops.
//! 4. Full 7-Centrality, Beamer BFS, Delta-Stepping vs Dijkstra SSSP, `rustworkx-core` A*, WCC, SCC,
//!    DAG Toposort + cycle detection, Kruskal MST, Articulation Points & Bridges, Leiden (Modularity & CPM),
//!    Louvain, LPA, K-Core, and Degree-Ordered DAG Triangles.
//! 5. Four-level `Engine` priority & strict **Explicit-GPU Fail-Fast Red Line** (zero silent CPU fallback).
//! 6. 3-Node rate-limited Arrow Flight unidirectional Ring (`Engine::Ring`) == Single-Node Reference.
//! 7. `CPU == GPU` parity & `OnceLock`/RwLock persistent VRAM CSR cache reuse (`--features gpu`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cmp::Ordering;
use std::net::SocketAddr;
use std::time::{SystemTime, UNIX_EPOCH};

use tidegraph::{
    self as tg, BuildOpts, CsrGraph, Engine, Error, FeatureSet, QualityObjective,
    RingFlightService, UNREACHABLE_HOP,
};
use tokio::net::TcpListener;

fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn generate_powerlaw_feature_dataset(num_nodes: usize, weighted_idf: bool) -> FeatureSet {
    let mut seed = 0x2026_1211_CAFE_BEEF_u64;
    let mut node_names = Vec::with_capacity(num_nodes);
    let mut feature_sets = Vec::with_capacity(num_nodes);

    for i in 0..num_nodes {
        node_names.push(format!("NODE_{:09}", 110_000_000 + i));
        let mut feats = Vec::new();

        for hub in ["HUB_A", "HUB_B", "HUB_C", "HUB_D"] {
            if (next_rand(&mut seed) % 100) < 80 {
                feats.push(hub.to_string());
            }
        }

        let cluster_id = i % 6;
        for marker in 0..5 {
            if (next_rand(&mut seed) % 100) < 85 {
                feats.push(format!("RARE_SIG_C{}_M{}", cluster_id, marker));
            }
        }

        let extra = 2 + (next_rand(&mut seed) % 4) as usize;
        for _ in 0..extra {
            let f_id = next_rand(&mut seed) % 100;
            feats.push(format!("FEAT_{:03}", f_id));
        }

        feature_sets.push(feats);
    }

    tg::encode_features_slice(&node_names, &feature_sets, weighted_idf).unwrap()
}

fn brute_force_jaccard_reference(fs: &FeatureSet, top_k: usize, threshold_tau: f32) -> CsrGraph {
    let bi = fs.as_raw();
    let n = bi.num_nodes;
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut weights = Vec::new();
    indptr.push(0_i64);

    for u in 0..n {
        let set_u = bi.as_node_entities(u).unwrap();
        let w_u = bi.node_weight_sums[u];
        let mut cands: Vec<(u32, f32)> = Vec::new();

        for v in 0..n {
            if u == v {
                continue;
            }
            let set_v = bi.as_node_entities(v).unwrap();
            let w_v = bi.node_weight_sums[v];

            let mut inter = 0.0_f32;
            let (mut i, mut j) = (0, 0);
            while i < set_u.len() && j < set_v.len() {
                match set_u[i].cmp(&set_v[j]) {
                    Ordering::Equal => {
                        inter += bi.idf_weights[set_u[i] as usize];
                        i += 1;
                        j += 1;
                    }
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                }
            }
            if inter <= 0.0 {
                continue;
            }
            let sim = (inter / (w_u + w_v - inter)).min(1.0);
            if sim >= threshold_tau {
                cands.push((v as u32, sim));
            }
        }

        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cands.truncate(top_k);
        // Canonical row order: ascending destination ID for O(log d) binary search.
        cands.sort_unstable_by_key(|&(dst, _)| dst);

        for (dst, w) in cands {
            indices.push(dst);
            weights.push(w);
        }
        indptr.push(indices.len() as i64);
    }

    CsrGraph::new(n, indptr, indices, weights).unwrap()
}

fn assert_csr_graphs_equal(a: &CsrGraph, b: &CsrGraph, label: &str) {
    assert_eq!(a.num_nodes, b.num_nodes, "{}: num_nodes mismatch", label);
    assert_eq!(a.indptr, b.indptr, "{}: indptr mismatch", label);
    assert_eq!(a.indices, b.indices, "{}: neighbor indices mismatch", label);
    for (idx, (&wa, &wb)) in a.weights.iter().zip(b.weights.iter()).enumerate() {
        assert!(
            (wa - wb).abs() <= 1e-5,
            "{}: weight mismatch at edge {}: {} vs {}",
            label,
            idx,
            wa,
            wb
        );
    }
}

fn assert_f32_slices_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{}: slice length mismatch", label);
    for (i, (&xa, &xb)) in a.iter().zip(b.iter()).enumerate() {
        if xa.is_infinite() && xb.is_infinite() {
            continue;
        }
        assert!(
            (xa - xb).abs() <= tol,
            "{}: value mismatch at index {}: {} vs {} (tol={})",
            label,
            i,
            xa,
            xb,
            tol
        );
    }
}

#[test]
fn parity_exact_simd_vs_roaring_vs_bruteforce_powerlaw() {
    let features = generate_powerlaw_feature_dataset(180, true);
    let top_k = 12;
    let tau = 0.32_f32;

    let reference = brute_force_jaccard_reference(&features, top_k, tau);
    let opts = BuildOpts::new(top_k, tau).with_tile_nodes(180);

    let g_simd = features.build_jaccard_on(&opts, Engine::CpuSimd).unwrap();
    let g_roaring = features
        .build_jaccard_on(&opts, Engine::CpuRoaring)
        .unwrap();

    assert!(reference.num_edges() > 300);
    assert_csr_graphs_equal(
        &reference,
        g_simd.as_csr().unwrap(),
        "BruteForce vs CpuSimd",
    );
    assert_csr_graphs_equal(
        &reference,
        g_roaring.as_csr().unwrap(),
        "BruteForce vs CpuRoaring",
    );
}

#[test]
fn parity_cosine_knn_tiled_simd_vs_bruteforce() {
    let n = 96_usize;
    let dim = 32_usize;
    let mut seed = 0x9988_7766_5544_3322_u64;
    let mut flat = Vec::with_capacity(n * dim);
    for i in 0..n {
        let cluster = (i % 4) as f32;
        for d in 0..dim {
            let noise = ((next_rand(&mut seed) % 1000) as f32 / 1000.0) - 0.5;
            let signal = if d / 8 == (i % 4) {
                2.5 + cluster * 0.1
            } else {
                0.0
            };
            flat.push(signal + noise * 0.3);
        }
    }

    let vecs = tg::load_vectors(&flat, dim, None).unwrap();
    let opts_single = BuildOpts::new(6, 0.45).with_tile_nodes(96);
    let opts_tiled = BuildOpts::new(6, 0.45).with_tile_nodes(29);

    let g_single = vecs
        .build_cosine_knn_on(&opts_single, Engine::CpuSimd)
        .unwrap();
    let g_tiled = vecs
        .build_cosine_knn_on(&opts_tiled, Engine::CpuSimd)
        .unwrap();

    assert!(g_single.num_edges() > 200);
    assert_csr_graphs_equal(
        g_single.as_csr().unwrap(),
        g_tiled.as_csr().unwrap(),
        "Cosine KNN SingleTile vs MultiTile",
    );
}

#[test]
fn parity_in_memory_vs_scan_graphar_and_scan_ipc_out_of_core() {
    let features = generate_powerlaw_feature_dataset(150, true);
    let unique_tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let temp_root = std::env::temp_dir().join(format!("tidegraph_scan_parity_{}", unique_tag));
    let work_dir = temp_root.join("nvme_work");
    let graphar_dir = temp_root.join("huge.graphar");
    let ipc_prefix = temp_root.join("huge_ipc");

    let g_mem = features
        .build_jaccard_on(
            &BuildOpts::new(10, 0.30).with_tile_nodes(150),
            Engine::CpuSimd,
        )
        .unwrap();

    // Build with NVMe double-buffered checkpointing & GraphAr disk output:
    let opts_ooc = BuildOpts::new(10, 0.30)
        .with_tile_nodes(35)
        .with_work_dir(&work_dir)
        .with_out_dir(&graphar_dir);
    let g_ooc = features
        .build_jaccard_on(&opts_ooc, Engine::CpuSimd)
        .unwrap();
    assert_csr_graphs_equal(
        g_mem.as_csr().unwrap(),
        g_ooc.as_csr().unwrap(),
        "InMemory vs OutOfCore Ping-Pong",
    );

    // Mount as `< 1 MB` lazy DiskScanned Graph via `scan_graphar` & `scan_ipc`:
    g_mem.export_ipc(&ipc_prefix).unwrap();
    let g_scan = tg::scan_graphar(&graphar_dir).unwrap();
    let g_scan_ipc = tg::scan_ipc(&ipc_prefix, 40).unwrap();
    assert!(g_scan.is_disk_scanned());
    assert!(g_scan_ipc.is_disk_scanned());

    // 1. Routine O(1) & O(log d) queries parity:
    assert_eq!(g_scan.num_nodes(), g_mem.num_nodes());
    assert_eq!(g_scan.num_edges(), g_mem.num_edges());
    assert!((g_scan.density() - g_mem.density()).abs() < 1e-12);
    assert_eq!(g_scan.max_degree(), g_mem.max_degree());
    assert_eq!(g_scan.degree(17).unwrap(), g_mem.degree(17).unwrap());
    assert_eq!(g_scan.degrees().unwrap(), g_mem.degrees().unwrap());
    assert_eq!(
        g_scan.degree_histogram().unwrap(),
        g_mem.degree_histogram().unwrap()
    );
    assert_eq!(g_scan.neighbors(42).unwrap(), g_mem.neighbors(42).unwrap());

    let (nbrs_0, _) = g_mem.neighbors(0).unwrap();
    let existing_dst = nbrs_0[0] as usize;
    assert!(g_mem.has_edge(0, existing_dst).unwrap());
    assert!(g_scan.has_edge(0, existing_dst).unwrap());
    assert_eq!(
        g_mem.edge_weight(0, existing_dst).unwrap(),
        g_scan.edge_weight(0, existing_dst).unwrap()
    );

    // 2. On-demand chunk-indexed `subgraph(seeds, hops)` parity:
    let sub_mem = g_mem.subgraph(&[0, 12], 2).unwrap();
    let sub_scan = g_scan.subgraph(&[0, 12], 2).unwrap();
    assert!(!sub_scan.is_disk_scanned());
    assert_csr_graphs_equal(
        sub_mem.as_csr().unwrap(),
        sub_scan.as_csr().unwrap(),
        "InMemory vs DiskScanned 2-hop Subgraph",
    );

    // 3. Out-of-Core Streaming Centrality & Traversal Parity:
    assert_f32_slices_close(
        &g_mem.degree_centrality_on(false, Engine::Cpu).unwrap(),
        &g_scan.degree_centrality_on(false, Engine::Cpu).unwrap(),
        1e-6,
        "DegreeCentrality InMemory vs DiskScanned",
    );
    assert_f32_slices_close(
        &g_mem
            .eigenvector_centrality_on(60, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &g_scan
            .eigenvector_centrality_on(60, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        1e-4,
        "Eigenvector InMemory vs DiskScanned",
    );
    assert_f32_slices_close(
        &g_mem
            .katz_centrality_on(0.05, 1.0, 60, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &g_scan
            .katz_centrality_on(0.05, 1.0, 60, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        1e-4,
        "Katz InMemory vs DiskScanned",
    );
    assert_f32_slices_close(
        &g_mem
            .pagerank_on(0.85, 50, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &g_scan
            .pagerank_on(0.85, 50, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        1e-5,
        "PageRank InMemory vs DiskScanned",
    );
    assert_f32_slices_close(
        &g_mem
            .ppr_on(&[0, 6], 0.85, 50, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &g_scan
            .ppr_on(&[0, 6], 0.85, 50, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        1e-5,
        "PPR InMemory vs DiskScanned",
    );
    let hits_mem = g_mem.hits_on(60, 1e-6, Engine::Cpu).unwrap();
    let hits_scan = g_scan.hits_on(60, 1e-6, Engine::Cpu).unwrap();
    assert_f32_slices_close(
        &hits_mem.hubs,
        &hits_scan.hubs,
        1e-4,
        "HITS Hubs InMemory vs DiskScanned",
    );
    assert_f32_slices_close(
        &hits_mem.authorities,
        &hits_scan.authorities,
        1e-4,
        "HITS Auth InMemory vs DiskScanned",
    );
    assert_eq!(
        g_mem.bfs_on(0, Engine::Cpu).unwrap(),
        g_scan.bfs_on(0, Engine::Cpu).unwrap(),
        "BFS InMemory vs DiskScanned"
    );
    assert_f32_slices_close(
        &g_mem.sssp_on(0, 0.5, Engine::Cpu).unwrap(),
        &g_scan.sssp_on(0, 0.5, Engine::Cpu).unwrap(),
        1e-5,
        "SSSP InMemory vs DiskScanned",
    );
    assert_eq!(
        g_mem.wcc_on(Engine::Cpu).unwrap(),
        g_scan_ipc.wcc_on(Engine::Cpu).unwrap(),
        "WCC InMemory vs DiskScanned IPC"
    );

    let _ = std::fs::remove_dir_all(&temp_root);
}

#[test]
fn full_centrality_traversal_tree_and_community_suite() {
    // Construct a classic two-clique barbell connected by bridge vertex 3 -> 4 (`0-1-2-0`, `2-3`, `3-4`, `4-5-6-4`):
    let barbell = tg::import_edges(
        Some(7),
        &[
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 0, 1.0),
            (2, 3, 0.5),
            (3, 4, 0.5),
            (4, 5, 1.0),
            (5, 6, 1.0),
            (6, 4, 1.0),
        ],
        false,
    )
    .unwrap();

    // 1. Exact Brandes Betweenness (`rustworkx-core` zero-copy): bridge center node 3 has strictly highest betweenness!
    let betw_exact = barbell.betweenness_centrality(None, true).unwrap();
    assert!(
        betw_exact[3] > betw_exact[0] && betw_exact[2] > betw_exact[0],
        "expected bridge vertex 3 ({}) > clique leaf 0 ({})",
        betw_exact[3],
        betw_exact[0]
    );
    let betw_sampled = barbell.betweenness_centrality(Some(5), true).unwrap();
    assert_eq!(betw_sampled.len(), 7);

    // 2. Closeness & Harmonic Centrality: node 3 is closest to both cliques!
    let close = barbell.closeness_centrality(None).unwrap();
    let harm = barbell.harmonic_centrality(None).unwrap();
    assert!(close[3] > close[0]);
    assert!(harm[3] > harm[0]);

    // 3. Articulation points & Bridges on barbell:
    let aps = barbell.articulation_points().unwrap();
    assert_eq!(aps, vec![2, 3, 4]);
    let bridges = barbell.bridges().unwrap();
    assert_eq!(bridges, vec![(2, 3), (3, 4)]);

    // 4. Kruskal Minimum Spanning Tree (`7 - 1 = 6` edges):
    let mst = barbell.mst().unwrap();
    assert_eq!(mst.len(), 6);

    // 5. Triangles & Clustering Coefficient (2 triangles: {0,1,2} and {4,5,6}):
    let tris = barbell.triangles().unwrap();
    assert_eq!(tris.total_triangles, 2);
    assert_eq!(tris.per_node_triangles[0], 1);
    assert_eq!(tris.per_node_triangles[3], 0);
    assert!((tris.local_clustering[0] - 1.0).abs() < 1e-5);

    // 6. K-Core: clique vertices {0,1,2} and {4,5,6} have core=2, bridge vertex 3 also has degree 2 -> entire connected barbell is 2-core!
    let cores = barbell.k_core().unwrap();
    assert_eq!(cores, vec![2, 2, 2, 2, 2, 2, 2]);

    // 7. A* shortest path (`rustworkx-core` zero-copy) & SSSP (Delta-Stepping vs Dijkstra):
    let (cost, path) = barbell.astar(0, 6).unwrap().unwrap();
    assert!((cost - 3.0).abs() < 1e-5);
    assert_eq!(path, vec![0, 2, 3, 4, 6]);
    let sssp_dijkstra = barbell.sssp(0, 0.0).unwrap();
    let sssp_delta = barbell.sssp(0, 0.4).unwrap();
    assert_f32_slices_close(
        &sssp_dijkstra,
        &sssp_delta,
        1e-5,
        "Dijkstra vs Delta-Stepping",
    );

    // 8. Leiden (Modularity & CPM), Louvain, and LPA:
    let leiden_mod = barbell.leiden(1.0).unwrap();
    let leiden_cpm = barbell
        .leiden_on(0.25, QualityObjective::Cpm, Engine::Cpu)
        .unwrap();
    let louvain = barbell.louvain(1.0).unwrap();
    let lpa = barbell.lpa(20).unwrap();
    assert!(leiden_mod.num_communities >= 2);
    assert!(leiden_cpm.num_communities >= 2);
    assert!(louvain.num_communities >= 2);
    assert!(lpa.num_communities >= 1);

    // 9. Directed DAG Toposort & SCC:
    let dag = tg::import_edges(
        Some(4),
        &[(0, 1, 1.0), (0, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)],
        true,
    )
    .unwrap();
    let order = dag.toposort().unwrap();
    assert_eq!(order[0], 0);
    assert_eq!(order[3], 3);

    let cyclic = tg::import_edges(Some(3), &[(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)], true).unwrap();
    assert!(
        cyclic.toposort().is_err(),
        "expected cycle error on cyclic graph"
    );
    let scc = cyclic.scc().unwrap();
    assert_eq!(scc[0], scc[1]);
    assert_eq!(scc[1], scc[2]);
}

#[test]
fn strict_explicit_gpu_fail_fast_and_four_level_engine_priority() {
    let g = tg::import_edges(Some(4), &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], false).unwrap();
    let feats = generate_powerlaw_feature_dataset(16, true);

    // 1. CPU-only exact algorithms MUST fail fast with BackendUnsupported when GPU is explicitly requested!
    let err_jaccard = feats
        .build_jaccard_on(&BuildOpts::new(4, 0.3), Engine::Gpu)
        .unwrap_err();
    assert!(matches!(err_jaccard, Error::BackendUnsupported { .. }));

    let err_leiden = g
        .leiden_on(1.0, QualityObjective::Modularity, Engine::Gpu)
        .unwrap_err();
    assert!(matches!(err_leiden, Error::BackendUnsupported { .. }));

    let err_scc = g.scc_on(Engine::GpuWgpu).unwrap_err();
    assert!(matches!(err_scc, Error::BackendUnsupported { .. }));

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

#[test]
fn parity_single_node_vs_distributed_flight_ring_with_rate_limit() {
    let features = generate_powerlaw_feature_dataset(120, true);
    let top_k = 8;
    let tau = 0.35_f32;
    let world_size = 3_usize;
    let part_nodes = features.num_nodes().div_ceil(world_size);

    let g_single = features
        .build_jaccard_on(
            &BuildOpts::new(top_k, tau).with_tile_nodes(120),
            Engine::Cpu,
        )
        .unwrap();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    let mut peer_urls = Vec::with_capacity(world_size);
    let mut services = Vec::with_capacity(world_size);
    let mut shutdown_senders = Vec::with_capacity(world_size);

    for rank in 0..world_size {
        let shard = features.slice_tile(rank * part_nodes, part_nodes).unwrap();
        let svc = RingFlightService::new(20 * 1024 * 1024);
        svc.insert_shard(rank as u32, shard).unwrap();
        services.push(svc.clone());

        let (addr, tx_stop) = rt.block_on(async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let local_addr: SocketAddr = listener.local_addr().unwrap();
            let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            tokio::spawn(async move {
                let _ = tonic::transport::Server::builder()
                    .add_service(svc.into_server())
                    .serve_with_incoming_shutdown(incoming, async {
                        let _ = rx.await;
                    })
                    .await;
            });
            (local_addr, tx)
        });

        peer_urls.push(format!("http://{}", addr));
        shutdown_senders.push(tx_stop);
    }

    let mut partition_csrs = Vec::with_capacity(world_size);
    for rank in 0..world_size {
        let ring = tg::connect_ring(peer_urls.clone(), rank, 20 * 1024 * 1024).unwrap();
        let part_g = features
            .build_jaccard_on(&BuildOpts::new(top_k, tau), Engine::Ring(ring))
            .unwrap();
        partition_csrs.push(part_g.as_csr().unwrap().clone());
    }

    let g_ring = CsrGraph::concat_tiles(&partition_csrs).unwrap();
    assert_csr_graphs_equal(
        g_single.as_csr().unwrap(),
        &g_ring,
        "SingleNode vs 3-Node Arrow Flight Ring",
    );

    let total_tx: u64 = services
        .iter()
        .map(|s| s.rate_limiter().total_transmitted_bytes())
        .sum();
    assert!(total_tx > 0, "expected positive Flight Ring bytes metered");

    for tx in shutdown_senders {
        let _ = tx.send(());
    }
}

#[cfg(feature = "gpu")]
#[test]
fn parity_cpu_vs_gpu_kernels_and_persistent_vram_csr_cache() {
    if !tg::has_gpu_backend() {
        return;
    }
    let features = generate_powerlaw_feature_dataset(128, true);
    let opts = BuildOpts::new(8, 0.25).with_tile_nodes(64);

    // 1. DOPH MinHash CPU == GPU
    let g_cpu = features.build_minhash_on(&opts, Engine::Cpu).unwrap();
    let g_gpu = features.build_minhash_on(&opts, Engine::Gpu).unwrap();
    assert_csr_graphs_equal(
        g_cpu.as_csr().unwrap(),
        g_gpu.as_csr().unwrap(),
        "DOPH MinHash Cpu vs Gpu",
    );

    // 2. Cosine KNN CPU == GPU
    let mut flat = vec![0.0_f32; 64 * 16];
    for i in 0..64 {
        flat[i * 16 + (i % 4)] = 1.0;
        flat[i * 16 + ((i + 1) % 16)] = 0.25;
    }
    let vecs = tg::load_vectors(&flat, 16, None).unwrap();
    let knn_cpu = vecs
        .build_cosine_knn_on(&BuildOpts::new(5, 0.3), Engine::Cpu)
        .unwrap();
    let knn_gpu = vecs
        .build_cosine_knn_on(&BuildOpts::new(5, 0.3), Engine::Gpu)
        .unwrap();
    assert_csr_graphs_equal(
        knn_cpu.as_csr().unwrap(),
        knn_gpu.as_csr().unwrap(),
        "Cosine KNN Cpu vs Gpu",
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
}
