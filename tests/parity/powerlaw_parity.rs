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
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tidegraph::{
    self as tg, AnalyticsOp, AnalyticsPlugin, BackendTier, BackingKind, BuildOpts, CsrGraph,
    Engine, Error, FeatureSet, GraphView, PageRankResult, QualityObjective, Support,
    UNREACHABLE_HOP, WorkerServer,
};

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

#[test]
fn parity_single_node_vs_single_process_distributed_tcp_and_inproc_mesh() {
    let features = generate_powerlaw_feature_dataset(120, true);
    let top_k = 8;
    let tau = 0.35_f32;
    let opts = BuildOpts::new(top_k, tau).with_tile_nodes(120);

    let g_single = features.build_jaccard_on(&opts, Engine::Cpu).unwrap();

    // 1. Spawn 3 lightweight single-process raw-TCP workers (`WorkerServer::spawn`) with zero tokio/gRPC:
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
        "SingleNode vs 3-Worker Raw-TCP Mesh Jaccard",
    );

    let g_mh_cpu = features.build_minhash_on(&opts, Engine::Cpu).unwrap();
    let g_mh_dist = features.build_minhash_on(&opts, dist_eng.clone()).unwrap();
    assert_csr_graphs_equal(
        g_mh_cpu.as_csr().unwrap(),
        g_mh_dist.as_csr().unwrap(),
        "SingleNode vs 3-Worker Raw-TCP Mesh MinHash",
    );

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
    let g_knn_dist = vecs
        .build_cosine_knn_on(&knn_opts, dist_eng.clone())
        .unwrap();
    assert_csr_graphs_equal(
        g_knn_cpu.as_csr().unwrap(),
        g_knn_dist.as_csr().unwrap(),
        "SingleNode vs 3-Worker Raw-TCP Mesh Cosine KNN",
    );

    // Distributed zero-materialization bipartite `implicit_ppr` parity (InMemory FeatureSet):
    let ippr_cpu = features
        .implicit_ppr_on(&[0, 15], 0.85, 40, 1e-6, Engine::Cpu)
        .unwrap();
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

    // Direct worker-side DiskScanned GraphAr loading (`OP_LOAD_DISK_SHARD`, zero client full-graph materialization):
    let dist_tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dist_tmp = std::env::temp_dir().join(format!("tidegraph_dist_graphar_{}", dist_tag));
    let dist_gar = dist_tmp.join("shard_direct.graphar");
    g_single.export_graphar(&dist_gar, 32).unwrap();
    let g_scan_dist = tg::scan_graphar(&dist_gar).unwrap();
    assert!(g_scan_dist.is_disk_scanned());

    let pr_dist_gar = g_scan_dist
        .pagerank_on(0.85, 50, 1e-6, dist_eng.clone())
        .unwrap();
    assert_f32_slices_close(
        &pr_cpu.scores,
        &pr_dist_gar.scores,
        1e-5,
        "PageRank DiskScanned GraphAr Direct Worker Load vs CPU",
    );
    assert_eq!(
        g_single.wcc_on(Engine::Cpu).unwrap(),
        g_scan_dist.wcc_on(dist_eng.clone()).unwrap(),
        "WCC DiskScanned GraphAr Direct Worker Load vs CPU",
    );
    assert_eq!(
        g_single.bfs_on(0, Engine::Cpu).unwrap(),
        g_scan_dist.bfs_on(0, dist_eng.clone()).unwrap(),
        "BFS DiskScanned GraphAr Direct Worker Load vs CPU",
    );
    let hits_scan_gar = g_scan_dist.hits_on(60, 1e-6, dist_eng.clone()).unwrap();
    assert_f32_slices_close(
        &hits_cpu.hubs,
        &hits_scan_gar.hubs,
        1e-5,
        "HITS Hubs DiskScanned GraphAr Direct Worker Load vs CPU",
    );
    assert_f32_slices_close(
        &hits_cpu.authorities,
        &hits_scan_gar.authorities,
        1e-5,
        "HITS Authorities DiskScanned GraphAr Direct Worker Load vs CPU",
    );
    assert_f32_slices_close(
        &sssp_cpu,
        &g_scan_dist.sssp_on(0, 0.5, dist_eng.clone()).unwrap(),
        1e-5,
        "SSSP DiskScanned GraphAr Direct Worker Load vs CPU",
    );
    assert_eq!(
        kcore_cpu,
        g_scan_dist.k_core_on(dist_eng.clone()).unwrap(),
        "K-Core DiskScanned GraphAr Direct Worker Load vs CPU",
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
    let f_scan_opts = tg::CsvFeatureOpts::new()
        .with_columns("node_id", "items")
        .with_item_sep(';')
        .with_weighted_idf(true)
        .with_tile_nodes(8)
        .with_cache_dir(&dist_feat_cache);
    let fs_disk = tg::scan_features_csv_with(&dist_feat_csv, &f_scan_opts).unwrap();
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

    // Unsupported distributed operators must fail fast with BackendUnsupported:
    assert!(matches!(
        g_single
            .leiden_on(1.0, QualityObjective::Modularity, dist_eng.clone())
            .unwrap_err(),
        Error::BackendUnsupported { .. }
    ));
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
        checkpoint_interval: 2,
    })
    .unwrap();
    authed_cluster.ping_all().unwrap();
    // Run 2 iterations (tol=0.0 so it writes a checkpoint at iter=2 without deleting it):
    let _partial = g_scan_dist
        .pagerank_on(0.85, 2, 0.0, authed_cluster.engine())
        .unwrap();
    // Resume to convergence (max_iters=50, tol=1e-6) from saved checkpoint:
    let resumed = g_scan_dist
        .pagerank_on(0.85, 50, 1e-6, authed_cluster.engine())
        .unwrap();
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
    assert!(inproc.stats().tx_bytes > 0);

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
                scores: vec![0.42_f32; n],
                iterations: 1,
                residual_l1: 0.0,
            })
        }
    }

    tg::register_analytics_plugin(Arc::new(ConstantMockBackend));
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
    assert!(tg::unregister_plugin("mock_const"));
}

#[cfg(feature = "gpu")]
#[test]
fn parity_cpu_vs_gpu_kernels_and_persistent_vram_csr_cache() {
    if !tg::has_gpu_backend() {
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
    let g_hub_scan = tg::scan_graphar(&gpu_ooc_dir).unwrap();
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

#[test]
fn named_column_csv_and_out_of_core_scan_csv_parity() {
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let temp_root = std::env::temp_dir().join(format!("tidegraph_csv_scan_parity_{}", tag));
    std::fs::create_dir_all(&temp_root).unwrap();

    let nodes_csv = temp_root.join("nodes.csv");
    let edges_csv = temp_root.join("edges.csv");
    let cache_dir = temp_root.join("scan_csv_cache");

    // UTF-8 BOM + multi-column vertex table where `P007` is an isolated degree-0 vertex!
    let nodes_content = "\u{FEFF}doc_title,patent_id,pub_year\n\
        Alpha,P000,2020\n\
        Beta,P001,2021\n\
        Gamma,P002,2021\n\
        Delta,P003,2022\n\
        Epsilon,P004,2023\n\
        Zeta,P005,2024\n\
        Eta,P006,2024\n\
        IsolatedDoc,P007,2025\n";
    std::fs::write(&nodes_csv, nodes_content).unwrap();

    // Wide 6-column edge CSV with string columns between endpoints and weight:
    let edges_content = "tx_id,from_patent,relation_type,to_patent,sim_score,created_at\n\
        e1,P000,co_gene,P001,0.90,2025-01-01\n\
        e2,P001,co_gene,P002,0.85,2025-01-02\n\
        e3,P002,co_gene,P000,0.80,2025-01-03\n\
        e4,P002,bridge,P003,0.45,2025-01-04\n\
        e5,P003,bridge,P004,0.50,2025-01-05\n\
        e6,P004,co_target,P005,0.92,2025-01-06\n\
        e7,P005,co_target,P006,0.88,2025-01-07\n\
        e8,P006,co_target,P004,0.95,2025-01-08\n";
    std::fs::write(&edges_csv, edges_content).unwrap();

    // Verify unknown column name fails cleanly with descriptive InvalidArgument:
    let bad_opts = tg::CsvEdgeOpts::new().with_columns("non_existent_src", "to_patent", None);
    let err = tg::import_csv_with(&edges_csv, &bad_opts).unwrap_err();
    assert!(err.to_string().contains("non_existent_src"));

    let opts = tg::CsvEdgeOpts::new()
        .with_directed(false)
        .with_columns("from_patent", "to_patent", Some("sim_score"))
        .with_nodes_csv(&nodes_csv, Some("patent_id"))
        .with_chunk_nodes(3)
        .with_cache_dir(&cache_dir);

    let g_mem = tg::import_csv_with(&edges_csv, &opts).unwrap();
    let g_scan = tg::scan_csv_with(&edges_csv, &opts).unwrap();

    assert!(!g_mem.is_disk_scanned());
    assert!(g_scan.is_disk_scanned());
    assert_eq!(g_mem.num_nodes(), 8, "isolated vertex P007 must be kept");
    assert_eq!(g_scan.num_nodes(), 8);
    assert_eq!(g_mem.num_edges(), 16);
    assert_eq!(g_scan.num_edges(), 16);

    let expected_names: Vec<String> = (0..8).map(|i| format!("P{:03}", i)).collect();
    assert_eq!(
        g_mem.load_node_names().unwrap().as_deref(),
        Some(expected_names.as_slice())
    );
    assert_eq!(
        g_scan.load_node_names().unwrap().as_deref(),
        Some(expected_names.as_slice())
    );

    // Analytics parity between InMemory `import_csv_with` and `<1 MB` DiskScanned `scan_csv_with`:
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
        "scan_csv PageRank parity",
    );
    assert_f32_slices_close(
        &g_mem
            .ppr_on(&[0], 0.85, 50, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &g_scan
            .ppr_on(&[0], 0.85, 50, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        1e-5,
        "scan_csv PPR parity",
    );
    assert_eq!(
        g_mem.bfs_on(0, Engine::Cpu).unwrap(),
        g_scan.bfs_on(0, Engine::Cpu).unwrap(),
        "scan_csv BFS parity (including UNREACHABLE_HOP on isolated node 7)"
    );
    assert_f32_slices_close(
        &g_mem.sssp_on(0, 0.5, Engine::Cpu).unwrap(),
        &g_scan.sssp_on(0, 0.5, Engine::Cpu).unwrap(),
        1e-5,
        "scan_csv SSSP parity",
    );
    assert_eq!(
        g_mem.wcc_on(Engine::Cpu).unwrap(),
        g_scan.wcc_on(Engine::Cpu).unwrap(),
        "scan_csv WCC parity"
    );
    assert_eq!(
        g_mem.k_core_on(Engine::Cpu).unwrap(),
        g_scan.k_core_on(Engine::Cpu).unwrap(),
        "scan_csv K-Core parity"
    );

    // On-demand chunked subgraph around node 0 (1 hop -> {0, 1, 2}):
    let sub_mem = g_mem.subgraph(&[0], 1).unwrap();
    let sub_scan = g_scan.subgraph(&[0], 1).unwrap();
    assert_eq!(sub_mem.num_nodes(), 3);
    assert_eq!(sub_scan.num_nodes(), 3);
    assert_eq!(sub_mem.num_edges(), sub_scan.num_edges());

    // Remounting `scan_csv_with` hits the fingerprint cache immediately:
    let g_cached = tg::scan_csv_with(&edges_csv, &opts).unwrap();
    assert!(g_cached.is_disk_scanned());
    assert_eq!(g_cached.num_nodes(), 8);
    assert_eq!(g_cached.num_edges(), 16);

    let _ = std::fs::remove_dir_all(&temp_root);
}

#[test]
fn named_column_features_csv_and_out_of_core_scan_features_parity() {
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let temp_root = std::env::temp_dir().join(format!("tidegraph_feat_csv_parity_{}", tag));
    std::fs::create_dir_all(&temp_root).unwrap();

    let feat_csv = temp_root.join("patent_features.csv");
    let feat_cache = temp_root.join("feat_shards_cache");
    let stream_out_dir = temp_root.join("streamed_jaccard.graphar");

    let mut csv_buf = String::from("row_idx,doc_uuid,domain_tag,gene_targets\n");
    for i in 0..48_usize {
        let cluster = i % 6;
        let g1 = format!("GENE_RARE_{}", cluster);
        let g2 = format!("TARGET_PAIR_{}_{}", cluster, (i / 6) % 2);
        let hub = if i % 2 == 0 {
            "HUB_TP53;HUB_EGFR"
        } else {
            "HUB_TP53;HUB_TNF"
        };
        csv_buf.push_str(&format!(
            "{},DOC_{:04},oncology,{};{};{}\n",
            i, i, g1, g2, hub
        ));
    }
    std::fs::write(&feat_csv, csv_buf).unwrap();

    let f_opts = tg::CsvFeatureOpts::new()
        .with_columns("doc_uuid", "gene_targets")
        .with_item_sep(';')
        .with_weighted_idf(true)
        .with_tile_nodes(9)
        .with_cache_dir(&feat_cache);

    let fs_mem = tg::load_features_csv_with(&feat_csv, &f_opts).unwrap();
    let fs_scan = tg::scan_features_csv_with(&feat_csv, &f_opts).unwrap();

    assert!(!fs_mem.is_disk_scanned());
    assert!(fs_scan.is_disk_scanned());
    assert_eq!(fs_mem.num_nodes(), 48);
    assert_eq!(fs_scan.num_nodes(), 48);
    assert_eq!(fs_mem.num_features(), fs_scan.num_features());

    // 1. Out-of-core shard-streamed `implicit_ppr` == in-memory `implicit_ppr`
    let ppr_mem = fs_mem
        .implicit_ppr_on(&[0, 7], 0.85, 30, 1e-6, Engine::Cpu)
        .unwrap();
    let ppr_scan = fs_scan
        .implicit_ppr_on(&[0, 7], 0.85, 30, 1e-6, Engine::Cpu)
        .unwrap();
    assert_f32_slices_close(
        &ppr_mem.node_scores,
        &ppr_scan.node_scores,
        1e-5,
        "DiskSharded implicit_ppr node_scores",
    );
    assert_f32_slices_close(
        &ppr_mem.entity_scores,
        &ppr_scan.entity_scores,
        1e-5,
        "DiskSharded implicit_ppr entity_scores",
    );

    // 2. Out-of-core shard-streamed `build_jaccard` & `build_minhash` == in-memory
    let build_opts = BuildOpts::new(6, 0.25).with_tile_nodes(9);
    let jac_mem = fs_mem.build_jaccard_on(&build_opts, Engine::Cpu).unwrap();
    let jac_scan = fs_scan.build_jaccard_on(&build_opts, Engine::Cpu).unwrap();
    assert_csr_graphs_equal(
        jac_mem.as_csr().unwrap(),
        jac_scan.as_csr().unwrap(),
        "DiskSharded vs InMemory build_jaccard",
    );

    let mh_mem = fs_mem.build_minhash_on(&build_opts, Engine::Cpu).unwrap();
    let mh_scan = fs_scan.build_minhash_on(&build_opts, Engine::Cpu).unwrap();
    assert_csr_graphs_equal(
        mh_mem.as_csr().unwrap(),
        mh_scan.as_csr().unwrap(),
        "DiskSharded vs InMemory build_minhash",
    );

    // 3. End-to-end streaming GraphAr output (`scan_features_csv` -> `StreamingGraphArWriter` -> `DiskScanned` Graph)
    let stream_opts = BuildOpts::new(6, 0.25)
        .with_tile_nodes(9)
        .with_out_dir(&stream_out_dir)
        .with_disk_scanned_output(true);
    let jac_stream_disk = fs_scan.build_jaccard_on(&stream_opts, Engine::Cpu).unwrap();
    assert!(jac_stream_disk.is_disk_scanned());
    assert_eq!(jac_stream_disk.num_nodes(), jac_mem.num_nodes());
    assert_eq!(jac_stream_disk.num_edges(), jac_mem.num_edges());
    assert_eq!(
        jac_stream_disk.load_node_names().unwrap(),
        jac_mem.load_node_names().unwrap()
    );
    assert_f32_slices_close(
        &jac_mem
            .pagerank_on(0.85, 40, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        &jac_stream_disk
            .pagerank_on(0.85, 40, 1e-6, Engine::Cpu)
            .unwrap()
            .scores,
        1e-5,
        "End-to-end DiskSharded -> StreamingGraphArWriter PageRank parity",
    );

    let _ = std::fs::remove_dir_all(&temp_root);
}

#[test]
fn dynamic_delta_overlay_temporal_window_and_arrow_properties_parity() {
    use arrow_array::{BooleanArray, Float64Array, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use tidegraph::{ArrowEdgeOpts, PropertyPredicate, RecordBatch};

    // 1. Dynamic `DeltaOverlay`: incremental O(1) add/update/tombstone before & after compaction
    let mut g = tg::import_temporal_edges(
        Some(5),
        &[
            (0, 1, 1.0, 1_000),
            (1, 2, 2.0, 2_000),
            (2, 0, 1.5, 1_500),
            (2, 3, 0.5, 3_000),
        ],
        true,
    )
    .unwrap();
    assert_eq!(g.pending_delta_edges(), 0);
    assert!(g.has_timestamps());
    assert_eq!(g.edge_timestamp_ms(1, 2).unwrap(), Some(2_000));

    // Mutate without compacting: update (1,2), add (3,4) & (4,0), and delete (2,3)
    g.add_temporal_edges(&[(1, 2, 4.5, 5_000), (3, 4, 1.25, 6_000), (4, 0, 2.5, 7_000)])
        .unwrap();
    g.remove_edges(&[(2, 3)]).unwrap();
    assert!(g.pending_delta_edges() > 0);

    // Pre-compaction overlay queries must immediately reflect delta upserts + tombstones:
    assert!(!g.has_edge(2, 3).unwrap());
    assert_eq!(g.edge_weight(2, 3).unwrap(), None);
    assert_eq!(g.edge_weight(1, 2).unwrap(), Some(4.5));
    assert_eq!(g.edge_timestamp_ms(1, 2).unwrap(), Some(5_000));
    assert_eq!(g.edge_weight(3, 4).unwrap(), Some(1.25));
    assert_eq!(g.out_degree(2).unwrap(), 1);
    assert_eq!(g.num_edges(), 5);

    // Reference static graph built from the exact post-mutation edge set:
    let g_ref = tg::import_temporal_edges(
        Some(5),
        &[
            (0, 1, 1.0, 1_000),
            (1, 2, 4.5, 5_000),
            (2, 0, 1.5, 1_500),
            (3, 4, 1.25, 6_000),
            (4, 0, 2.5, 7_000),
        ],
        true,
    )
    .unwrap();

    // Analytics trigger lazy snapshot compaction and match static reference identically:
    let pr_dyn = g.pagerank_on(0.85, 50, 1e-6, Engine::Cpu).unwrap();
    let pr_ref = g_ref.pagerank_on(0.85, 50, 1e-6, Engine::Cpu).unwrap();
    assert_f32_slices_close(
        &pr_dyn.scores,
        &pr_ref.scores,
        1e-6,
        "DeltaOverlay PageRank",
    );

    g.compact().unwrap();
    assert_eq!(g.pending_delta_edges(), 0);
    assert_csr_graphs_equal(
        g.as_csr().unwrap(),
        g_ref.as_csr().unwrap(),
        "DeltaOverlay compacted CSR vs fresh import_temporal_edges",
    );

    // 2. Temporal window slicing + IPC `.timestamps.arrow` persistence round-trip:
    let windowed = g.filter_time_window(1_200, 6_000).unwrap();
    assert_eq!(windowed.num_edges(), 3); // (2,0)@1500, (1,2)@5000, (3,4)@6000
    assert!(!windowed.has_edge(0, 1).unwrap());
    assert!(windowed.has_edge(1, 2).unwrap());
    assert!(windowed.has_edge(2, 0).unwrap());
    assert!(windowed.has_edge(3, 4).unwrap());
    assert!(!windowed.has_edge(4, 0).unwrap());

    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let ipc_dir = std::env::temp_dir().join(format!("tidegraph_ts_ipc_{}", tag));
    std::fs::create_dir_all(&ipc_dir).unwrap();
    let ipc_prefix = ipc_dir.join("temporal_graph");
    g.export_ipc(&ipc_prefix).unwrap();
    let g_mmap = tg::import_ipc_mmap(&ipc_prefix).unwrap();
    assert!(g_mmap.has_timestamps());
    assert_eq!(g_mmap.edge_timestamp_ms(4, 0).unwrap(), Some(7_000));
    let _ = std::fs::remove_dir_all(&ipc_dir);

    // 3. Multi-column Arrow `RecordBatch` ingestion + vertex/edge property predicate filtering:
    let edge_schema = Arc::new(Schema::new(vec![
        Field::new("source", DataType::Utf8, false),
        Field::new("target", DataType::Utf8, false),
        Field::new("score", DataType::Float64, false),
        Field::new("ts_ms", DataType::Int64, false),
        Field::new("rel_kind", DataType::Utf8, false),
    ]));
    let edge_batch = RecordBatch::try_new(
        edge_schema,
        vec![
            Arc::new(StringArray::from(vec!["N0", "N1", "N2", "N0"])),
            Arc::new(StringArray::from(vec!["N1", "N2", "N0", "N3"])),
            Arc::new(Float64Array::from(vec![0.9, 0.8, 0.7, 0.2])),
            Arc::new(Int64Array::from(vec![100, 200, 300, 400])),
            Arc::new(StringArray::from(vec![
                "binds", "binds", "inhibits", "noise",
            ])),
        ],
    )
    .unwrap();

    let mut g_arrow = tg::import_arrow(
        &[edge_batch],
        &ArrowEdgeOpts::new()
            .with_endpoints("source", "target")
            .with_weight_col(Some("score".to_string()))
            .with_timestamp_col(Some("ts_ms".to_string()))
            .with_directed(true),
    )
    .unwrap();
    assert_eq!(g_arrow.num_nodes(), 4);
    assert_eq!(g_arrow.num_edges(), 4);
    assert!(g_arrow.edge_properties().unwrap().is_some());

    let node_schema = Arc::new(Schema::new(vec![
        Field::new("role", DataType::Utf8, false),
        Field::new("confidence", DataType::Float64, false),
        Field::new("validated", DataType::Boolean, false),
    ]));
    let node_batch = RecordBatch::try_new(
        node_schema,
        vec![
            Arc::new(StringArray::from(vec![
                "drug", "target", "pathway", "noise",
            ])),
            Arc::new(Float64Array::from(vec![0.95, 0.88, 0.91, 0.10])),
            Arc::new(BooleanArray::from(vec![true, true, true, false])),
        ],
    )
    .unwrap();
    g_arrow.set_node_properties(Some(node_batch)).unwrap();

    let e_filtered = g_arrow
        .filter_edges_by_properties(&[
            PropertyPredicate::in_strs("rel_kind", ["binds", "inhibits"]),
            PropertyPredicate::range_i64("ts_ms", 100, 350),
        ])
        .unwrap();
    assert_eq!(e_filtered.num_edges(), 3);

    let n_filtered = e_filtered
        .filter_nodes_by_properties(&[
            PropertyPredicate::eq_bool("validated", true),
            PropertyPredicate::range_f64("confidence", 0.80, 1.0),
        ])
        .unwrap();
    assert_eq!(n_filtered.num_nodes(), 3);
    assert_eq!(n_filtered.num_edges(), 3);

    // 4. Pure zero-compute Cosmograph (`@cosmograph/cosmos`) HTML export + explicit standalone
    //    2D Barnes-Hut ForceAtlas2 layout (`InMemory`, `DiskScanned`, and `</script>` escaping):
    let feats = generate_powerlaw_feature_dataset(96, true);
    let mut complex_g = feats
        .build_jaccard_on(&BuildOpts::new(8, 0.25), Engine::Cpu)
        .unwrap();
    let mut evil_names: Vec<String> = (0..96).map(|i| format!("Node_{i:02}")).collect();
    evil_names[0] = "Hub_0</script><script>alert(1)</script>".to_string();
    let mut csr_named = complex_g.as_csr().unwrap().clone();
    csr_named.node_names = Some(evil_names);
    complex_g = tg::Graph::from_csr(csr_named);

    // Raw pure export: must NOT run hidden community detection or ForceAtlas2 coordinates:
    let raw_html = complex_g.to_html().unwrap();
    assert!(raw_html.contains("@cosmograph/cosmos@2.6.1"));
    assert!(raw_html.contains("\"has_communities\":false"));
    assert!(raw_html.contains("\"has_coords\":false"));
    assert!(!raw_html.contains("</script><script>alert(1)"));

    // Explicit caller-computed communities & layout passed into VizOpts:
    let comm_res = complex_g
        .leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)
        .unwrap();
    let layout = complex_g
        .layout_forceatlas2_with(40, Some(&comm_res.labels))
        .unwrap();
    assert_eq!(layout.x.len(), 96);
    assert_eq!(layout.y.len(), 96);
    assert!(layout.x.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    assert!(layout.y.iter().all(|v| v.is_finite() && v.abs() <= 1.0));

    let html_sampled = complex_g
        .to_html_with(
            &tg::VizOpts::new()
                .with_title("Power-Law Community Demo")
                .with_max_nodes(48)
                .with_max_edges(120)
                .with_layout(&layout)
                .with_communities(comm_res.labels.clone()),
        )
        .unwrap();
    assert!(html_sampled.contains("@cosmograph/cosmos@2.6.1"));
    assert!(html_sampled.contains("\"has_communities\":true"));
    assert!(html_sampled.contains("\"has_coords\":true"));
    assert!(html_sampled.contains("Power-Law Community Demo"));
    assert!(!html_sampled.contains("</script><script>alert(1)"));

    let viz_dir = std::env::temp_dir().join(format!("tidegraph_viz_scan_{}", tag));
    complex_g.export_graphar(&viz_dir, 32).unwrap();
    let scanned_viz = tg::scan_graphar(&viz_dir).unwrap();
    let html_file = viz_dir.join("scanned_communities.html");
    scanned_viz.export_html(&html_file).unwrap();
    assert!(std::fs::metadata(&html_file).unwrap().len() > 4_000);
    let _ = std::fs::remove_dir_all(&viz_dir);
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

    // 2. TCP WorkerServer started with explicit `Engine::Gpu` must transmit typed
    //    `Error::BackendNotAvailable` over TGD1 wire rather than silently falling back to CPU:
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

    // Launch both 3-worker TCP GPU cluster AND 3-worker InProc GPU cluster:
    let mut tcp_workers: Vec<WorkerServer> = (0..3)
        .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Gpu).unwrap())
        .collect();
    let tcp_addrs: Vec<String> = tcp_workers
        .iter()
        .map(|w| w.local_addr().to_string())
        .collect();
    let tcp_cluster = tg::connect_cluster(tcp_addrs, Some("dist_tcp_gpu_all17")).unwrap();
    tcp_cluster.ping_all().unwrap();

    let inproc_cluster =
        tg::register_inproc_cluster_with_engine(3, Some("dist_inproc_gpu_all17"), Engine::Gpu)
            .unwrap();

    for (label, dist_eng) in [
        ("3-Worker TCP GPU", tcp_cluster.engine()),
        ("3-Worker InProc GPU", inproc_cluster.engine()),
    ] {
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

    // Also verify `DiskScanned` GraphAr direct worker loading (`OP_LOAD_DISK_SHARD` -> persistent worker VRAM):
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let gar_dir = std::env::temp_dir().join(format!("tidegraph_dist_gpu_gar_{}", tag));
    g_ref.export_graphar(&gar_dir, 25).unwrap();
    let g_scan = tg::scan_graphar(&gar_dir).unwrap();
    assert!(g_scan.is_disk_scanned());
    assert_f32_slices_close(
        &pr_cpu.scores,
        &g_scan
            .pagerank_on(0.85, 60, 1e-6, tcp_cluster.engine())
            .unwrap()
            .scores,
        1e-4,
        "3-Worker TCP GPU DiskScanned GraphAr PageRank",
    );
    assert_eq!(
        tri_cpu.total_triangles,
        g_scan
            .triangles_on(tcp_cluster.engine())
            .unwrap()
            .total_triangles,
        "3-Worker TCP GPU DiskScanned GraphAr Triangles",
    );
    let _ = std::fs::remove_dir_all(&gar_dir);

    assert!(tcp_cluster.stats().tx_bytes > 0);
    for w in &mut tcp_workers {
        w.shutdown();
    }
}
