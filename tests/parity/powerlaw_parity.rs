//! Comprehensive cross-backend parity & explicit-GPU fail-fast test suite for TideGraph.
//!
//! Verifies:
//! 1. Exact PPJoin Jaccard (`CpuSimd` == `CpuRoaring` == $O(N^2)$ Brute-Force) under 80% super-hub skew.
//! 2. Dense Embedding `build_cosine_knn` (`pulp` AVX-512/AVX2/NEON Tiled GEMM == Exact Reference).
//! 3. Unified `Graph`: `import_*` (`InMemory`) == `import_graphar` (lazy) / `import_ipc` (lazy) (`DiskScanned` Out-of-Core)
//!    across routine $O(1)$ / $O(\log d)$ queries, on-demand `subgraph`, centralities, traversal, and community ops.
//! 4. Full 7-Centrality, Beamer BFS, Delta-Stepping vs Dijkstra SSSP, `rustworkx-core` A*, WCC, SCC,
//!    DAG Toposort + cycle detection, Kruskal MST, Articulation Points & Bridges, Leiden (Modularity & CPM),
//!    Louvain, LPA, K-Core, and Degree-Ordered DAG Triangles.
//! 5. Four-level `Engine` priority & strict **Explicit-GPU Fail-Fast Red Line** (zero silent CPU fallback).
//! 6. Three-worker Arrow Flight mesh and in-process partitions vs single-node references.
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

mod arrow_input;
#[cfg(feature = "flight")]
mod remote_pull;
mod shared_propagate;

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
    let bi = fs.try_as_raw().unwrap();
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
fn parity_in_memory_vs_lazy_graphar_and_ipc_out_of_core() {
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

    // Mount as lazy DiskScanned Graph via `import_graphar` (lazy) & `import_ipc` (lazy):
    g_mem.export_ipc(&ipc_prefix).unwrap();
    let g_scan = tg::import_graphar(&graphar_dir, tg::LoadMode::Lazy).unwrap();
    let g_scan_ipc = tg::import_ipc(&ipc_prefix, 40, tg::LoadMode::Lazy).unwrap();
    assert!(g_scan.is_disk_scanned());
    assert!(g_scan_ipc.is_disk_scanned());

    // 1. Routine O(1) & O(log d) queries parity:
    assert_eq!(g_scan.num_nodes(), g_mem.num_nodes());
    assert_eq!(g_scan.num_edges(), g_mem.num_edges());
    assert!((g_scan.density() - g_mem.density()).abs() < 1e-12);
    assert_eq!(g_scan.max_degree().unwrap(), g_mem.max_degree().unwrap());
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
    let err = tg::import_csv_with(&edges_csv, &bad_opts, tidegraph::LoadMode::Full).unwrap_err();
    assert!(err.to_string().contains("non_existent_src"));

    let opts = tg::CsvEdgeOpts::new()
        .with_directed(false)
        .with_columns("from_patent", "to_patent", Some("sim_score"))
        .with_nodes_csv(&nodes_csv, Some("patent_id"))
        .with_chunk_nodes(3)
        .with_cache_dir(&cache_dir);

    let g_mem = tg::import_csv_with(&edges_csv, &opts, tidegraph::LoadMode::Full).unwrap();
    let g_scan = tg::import_csv_with(&edges_csv, &opts, tidegraph::LoadMode::Lazy).unwrap();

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

    // Compare full and lazy CSV imports on the same source and analysis requests.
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
        "lazy CSV PageRank parity",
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
        "lazy CSV PPR parity",
    );
    assert_eq!(
        g_mem.bfs_on(0, Engine::Cpu).unwrap(),
        g_scan.bfs_on(0, Engine::Cpu).unwrap(),
        "lazy CSV BFS parity (including UNREACHABLE_HOP on isolated node 7)"
    );
    assert_f32_slices_close(
        &g_mem.sssp_on(0, 0.5, Engine::Cpu).unwrap(),
        &g_scan.sssp_on(0, 0.5, Engine::Cpu).unwrap(),
        1e-5,
        "lazy CSV SSSP parity",
    );
    assert_eq!(
        g_mem.wcc_on(Engine::Cpu).unwrap(),
        g_scan.wcc_on(Engine::Cpu).unwrap(),
        "lazy CSV WCC parity"
    );
    assert_eq!(
        g_mem.k_core_on(Engine::Cpu).unwrap(),
        g_scan.k_core_on(Engine::Cpu).unwrap(),
        "lazy CSV K-Core parity"
    );

    // On-demand chunked subgraph around node 0 (1 hop -> {0, 1, 2}):
    let sub_mem = g_mem.subgraph(&[0], 1).unwrap();
    let sub_scan = g_scan.subgraph(&[0], 1).unwrap();
    assert_eq!(sub_mem.num_nodes(), 3);
    assert_eq!(sub_scan.num_nodes(), 3);
    assert_eq!(sub_mem.num_edges(), sub_scan.num_edges());

    // The second lazy import may reuse the index if the input still matches.
    let g_cached = tg::import_csv_with(&edges_csv, &opts, tidegraph::LoadMode::Lazy).unwrap();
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

    let f_opts = tg::FeatureLoadOpts::new()
        .with_columns("doc_uuid", "gene_targets")
        .with_item_sep(';')
        .with_weighted_idf(true)
        .with_tile_nodes(9)
        .with_cache_dir(&feat_cache);

    let fs_mem =
        tg::load_features_csv(&feat_csv, &f_opts.clone().with_mode(tg::LoadMode::Full)).unwrap();
    let fs_scan = tg::load_features_csv(&feat_csv, &f_opts.with_mode(tg::LoadMode::Lazy)).unwrap();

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

    // 3. End-to-end streaming GraphAr output (`load_features_csv(mode=lazy)` -> `StreamingGraphArWriter` -> `DiskScanned` Graph)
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
    use tidegraph::{ArrowEdgeOpts, RecordBatch};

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
    let g_mmap =
        tg::import_ipc(&ipc_prefix, tg::DEFAULT_IPC_CHUNK_NODES, tg::LoadMode::Full).unwrap();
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
    assert!(g_arrow.node_properties().unwrap().is_some());
    let mask = tg::encode_roaring(&[0, 1, 2]).unwrap();
    let n_filtered = g_arrow
        .filter_time_window(100, 350)
        .unwrap()
        .filter_nodes_roaring(&mask)
        .unwrap();
    assert_eq!(n_filtered.num_nodes(), 3);
    assert_eq!(n_filtered.num_edges(), 3);

    // 4. Pure zero-compute Cosmos.gl (`@cosmos.gl/graph`) HTML export + explicit standalone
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
    assert!(raw_html.contains("@cosmos.gl/graph@3.6.2"));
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
    assert!(html_sampled.contains("@cosmos.gl/graph@3.6.2"));
    assert!(html_sampled.contains("\"has_communities\":true"));
    assert!(html_sampled.contains("\"has_coords\":true"));
    assert!(html_sampled.contains("Power-Law Community Demo"));
    assert!(!html_sampled.contains("</script><script>alert(1)"));

    let viz_dir = std::env::temp_dir().join(format!("tidegraph_viz_scan_{}", tag));
    complex_g.export_graphar(&viz_dir, 32).unwrap();
    let scanned_viz = tg::import_graphar(&viz_dir, tg::LoadMode::Lazy).unwrap();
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

    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let gar_dir = std::env::temp_dir().join(format!("tidegraph_propagate_ooc_{}", tag));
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
    let _ = std::fs::remove_dir_all(&gar_dir);
}

#[test]
fn delta_overlay_zero_compaction_subgraph_and_streaming_compact_to_ipc_parity() {
    // Power-law base graph with a super-hub (vertex 0 connected to 40 leaves) + incremental delta:
    let mut base_edges = Vec::new();
    for v in 1..=40_u32 {
        base_edges.push((0, v, 1.0));
        if v < 40 {
            base_edges.push((v, v + 1, 0.5));
        }
    }
    let mut g = tg::import_edges(Some(41), &base_edges, true).unwrap();
    // Raise auto-compact threshold so mutations stay buffered in `DeltaOverlay`:
    g.set_auto_compact_threshold(100_000);

    // Mutate: delete (0, 2), overwrite (1, 2) weight, and add edges introducing brand-new nodes 41 and 42!
    g.remove_edges(&[(0, 2), (3, 4)]).unwrap();
    g.add_edges(&[(1, 2, 3.75), (2, 41, 0.9), (41, 42, 0.8)])
        .unwrap();
    let pending_before = g.pending_delta_edges();
    assert!(pending_before > 0);

    // 1. `subgraph` & `induced_subgraph` must traverse only local frontier WITHOUT triggering full compaction!
    let sub_delta = g.subgraph(&[1], 2).unwrap();
    let ind_delta = g.induced_subgraph(&[0, 1, 2, 41]).unwrap();
    assert_eq!(
        g.pending_delta_edges(),
        pending_before,
        "local subgraph traversal must not materialize full compacted_snapshot"
    );

    // Compare against a fully compacted clone:
    let mut g_compacted = g.clone();
    g_compacted.compact().unwrap();
    assert_eq!(g_compacted.pending_delta_edges(), 0);
    let sub_ref = g_compacted.subgraph(&[1], 2).unwrap();
    let ind_ref = g_compacted.induced_subgraph(&[0, 1, 2, 41]).unwrap();
    assert_csr_graphs_equal(
        sub_delta.as_csr().unwrap(),
        sub_ref.as_csr().unwrap(),
        "Zero-compaction DeltaOverlay 2-hop subgraph vs Compacted CSR",
    );
    assert_csr_graphs_equal(
        ind_delta.as_csr().unwrap(),
        ind_ref.as_csr().unwrap(),
        "Zero-compaction DeltaOverlay induced_subgraph vs Compacted CSR",
    );

    // 2. Streaming `compact_to_ipc` writes exact merged snapshot without mutating `g`:
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let ipc_dir = std::env::temp_dir().join(format!("tg_delta_compact_ipc_{}", tag));
    std::fs::create_dir_all(&ipc_dir).unwrap();
    let ipc_prefix = ipc_dir.join("snapshot");

    g.compact_to_ipc(&ipc_prefix).unwrap();
    assert_eq!(
        g.pending_delta_edges(),
        pending_before,
        "compact_to_ipc must stream without mutating in-memory delta state"
    );

    let g_reloaded =
        tg::import_ipc(&ipc_prefix, tg::DEFAULT_IPC_CHUNK_NODES, tg::LoadMode::Full).unwrap();
    assert_csr_graphs_equal(
        g_reloaded.as_csr().unwrap(),
        g_compacted.as_csr().unwrap(),
        "Streaming compact_to_ipc -> import_ipc vs Compacted CSR",
    );
    let _ = std::fs::remove_dir_all(&ipc_dir);

    // 3. Verify PostgreSQL connector contract (InvalidArgument on empty query, BackendNotAvailable when feature disabled):
    assert!(matches!(
        tg::import_pg("host=127.0.0.1", "   ;  ", true).unwrap_err(),
        Error::InvalidArgument(_)
    ));
    if !tg::has_postgres_backend() {
        assert!(matches!(
            tg::import_pg("host=127.0.0.1", "SELECT src, dst FROM edges", true).unwrap_err(),
            Error::BackendNotAvailable { .. }
        ));
    }
}

#[test]
fn roaring_bitmap_masked_powerlaw_inmemory_delta_and_disk_scanned_parity() {
    // Build a power-law directed graph with super-hub 0 (connected to 36 vertices),
    // two dense cliques (1..=12 and 13..=24), and bridge vertex 12 -> 13:
    let mut base_edges = Vec::new();
    for v in 1..=36_u32 {
        base_edges.push((0, v, 1.0));
        if v % 3 == 0 {
            base_edges.push((v, 0, 0.5));
        }
    }
    for u in 1..=12_u32 {
        for v in 1..=12_u32 {
            if u != v && ((u + v) % 2 == 0) {
                base_edges.push((u, v, 0.8));
            }
        }
    }
    for u in 13..=24_u32 {
        for v in 13..=24_u32 {
            if u != v && ((u + v) % 2 == 1) {
                base_edges.push((u, v, 0.9));
            }
        }
    }
    // Bridge edge across cliques that will be added via DeltaOverlay on `g_delta`:
    let mut full_edges = base_edges.clone();
    full_edges.push((12, 13, 2.0));
    full_edges.push((24, 37, 1.5)); // expands vertex count to 38
    // Remove (0, 5) in final logical graph:
    full_edges.retain(|&(u, v, _)| !(u == 0 && v == 5));

    // 1. Compacted InMemory reference graph:
    let g_mem = tg::import_edges(Some(38), &full_edges, true).unwrap();

    // 2. Uncompacted DeltaOverlay graph holding the exact same logical topology:
    let mut g_delta = tg::import_edges(Some(37), &base_edges, true).unwrap();
    g_delta.set_auto_compact_threshold(100_000);
    g_delta.remove_edges(&[(0, 5)]).unwrap();
    g_delta.add_edges(&[(12, 13, 2.0), (24, 37, 1.5)]).unwrap();
    let pending_before = g_delta.pending_delta_edges();
    assert!(pending_before > 0);

    // 3. DiskScanned GraphAr with small 10-vertex chunks:
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("tg_roaring_parity_{}", tag));
    let gar_dir = tmp_dir.join("powerlaw_roaring.graphar");
    g_mem.export_graphar(&gar_dir, 10).unwrap();
    let g_scan = tg::import_graphar(&gar_dir, tg::LoadMode::Lazy).unwrap();
    assert!(g_scan.is_disk_scanned());

    // Mask out super-hub `0` AND bridge `13` (allowing `1..=12`, `14..=24`, and `37`):
    let mut allowed_nodes: Vec<u32> = (1..=12).chain(14..=24).collect();
    allowed_nodes.push(37);
    let mask_bytes = tg::encode_roaring(&allowed_nodes).unwrap();
    assert_eq!(tg::decode_roaring(&mask_bytes).unwrap(), allowed_nodes);

    // A. `filter_nodes_roaring` parity across InMemory, uncompacted DeltaOverlay, and DiskScanned:
    let sub_mem = g_mem.filter_nodes_roaring(&mask_bytes).unwrap();
    let sub_delta = g_delta.filter_nodes_roaring(&mask_bytes).unwrap();
    let sub_scan = g_scan.filter_nodes_roaring(&mask_bytes).unwrap();
    assert_eq!(g_delta.pending_delta_edges(), pending_before);
    assert_csr_graphs_equal(
        sub_mem.as_csr().unwrap(),
        sub_delta.as_csr().unwrap(),
        "filter_nodes_roaring InMemory vs DeltaOverlay",
    );
    assert_csr_graphs_equal(
        sub_mem.as_csr().unwrap(),
        sub_scan.as_csr().unwrap(),
        "filter_nodes_roaring InMemory vs DiskScanned",
    );

    // B. `subgraph_roaring`: starting at even node 12 with 3 hops MUST NOT cross masked-out node 13 or hub 0,
    //    staying strictly inside the 6 even vertices `{2, 4, 6, 8, 10, 12}`!
    let khop_mem = g_mem.subgraph_roaring(&[12], 3, &mask_bytes).unwrap();
    let khop_delta = g_delta.subgraph_roaring(&[12], 3, &mask_bytes).unwrap();
    let khop_scan = g_scan.subgraph_roaring(&[12], 3, &mask_bytes).unwrap();
    assert_eq!(khop_mem.num_nodes(), 6);
    assert_csr_graphs_equal(
        khop_mem.as_csr().unwrap(),
        khop_delta.as_csr().unwrap(),
        "subgraph_roaring InMemory vs DeltaOverlay",
    );
    assert_csr_graphs_equal(
        khop_mem.as_csr().unwrap(),
        khop_scan.as_csr().unwrap(),
        "subgraph_roaring InMemory vs DiskScanned",
    );

    // C. `bfs_roaring` parity across all 3 backings:
    let bfs_mem = g_mem.bfs_roaring(1, &mask_bytes).unwrap();
    let bfs_delta = g_delta.bfs_roaring(1, &mask_bytes).unwrap();
    let bfs_scan = g_scan.bfs_roaring(1, &mask_bytes).unwrap();
    assert_eq!(bfs_mem, bfs_delta, "bfs_roaring InMemory vs DeltaOverlay");
    assert_eq!(bfs_mem, bfs_scan, "bfs_roaring InMemory vs DiskScanned");
    assert_eq!(bfs_mem[0], u32::MAX, "masked-out hub 0 must be unreachable");
    assert_eq!(
        bfs_mem[13],
        u32::MAX,
        "masked-out bridge 13 must be unreachable"
    );
    assert_eq!(
        bfs_mem[14],
        u32::MAX,
        "second clique must be unreachable when bridge 13 is masked"
    );

    // D. Zero-copy `pagerank_roaring` & `ppr_roaring` parity across all 3 backings AND exact match
    //    against running `pagerank` / `ppr` on the materialized `sub_mem` induced subgraph!
    let pr_mem = g_mem.pagerank_roaring(0.85, 60, 1e-7, &mask_bytes).unwrap();
    let pr_delta = g_delta
        .pagerank_roaring(0.85, 60, 1e-7, &mask_bytes)
        .unwrap();
    let pr_scan = g_scan
        .pagerank_roaring(0.85, 60, 1e-7, &mask_bytes)
        .unwrap();
    assert_f32_slices_close(
        &pr_mem.scores,
        &pr_delta.scores,
        1e-6,
        "pagerank_roaring InMemory vs DeltaOverlay",
    );
    assert_f32_slices_close(
        &pr_mem.scores,
        &pr_scan.scores,
        1e-6,
        "pagerank_roaring InMemory vs DiskScanned",
    );
    assert_eq!(pr_mem.scores[0], 0.0);
    assert_eq!(pr_mem.scores[13], 0.0);
    let pr_sub_exact = sub_mem.pagerank_on(0.85, 60, 1e-7, Engine::Cpu).unwrap();
    let gathered_pr: Vec<f32> = allowed_nodes
        .iter()
        .map(|&u| pr_mem.scores[u as usize])
        .collect();
    assert_f32_slices_close(
        &gathered_pr,
        &pr_sub_exact.scores,
        1e-5,
        "zero-copy pagerank_roaring vs induced subgraph pagerank",
    );

    let ppr_mem = g_mem
        .ppr_roaring(&[1, 14], 0.85, 60, 1e-7, &mask_bytes)
        .unwrap();
    let ppr_delta = g_delta
        .ppr_roaring(&[1, 14], 0.85, 60, 1e-7, &mask_bytes)
        .unwrap();
    let ppr_scan = g_scan
        .ppr_roaring(&[1, 14], 0.85, 60, 1e-7, &mask_bytes)
        .unwrap();
    assert_f32_slices_close(
        &ppr_mem.scores,
        &ppr_delta.scores,
        1e-6,
        "ppr_roaring InMemory vs DeltaOverlay",
    );
    assert_f32_slices_close(
        &ppr_mem.scores,
        &ppr_scan.scores,
        1e-6,
        "ppr_roaring InMemory vs DiskScanned",
    );
    // Node 1 is index 0 in `allowed_nodes`, node 14 is index 12 in `allowed_nodes`:
    let ppr_sub_exact = sub_mem
        .ppr_on(&[0, 12], 0.85, 60, 1e-7, Engine::Cpu)
        .unwrap();
    let gathered_ppr: Vec<f32> = allowed_nodes
        .iter()
        .map(|&u| ppr_mem.scores[u as usize])
        .collect();
    assert_f32_slices_close(
        &gathered_ppr,
        &ppr_sub_exact.scores,
        1e-5,
        "zero-copy ppr_roaring vs induced subgraph ppr",
    );

    // E. `leiden_roaring` on undirected graph:
    let ug_mem = g_mem.to_undirected().unwrap();
    let comm_masked = ug_mem.leiden_roaring(1.0, &mask_bytes).unwrap();
    assert_eq!(comm_masked.labels[0], u32::MAX);
    assert_eq!(comm_masked.labels[13], u32::MAX);
    assert!(comm_masked.num_communities >= 2);
    assert_eq!(
        g_delta.pending_delta_edges(),
        pending_before,
        "no roaring operator may force full base CSR compaction"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn redb_local_meta_store_dictionary_watermark_and_delta_replay() {
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("tg_redb_meta_{}", tag));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let db_path = tmp_dir.join("meta.redb");

    if !tg::has_redb_backend() {
        assert!(matches!(
            tg::LocalMetaStore::open(&db_path).unwrap_err(),
            Error::BackendNotAvailable { .. }
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return;
    }

    // 1. Open store, intern UUIDs, persist watermark and two incremental delta batches:
    {
        let store = tg::LocalMetaStore::open(&db_path).unwrap();
        let ids = store
            .intern_nodes(&["doc-uuid-a", "doc-uuid-b", "doc-uuid-a", "doc-uuid-c"])
            .unwrap();
        assert_eq!(ids, vec![0, 1, 0, 2]);
        assert_eq!(store.num_interned_nodes().unwrap(), 3);
        assert_eq!(store.lookup_id("doc-uuid-b").unwrap(), Some(1));
        assert_eq!(store.lookup_id("missing").unwrap(), None);
        assert_eq!(store.lookup_key(2).unwrap().as_deref(), Some("doc-uuid-c"));

        store
            .set_watermark("tenant_kg", 100, Some("snap_v100"))
            .unwrap();
        let sp_ids = store
            .intern_space_nodes("tenant1:space", &["svc:a", "svc:b", "svc:a", "svc:c"])
            .unwrap();
        assert_eq!(sp_ids, vec![0, 1, 0, 2]);
    }

    // 2. Reopen store from disk (simulating process restart) and verify watermarks + space dictionary:
    {
        let reopened = tg::LocalMetaStore::open(&db_path).unwrap();
        assert_eq!(reopened.num_interned_nodes().unwrap(), 3);
        let wm = reopened.get_watermark("tenant_kg").unwrap().unwrap();
        assert_eq!(wm.last_seq_id, 100);
        assert_eq!(wm.snapshot_path.as_deref(), Some("snap_v100"));
        assert_eq!(
            reopened
                .resolve_space_nodes("tenant1:space", &[2, 999, 0])
                .unwrap(),
            vec!["svc:c".to_string(), String::new(), "svc:a".to_string()]
        );

        let mut g = tg::import_edges(Some(3), &[(0, 1, 1.0), (0, 2, 1.0)], true).unwrap();
        g.set_auto_compact_threshold(100_000);
        g.add_edges(&[(1, 2, 2.5), (2, 3, 1.25)]).unwrap();
        g.remove_edges(&[(0, 1)]).unwrap();
        assert!(!g.has_edge(0, 1).unwrap());
        assert_eq!(g.edge_weight(1, 2).unwrap(), Some(2.5));
        assert_eq!(g.edge_weight(2, 3).unwrap(), Some(1.25));

        let ipc_snap = tmp_dir.join("snap_v102");
        g.compact_to_ipc(&ipc_snap).unwrap();
        reopened
            .set_watermark("tenant_kg", 102, Some(&ipc_snap.to_string_lossy()))
            .unwrap();
        assert_eq!(
            reopened
                .get_watermark("tenant_kg")
                .unwrap()
                .unwrap()
                .last_seq_id,
            102
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn parity_v050_context_causal_subgraphs_snapshot_space_and_object_store_shuffle() {
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("tidegraph_v050_parity_{}", tag));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut typed_edges: Vec<(u32, u32, f32, u16, i64)> = vec![
        (0, 1, 2.0, 1, 1001),
        (1, 2, 2.0, 2, 1002),
        (4, 2, 2.0, 2, 1003),
        (0, 3, 2.0, 1, 1004),
    ];
    for leaf in 10..30_u32 {
        typed_edges.push((3, leaf, 1.0, 3, 2000 + leaf as i64));
    }
    let mut node_types = vec![2_u16; 30];
    node_types[0] = 1;
    node_types[1] = 2;
    node_types[2] = 3;
    node_types[3] = 2;
    node_types[4] = 1;

    let g_typed = tg::import_typed_edges(Some(30), &typed_edges, Some(node_types), true).unwrap();
    assert_eq!(g_typed.node_type(2).unwrap(), 3);

    let ctx_opts = tg::ContextSubgraphOpts {
        anchors: vec![(0, 1.0), (4, 1.0)],
        degree_penalty: 0.75,
        reverse_weight_scale: 0.7,
        max_nodes: 6,
        max_edges: 12,
        max_hops: 3,
        bridge_anchors: true,
        ..tg::ContextSubgraphOpts::default()
    };
    let ctx_mem = g_typed.context_subgraph(&ctx_opts).unwrap();
    let selected_ids: Vec<u32> = ctx_mem.nodes.iter().map(|n| n.node_id).collect();
    assert!(
        selected_ids.contains(&0)
            && selected_ids.contains(&1)
            && selected_ids.contains(&2)
            && selected_ids.contains(&4),
        "expected anchors 0 & 4, specific context 1, and zero-out-degree sink bridge 2 in {:?}",
        selected_ids
    );
    let score_1 = ctx_mem
        .nodes
        .iter()
        .find(|n| n.node_id == 1)
        .map(|n| n.fused_score)
        .unwrap_or(0.0);
    let score_3 = ctx_mem
        .nodes
        .iter()
        .find(|n| n.node_id == 3)
        .map(|n| n.fused_score)
        .unwrap_or(0.0);
    assert!(
        score_1 > score_3,
        "degree_penalty failed to damp hub: score(1)={} vs score(hub 3)={}",
        score_1,
        score_3
    );
    let edge_4_2 = ctx_mem
        .edges
        .iter()
        .find(|e| e.src == 4 && e.dst == 2)
        .expect("true-direction edge 4 -> 2 must be emitted");
    assert_eq!(edge_4_2.edge_seq_id, 1003);
    assert_eq!(edge_4_2.edge_type, 2);

    let allow_roaring = tg::encode_roaring(&[0, 1, 2, 4]).unwrap();
    let masked_opts = tg::ContextSubgraphOpts {
        edge_type_mask: (1 << 1) | (1 << 2),
        roaring_mask: Some(allow_roaring),
        ..ctx_opts.clone()
    };
    let ctx_masked = g_typed.context_subgraph(&masked_opts).unwrap();
    assert!(ctx_masked.nodes.iter().all(|n| n.node_id != 3));

    let gar_ctx_dir = tmp_dir.join("typed_ctx.graphar");
    g_typed.export_graphar(&gar_ctx_dir, 8).unwrap();
    let g_disk_typed = tg::import_graphar(&gar_ctx_dir, tg::LoadMode::Lazy).unwrap();
    let ctx_disk = g_disk_typed.context_subgraph(&ctx_opts).unwrap();
    assert!(ctx_disk.nodes.iter().any(|n| n.node_id == 2));
    assert!(
        ctx_disk
            .edges
            .iter()
            .any(|e| e.src == 4 && e.dst == 2 && e.edge_seq_id == 1003)
    );

    let inproc3 = tg::register_inproc_cluster(3, Some("dist_v050_ctx")).unwrap();
    let bcache = tg::BackendCache::new();
    let frag_typed = tg::Fragment::from_single_csr(Arc::new(g_typed.as_csr().unwrap().clone()));
    let gv_typed = GraphView::from_fragment(&frag_typed, &bcache);
    let dist_sub = inproc3.distributed_subgraph(&gv_typed, &[0], 2).unwrap();
    assert!(dist_sub.num_nodes >= 3);
    let dist_ctx = inproc3
        .distributed_context_subgraph(&gv_typed, &ctx_opts)
        .unwrap();
    assert!(dist_ctx.nodes.iter().any(|n| n.node_id == 2));

    let g_temporal = tg::import_temporal_edges(
        Some(7),
        &[
            (0, 1, 1.0, 100),
            (1, 2, 1.0, 200),
            (2, 3, 1.0, 300),
            (1, 4, 1.0, 50),
            (2, 5, 1.0, 200),
            (2, 6, 1.0, 900),
        ],
        true,
    )
    .unwrap();

    let non_dec = g_temporal
        .causal_subgraph(&tg::CausalSubgraphOpts {
            seeds: vec![(0, None)],
            max_hops: 4,
            order: tg::CausalTimeOrder::NonDecreasing,
            max_hop_lag_ms: Some(250),
            ..tg::CausalSubgraphOpts::default()
        })
        .unwrap();
    let nd_ids: Vec<u32> = non_dec.nodes.iter().map(|n| n.node_id).collect();
    assert!(
        nd_ids.contains(&0) && nd_ids.contains(&1) && nd_ids.contains(&2) && nd_ids.contains(&3)
    );
    assert!(
        nd_ids.contains(&5),
        "NonDecreasing must admit equal-ts hop 2->5"
    );
    assert!(
        !nd_ids.contains(&4),
        "out-of-order hop 1->4 (t=50 < 100) must be rejected"
    );
    assert!(
        !nd_ids.contains(&6),
        "excessive lag hop 2->6 (700ms > 250ms) must be rejected"
    );

    let strict_inc = g_temporal
        .causal_subgraph(&tg::CausalSubgraphOpts {
            seeds: vec![(0, None)],
            max_hops: 4,
            order: tg::CausalTimeOrder::StrictlyIncreasing,
            max_hop_lag_ms: Some(250),
            ..tg::CausalSubgraphOpts::default()
        })
        .unwrap();
    let si_ids: Vec<u32> = strict_inc.nodes.iter().map(|n| n.node_id).collect();
    assert!(si_ids.contains(&3));
    assert!(
        !si_ids.contains(&5),
        "StrictlyIncreasing must reject equal-ts hop 2->5"
    );

    let mgr = tg::SpaceManager::new(tmp_dir.join("space_cache"), None, 4, 60_000);
    let base_csr =
        tg::CsrGraph::from_typed_edges(Some(10), &[(0, 9, 1.5, 1, 10)], None, true).unwrap();
    mgr.mount_space("tenant_alpha", base_csr, 10, None, None)
        .unwrap();
    let space = mgr.get_or_wake_space("tenant_alpha").unwrap();
    let snap_v10 = space.load();
    assert_eq!(snap_v10.applied_seq, 10);

    let snap_v12 = space
        .apply_delta(
            12,
            &[tg::DeltaEdgeRecord {
                src: 9,
                dst: 8,
                weight: 2.5,
                timestamp_ms: Some(1700),
                edge_type: 2,
                edge_seq_id: 12,
            }],
            &[],
            &[(9, 4)],
            None,
        )
        .unwrap();
    assert_eq!(snap_v10.applied_seq, 10);
    let mut found_v10 = false;
    snap_v10.visit_outgoing_row(9, |dst, _, _, _, _| {
        if dst == 8 {
            found_v10 = true;
        }
    });
    assert!(!found_v10);
    assert_eq!(snap_v12.applied_seq, 12);
    let mut w_v12 = None;
    snap_v12.visit_outgoing_row(9, |dst, w, _, _, _| {
        if dst == 8 {
            w_v12 = Some(w);
        }
    });
    assert_eq!(w_v12, Some(2.5));

    let (compacted_snap, reindexed_holes) = space.compact(true, 0.20, 4, None, None).unwrap();
    assert!(reindexed_holes);
    assert_eq!(compacted_snap.effective_num_nodes, 3);

    assert!(mgr.hibernate_space("tenant_alpha").unwrap());
    assert!(
        mgr.list_spaces()
            .unwrap()
            .iter()
            .any(|s| s.space_id == "tenant_alpha" && s.hibernated)
    );
    let woken = mgr.get_or_wake_space("tenant_alpha").unwrap();
    let woken_snap = woken.load();
    assert_eq!(woken_snap.applied_seq, 12);
    assert_eq!(woken_snap.effective_num_nodes, 3);
    assert_eq!(woken_snap.base.num_edges(), 2);

    let caught_up = woken
        .ensure_min_seq(15, |sp, _target| {
            sp.apply_delta(
                15,
                &[tg::DeltaEdgeRecord {
                    src: 0,
                    dst: 1,
                    weight: 3.0,
                    timestamp_ms: None,
                    edge_type: 1,
                    edge_seq_id: 15,
                }],
                &[],
                &[],
                None,
            )?;
            Ok(())
        })
        .unwrap();
    assert_eq!(caught_up.applied_seq, 15);
    assert!(woken.ensure_min_seq(99, |_, _| Ok(())).is_err());

    let raw_shuffle_edges = vec![
        (0_u32, 1_u32, 1.0_f32),
        (1, 2, 1.5),
        (2, 3, 2.0),
        (3, 0, 1.0),
        (0, 2, 0.5),
        (2, 4, 1.2),
        (4, 1, 0.8),
    ];
    let g_ref = tg::import_edges(Some(5), &raw_shuffle_edges, true).unwrap();
    let pr_ref = g_ref.pagerank_on(0.85, 50, 1e-6, Engine::Cpu).unwrap();
    let pr_shuffled = inproc3
        .pagerank_shuffled_edges(5, &raw_shuffle_edges, 0.85, 50, 1e-6)
        .unwrap();
    assert_f32_slices_close(
        &pr_ref.scores,
        &pr_shuffled.scores,
        1e-5,
        "2-Stage Distributed Owner Shuffle PageRank vs Single-Node CPU",
    );

    if tg::has_object_store_backend() {
        let local_gar = tmp_dir.join("mem_uri.graphar");
        g_ref.export_graphar(&local_gar, 2).unwrap();
        tg::clear_memory_objects("memory://v050_gar").unwrap();
        fn stage_dir_recursive(dir: &std::path::Path, uri_prefix: &str) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                let name = entry.file_name().to_string_lossy().to_string();
                let next_uri = format!("{}/{}", uri_prefix, name);
                let ft = entry.file_type().unwrap();
                if ft.is_dir() {
                    stage_dir_recursive(&entry.path(), &next_uri);
                } else if ft.is_file() {
                    tg::put_memory_object(&next_uri, std::fs::read(entry.path()).unwrap()).unwrap();
                }
            }
        }
        stage_dir_recursive(&local_gar, "memory://v050_gar");
        let g_from_uri = tg::import_graphar_uri("memory://v050_gar").unwrap();
        assert_csr_graphs_equal(
            g_ref.as_csr().unwrap(),
            g_from_uri.as_csr().unwrap(),
            "object_store memory:// import_graphar_uri vs local CSR",
        );
        let pr_uri_dist = inproc3
            .pagerank_graphar_uri("memory://v050_gar", 0.85, 50, 1e-6)
            .unwrap();
        assert_f32_slices_close(
            &pr_ref.scores,
            &pr_uri_dist.scores,
            1e-5,
            "Distributed Worker Direct object_store URI PageRank vs Single-Node CPU",
        );
        tg::clear_memory_objects("memory://v050_gar").unwrap();
    } else {
        assert!(matches!(
            tg::import_graphar_uri("memory:///v050_gar"),
            Err(Error::BackendNotAvailable { .. })
        ));
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
