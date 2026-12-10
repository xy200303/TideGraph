//! Cross-backend parity tests over synthetic power-law pharma patent gene-target data
//! containing extreme super-hub entities (e.g. `TP53`, `EGFR`, `GAPDH`).
//!
//! Verifies:
//! 1. Exact Prefix-Filtered CPU SIMD == CPU Roaring == $O(N^2)$ Brute-Force Reference.
//! 2. Single-Tile In-Memory == Multi-Tile Out-of-Core `Arrow IPC mmap` Double Buffering + Checkpoint Resume + GraphAr.
//! 3. Single-Node == 3-Node Arrow Flight Unidirectional Ring Pipeline with `governor` Token-Bucket Rate Limiting.
//! 4. CPU SIMD DOPH MinHash == GPU `wgpu` Compute Shader (when `--features gpu` is enabled and adapter exists).
//! 5. Projection-free Implicit Bipartite PPR & Leiden Community Clustering correctness.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cmp::Ordering;
use std::net::SocketAddr;
use std::time::{SystemTime, UNIX_EPOCH};

use tidegraph_core::{load_graphar, BipartiteEntitySets, CsrSimGraph};
use tidegraph_kernels::{ComputeDevice, SimilarityMode};
use tidegraph_runtime::{
    ClusterMode, Context, ContextConfig, JaccardBuildOptions, RingFlightService,
};
use tokio::net::TcpListener;

/// Deterministic splitmix64 PRNG for reproducible synthetic power-law patent datasets.
fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Build a power-law synthetic patent dataset (`num_patents` nodes) featuring:
/// - 4 ubiquitous super-hub genes (`TP53`, `EGFR`, `GAPDH`, `TNF`) present in ~80% of patents;
/// - 6 tight therapeutic target clusters sharing specific rare gene signatures (`CLUSTER_g_t`);
/// - Zipf-like background gene mentions.
fn generate_powerlaw_pharma_dataset(num_patents: usize, weighted_idf: bool) -> BipartiteEntitySets {
    let mut seed = 0x2026_1210_CAFE_BEEF_u64;
    let mut node_names = Vec::with_capacity(num_patents);
    let mut entity_sets = Vec::with_capacity(num_patents);

    for i in 0..num_patents {
        node_names.push(format!("CN{:09}A", 110_000_000 + i));
        let mut genes = Vec::new();

        // Super-hub noise genes (~80% prevalence) that would trigger clique explosion without rarity pruning.
        for hub in ["TP53", "EGFR", "GAPDH", "TNF"] {
            if (next_rand(&mut seed) % 100) < 80 {
                genes.push(hub.to_string());
            }
        }

        // Assign patent to one of 6 therapeutic rare-target clusters.
        let cluster_id = i % 6;
        for marker in 0..5 {
            if (next_rand(&mut seed) % 100) < 85 {
                genes.push(format!("RARE_TARGET_C{}_M{}", cluster_id, marker));
            }
        }

        // Background long-tail genes (100 distinct genes).
        let extra = 2 + (next_rand(&mut seed) % 4) as usize;
        for _ in 0..extra {
            let g_id = next_rand(&mut seed) % 100;
            genes.push(format!("GENE_{:03}", g_id));
        }

        entity_sets.push(genes);
    }

    let ctx = Context::new(ContextConfig::default()).unwrap();
    ctx.encode_string_sets(&node_names, &entity_sets, weighted_idf)
        .unwrap()
}

/// Independent $O(N^2)$ brute-force weighted Jaccard reference to verify zero false negatives in prefix filtering.
fn brute_force_jaccard_reference(
    bi: &BipartiteEntitySets,
    top_k: usize,
    threshold_tau: f32,
) -> CsrSimGraph {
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

        for (dst, w) in cands {
            indices.push(dst);
            weights.push(w);
        }
        indptr.push(indices.len() as i64);
    }

    CsrSimGraph::new(n, indptr, indices, weights).unwrap()
}

fn assert_csr_graphs_equal(a: &CsrSimGraph, b: &CsrSimGraph, label: &str) {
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

#[test]
fn parity_exact_simd_vs_roaring_vs_bruteforce_powerlaw() {
    let bi = generate_powerlaw_pharma_dataset(180, true);
    let top_k = 12;
    let tau = 0.32_f32;

    let reference = brute_force_jaccard_reference(&bi, top_k, tau);

    let ctx_simd = Context::new(ContextConfig {
        device: ComputeDevice::CpuSimd,
        tile_nodes: 180,
        ..ContextConfig::default()
    })
    .unwrap();
    let g_simd = ctx_simd
        .build_jaccard_graph(
            &bi,
            &JaccardBuildOptions {
                top_k,
                threshold_tau: tau,
                mode: SimilarityMode::Exact,
                tile_nodes: Some(180),
                save_graphar_dir: None,
            },
        )
        .unwrap();

    let ctx_roaring = Context::new(ContextConfig {
        device: ComputeDevice::CpuRoaring,
        tile_nodes: 180,
        ..ContextConfig::default()
    })
    .unwrap();
    let g_roaring = ctx_roaring
        .build_jaccard_graph(
            &bi,
            &JaccardBuildOptions {
                top_k,
                threshold_tau: tau,
                mode: SimilarityMode::Exact,
                tile_nodes: Some(180),
                save_graphar_dir: None,
            },
        )
        .unwrap();

    assert!(reference.num_edges() > 300);
    assert_csr_graphs_equal(&reference, &g_simd, "BruteForce vs CpuSimd");
    assert_csr_graphs_equal(&reference, &g_roaring, "BruteForce vs CpuRoaring");
}

#[test]
fn parity_in_memory_vs_out_of_core_mmap_checkpoint_and_graphar() {
    let bi = generate_powerlaw_pharma_dataset(160, true);
    let top_k = 10;
    let tau = 0.30_f32;

    // 1. Single-tile in-memory baseline
    let ctx_mem = Context::new(ContextConfig {
        device: ComputeDevice::CpuSimd,
        tile_nodes: 160,
        work_dir: None,
        ..ContextConfig::default()
    })
    .unwrap();
    let g_mem = ctx_mem
        .build_jaccard_graph(
            &bi,
            &JaccardBuildOptions {
                top_k,
                threshold_tau: tau,
                mode: SimilarityMode::Exact,
                tile_nodes: Some(160),
                save_graphar_dir: None,
            },
        )
        .unwrap();

    // 2. Prime-sized multi-tile (tile_nodes = 37) Out-of-Core `Arrow IPC mmap` Ping-Pong + GraphAr output
    let unique_tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let temp_root = std::env::temp_dir().join(format!("tidegraph_ooc_test_{}", unique_tag));
    let work_dir = temp_root.join("nvme_work");
    let graphar_dir = temp_root.join("out.graphar");

    let ctx_ooc = Context::new(ContextConfig {
        device: ComputeDevice::CpuSimd,
        tile_nodes: 37,
        work_dir: Some(work_dir.clone()),
        ..ContextConfig::default()
    })
    .unwrap();

    let g_ooc = ctx_ooc
        .build_jaccard_graph(
            &bi,
            &JaccardBuildOptions {
                top_k,
                threshold_tau: tau,
                mode: SimilarityMode::Exact,
                tile_nodes: Some(37),
                save_graphar_dir: Some(graphar_dir.clone()),
            },
        )
        .unwrap();

    assert_csr_graphs_equal(&g_mem, &g_ooc, "InMemory vs OutOfCore mmap Ping-Pong");

    // 3. Re-run against the same `work_dir` to exercise CheckpointManifest fast-path resume
    let g_resumed = ctx_ooc
        .build_jaccard_graph(
            &bi,
            &JaccardBuildOptions {
                top_k,
                threshold_tau: tau,
                mode: SimilarityMode::Exact,
                tile_nodes: Some(37),
                save_graphar_dir: None,
            },
        )
        .unwrap();
    assert_csr_graphs_equal(&g_mem, &g_resumed, "InMemory vs Checkpointed Resume");

    // 4. Reload persisted Apache GraphAr Parquet chunks and assert parity
    let g_loaded = load_graphar(&graphar_dir).unwrap();
    assert_csr_graphs_equal(&g_mem, &g_loaded, "InMemory vs GraphAr Reload");

    let _ = std::fs::remove_dir_all(&temp_root);
}

#[test]
fn parity_single_node_vs_distributed_flight_ring_with_rate_limit() {
    let bi = generate_powerlaw_pharma_dataset(120, true);
    let top_k = 8;
    let tau = 0.35_f32;
    let world_size = 3_usize;
    let part_nodes = bi.num_nodes.div_ceil(world_size);

    // Baseline single-node graph
    let ctx_single = Context::new(ContextConfig {
        device: ComputeDevice::CpuSimd,
        tile_nodes: 120,
        ..ContextConfig::default()
    })
    .unwrap();
    let g_single = ctx_single
        .build_jaccard_graph(
            &bi,
            &JaccardBuildOptions {
                top_k,
                threshold_tau: tau,
                mode: SimilarityMode::Exact,
                tile_nodes: Some(120),
                save_graphar_dir: None,
            },
        )
        .unwrap();

    // Spin up 3 in-process Arrow Flight Ring workers on ephemeral ports with 20 MiB/s governor bandwidth caps.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    let mut peer_urls = Vec::with_capacity(world_size);
    let mut services = Vec::with_capacity(world_size);
    let mut shutdown_senders = Vec::with_capacity(world_size);

    for rank in 0..world_size {
        let shard = bi.slice_tile(rank * part_nodes, part_nodes).unwrap();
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

    // Execute all 3 workers around the unidirectional Flight Ring and concatenate partition outputs.
    let mut partition_graphs = Vec::with_capacity(world_size);
    for rank in 0..world_size {
        let ctx_rank = Context::new(ContextConfig {
            cluster: ClusterMode::FlightRing {
                peer_urls: peer_urls.clone(),
                local_rank: rank,
            },
            device: ComputeDevice::CpuSimd,
            max_net_bw_bps: 20 * 1024 * 1024,
            ..ContextConfig::default()
        })
        .unwrap();

        let part_g = ctx_rank
            .build_jaccard_graph(
                &bi,
                &JaccardBuildOptions {
                    top_k,
                    threshold_tau: tau,
                    mode: SimilarityMode::Exact,
                    tile_nodes: None,
                    save_graphar_dir: None,
                },
            )
            .unwrap();
        partition_graphs.push(part_g);
    }

    let g_ring = CsrSimGraph::concat_tiles(&partition_graphs).unwrap();
    assert_csr_graphs_equal(&g_single, &g_ring, "SingleNode vs 3-Node Arrow Flight Ring");

    // Confirm token-bucket rate limiters actively metered ring traffic across all 3 nodes.
    let total_tx: u64 = services
        .iter()
        .map(|s| s.rate_limiter().total_transmitted_bytes())
        .sum();
    assert!(total_tx > 0, "expected positive Flight Ring bytes metered");

    for tx in shutdown_senders {
        let _ = tx.send(());
    }
}

#[test]
fn analytics_implicit_ppr_and_leiden_recover_planted_target_clusters() {
    let bi = generate_powerlaw_pharma_dataset(120, true);
    let ctx = Context::new(ContextConfig::default()).unwrap();

    // Seed node 0 belongs to therapeutic cluster 0 (`i % 6 == 0`).
    let ppr = ctx.compute_implicit_ppr(&bi, &[0], 0.85, 40, 1e-6).unwrap();
    let total_mass: f32 = ppr.node_scores.iter().sum();
    assert!((total_mass - 1.0).abs() < 1e-3);

    // Same-cluster patent (node 6) must score strictly higher than cross-cluster patent (node 1)
    // despite both sharing ubiquitous super-hub genes like TP53!
    assert!(
        ppr.node_scores[6] > ppr.node_scores[1],
        "expected same-cluster patent score {} > cross-cluster score {}",
        ppr.node_scores[6],
        ppr.node_scores[1]
    );

    // Build similarity graph and verify Leiden community detection & WCC & PageRank.
    let sim_graph = ctx
        .build_jaccard_graph(
            &bi,
            &JaccardBuildOptions {
                top_k: 12,
                threshold_tau: 0.28,
                mode: SimilarityMode::Exact,
                tile_nodes: Some(60),
                save_graphar_dir: None,
            },
        )
        .unwrap();

    let leiden = ctx.compute_leiden(&sim_graph, 1.0).unwrap();
    assert!(
        leiden.num_communities >= 4 && leiden.num_communities <= 12,
        "expected ~6 planted clusters, got {}",
        leiden.num_communities
    );
    assert!(
        leiden.modularity > 0.45,
        "expected strong modularity > 0.45 on planted clusters, got {}",
        leiden.modularity
    );

    let pr = ctx.compute_pagerank(&sim_graph, 0.85, 50, 1e-6).unwrap();
    let pr_sum: f32 = pr.scores.iter().sum();
    assert!((pr_sum - 1.0).abs() < 1e-3);

    let wcc = ctx.compute_wcc(&sim_graph);
    assert_eq!(wcc.len(), sim_graph.num_nodes);
}

#[test]
fn general_small_graph_csv_edges_in_memory_tuples_and_feature_csv() {
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("tidegraph_csv_test_{}", tag));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Direct CSV edge-list loading (string node IDs, two disconnected triangles -> 2 Leiden communities & 2 WCCs)
    let edges_csv = dir.join("edges.csv");
    std::fs::write(
        &edges_csv,
        "source,target,weight\n\
         alice,bob,0.9\n\
         bob,carol,0.85\n\
         alice,carol,0.95\n\
         dave,erin,0.88\n\
         erin,frank,0.92\n\
         dave,frank,0.90\n",
    )
    .unwrap();

    let ctx = Context::new(ContextConfig::default()).unwrap();
    let g_csv = ctx.load_edges_csv(&edges_csv, true, b',', false).unwrap();
    assert_eq!(g_csv.num_nodes, 6);
    assert_eq!(g_csv.num_edges(), 12); // undirected expands 6 edges -> 12 directed arcs
    assert_eq!(g_csv.node_names.as_ref().unwrap()[0], "alice");

    let wcc = ctx.compute_wcc(&g_csv);
    assert_eq!(wcc[0], wcc[1]);
    assert_eq!(wcc[1], wcc[2]);
    assert_ne!(wcc[0], wcc[3]);

    let leiden = ctx.compute_leiden(&g_csv, 1.0).unwrap();
    assert_eq!(leiden.num_communities, 2);
    assert!(leiden.modularity > 0.45);

    // 2. Direct in-memory `(u, v, w)` tuple builder for quick small-graph analytics
    let g_mem = ctx
        .build_graph_from_edges(None, &[(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)], false)
        .unwrap();
    assert_eq!(g_mem.num_nodes, 3);
    let pr = ctx.compute_pagerank(&g_mem, 0.85, 30, 1e-6).unwrap();
    assert!((pr.scores[0] - 1.0 / 3.0).abs() < 1e-3);

    // 3. Direct 2-column feature-set CSV (`item_id,tag1|tag2|tag3`) -> Jaccard co-occurrence graph
    let sets_csv = dir.join("item_features.csv");
    std::fs::write(
        &sets_csv,
        "node_id,features\n\
         doc_1,rust|graph|simd|common_tag\n\
         doc_2,rust|graph|simd|common_tag\n\
         doc_3,distributed|flight|ring|common_tag\n\
         doc_4,distributed|flight|ring|common_tag\n",
    )
    .unwrap();

    let bi_csv = ctx
        .load_entity_sets_csv(&sets_csv, true, b',', '|', true)
        .unwrap();
    assert_eq!(bi_csv.num_nodes, 4);
    let co_graph = ctx
        .build_jaccard_graph(
            &bi_csv,
            &JaccardBuildOptions {
                top_k: 3,
                threshold_tau: 0.5,
                mode: SimilarityMode::Exact,
                tile_nodes: None,
                save_graphar_dir: None,
            },
        )
        .unwrap();
    assert_eq!(co_graph.num_edges(), 4);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "gpu")]
#[test]
fn parity_doph_cpu_simd_vs_gpu_wgpu_when_adapter_present() {
    if !tidegraph_kernels::has_gpu_backend() {
        return;
    }
    let bi = generate_powerlaw_pharma_dataset(128, true);

    let ctx_cpu = Context::new(ContextConfig {
        device: ComputeDevice::CpuSimd,
        tile_nodes: 64,
        ..ContextConfig::default()
    })
    .unwrap();
    let g_cpu = ctx_cpu
        .build_jaccard_graph(
            &bi,
            &JaccardBuildOptions {
                top_k: 8,
                threshold_tau: 0.25,
                mode: SimilarityMode::ApproxDoph,
                tile_nodes: Some(64),
                save_graphar_dir: None,
            },
        )
        .unwrap();

    let ctx_gpu = Context::new(ContextConfig {
        device: ComputeDevice::Gpu,
        tile_nodes: 64,
        ..ContextConfig::default()
    })
    .unwrap();
    let g_gpu = ctx_gpu
        .build_jaccard_graph(
            &bi,
            &JaccardBuildOptions {
                top_k: 8,
                threshold_tau: 0.25,
                mode: SimilarityMode::ApproxDoph,
                tile_nodes: Some(64),
                save_graphar_dir: None,
            },
        )
        .unwrap();

    assert_csr_graphs_equal(&g_cpu, &g_gpu, "DOPH CpuSimd vs Gpu wgpu");
}
