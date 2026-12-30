//! In-memory vs lazy GraphAr/IPC out-of-core, centrality/community, mask, and GraphRAG parity.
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

    // Unmasked support cannot authorize a masked CPU fallback.
    for graph in [&g_mem, &g_delta, &g_scan] {
        for engine in [
            tg::Engine::Gpu,
            tg::Engine::named("unregistered_mask_backend"),
        ] {
            assert!(matches!(
                graph.bfs_roaring_on(1, &mask_bytes, engine.clone()),
                Err(tg::Error::BackendNotAvailable { .. } | tg::Error::BackendUnsupported { .. })
            ));
            assert!(matches!(
                graph.ppr_roaring_on(&[1], 0.85, 2, 0., &mask_bytes, engine),
                Err(tg::Error::BackendNotAvailable { .. } | tg::Error::BackendUnsupported { .. })
            ));
        }
        let empty = graph
            .ppr_roaring_on(&[0], 0.85, 2, 0., &mask_bytes, tg::Engine::Cpu)
            .unwrap();
        assert_eq!(empty.iterations, 0);
        assert!(empty.scores.iter().all(|&v| v == 0.));
    }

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
