//! Top-K similarity construction, CSV/feature ingestion, and delta/meta parity tests.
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
                .with_communities(comm_res.labels.into_vec()),
        )
        .unwrap();
    assert!(html_sampled.contains("@cosmos.gl/graph@3.6.2"));
    assert!(html_sampled.contains("\"has_communities\":true"));
    assert!(html_sampled.contains("\"has_coords\":true"));
    assert!(html_sampled.contains("Power-Law Community Demo"));
    assert!(!html_sampled.contains("</script><script>alert(1)"));

    let viz_root = tg_core::artifact::staging_dir(&std::env::temp_dir()).unwrap();
    let viz_dir = viz_root.join("graph");
    complex_g.export_graphar(&viz_dir, 32).unwrap();
    let scanned_viz = tg::import_graphar(&viz_dir, tg::LoadMode::Lazy).unwrap();
    let html_file = viz_dir.join("scanned_communities.html");
    scanned_viz.export_html(&html_file).unwrap();
    assert!(std::fs::metadata(&html_file).unwrap().len() > 4_000);
    drop(scanned_viz);
    std::fs::remove_dir_all(viz_root).unwrap();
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
