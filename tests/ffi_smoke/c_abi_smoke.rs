//! Zero-`ctx` C-ABI (`include/tidegraph.h`) boundary smoke tests:
//! lifecycle safety, null-pointer rejection, explicit-GPU fail-fast status codes,
//! existing-graph import & `mode=lazy`, computational builds (`tg_build_jaccard`, `tg_build_cosine_knn`),
//! routine topology queries, centralities, and Arrow C Data Interface zero-copy handoff.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::ffi::{CStr, CString};
use std::ptr;
use std::time::{SystemTime, UNIX_EPOCH};

use arrow::array::{
    Array, Float32Array, Float64Array, Int64Array, StringArray, StructArray, UInt8Array,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi};
use arrow_array::RecordBatch;
use tidegraph_ffi::{
    TgArrowEdgeOptions, TgBuildOptions, TgByteBuffer, TgCatalogOptions, TgCsvEdgeOptions, TgEngine,
    TgFeatureLoadOptions, TgFeatureSet, TgGraph, TgImplicitGraph, TgLinkPredictionMetric,
    TgMetaStore, TgStatus, TgVectorSet, tg_build_cosine_knn, tg_build_cosine_knn_f16,
    tg_build_edges_json, tg_build_jaccard, tg_byte_buffer_free, tg_current_engine_name,
    tg_decode_roaring, tg_encode_features_csr, tg_encode_roaring, tg_export_graphar,
    tg_export_html, tg_export_pg, tg_features_dimensions, tg_features_free,
    tg_features_implicit_ppr, tg_features_is_disk_scanned, tg_graph_add_edges,
    tg_graph_add_temporal_edges, tg_graph_add_typed_edges, tg_graph_as_raw_csr,
    tg_graph_bellman_ford, tg_graph_betweenness_centrality, tg_graph_bfs, tg_graph_bfs_roaring,
    tg_graph_causal_subgraph_json, tg_graph_compact, tg_graph_compact_to_ipc,
    tg_graph_context_subgraph_json, tg_graph_degree, tg_graph_edge_counts,
    tg_graph_export_arrow_csr, tg_graph_filter_nodes_roaring, tg_graph_filter_time_window,
    tg_graph_find_cycle, tg_graph_free, tg_graph_greedy_coloring, tg_graph_has_edge,
    tg_graph_is_disk_scanned, tg_graph_k_core, tg_graph_k_shortest_paths, tg_graph_k_truss,
    tg_graph_layout_forceatlas2, tg_graph_leiden, tg_graph_leiden_roaring,
    tg_graph_link_prediction, tg_graph_map_edges_kernel_json, tg_graph_max_flow,
    tg_graph_max_weight_matching, tg_graph_pagerank, tg_graph_pagerank_roaring,
    tg_graph_pending_delta_edges, tg_graph_ppr_roaring, tg_graph_propagate_json,
    tg_graph_remove_edges, tg_graph_set_node_types, tg_graph_stats, tg_graph_steiner_tree,
    tg_graph_subgraph, tg_graph_subgraph_roaring, tg_graph_triangles, tg_graph_wcc,
    tg_has_object_store_backend, tg_has_redb_backend, tg_implicit_graph_create,
    tg_implicit_graph_free, tg_implicit_graph_hits, tg_implicit_graph_materialize_topk,
    tg_implicit_graph_pagerank, tg_import_arrow_batch, tg_import_csv_ex, tg_import_edges,
    tg_import_graphar, tg_import_ipc, tg_import_pg, tg_import_temporal_edges,
    tg_import_typed_edges, tg_last_error_message, tg_list_backends_json, tg_load_features_csv,
    tg_load_vectors, tg_meta_intern_nodes, tg_meta_intern_space_nodes, tg_meta_resolve_space_nodes,
    tg_meta_store_free, tg_meta_store_open, tg_node_names_free, tg_preflight_csv_json,
    tg_reset_engine, tg_set_engine_name, tg_string_free, tg_vectors_free,
};

#[test]
fn ffi_zero_ctx_lifecycle_arrow_cdata_and_explicit_gpu_guards() {
    unsafe {
        // 1. Null-pointer guard returns InvalidArgument cleanly without panicking across FFI.
        let bad_st = tg_import_edges(
            4,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            2,
            false,
            ptr::null_mut(),
        );
        assert_eq!(bad_st, TgStatus::InvalidArgument);
        let err_msg = CStr::from_ptr(tg_last_error_message()).to_string_lossy();
        assert!(err_msg.contains("null"));

        // 2. Direct import of an existing graph (`tg_import_edges`) + routine stats & queries.
        let src_ids: [u32; 4] = [0, 1, 2, 2];
        let dst_ids: [u32; 4] = [1, 2, 0, 3];
        let mut imported_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_edges(
                4,
                src_ids.as_ptr(),
                dst_ids.as_ptr(),
                ptr::null(),
                4,
                false,
                &mut imported_g
            ),
            TgStatus::Ok
        );

        let (mut entries, mut logical, mut loops) = (0usize, 0usize, 0usize);
        assert_eq!(
            tg_graph_edge_counts(imported_g, &mut entries, &mut logical, &mut loops),
            TgStatus::Ok
        );
        assert_eq!((entries, logical, loops), (8, 4, 0));
        assert_eq!(
            tg_graph_edge_counts(ptr::null(), ptr::null_mut(), &mut logical, ptr::null_mut()),
            TgStatus::InvalidArgument
        );
        assert_eq!(logical, 4);
        let (mut n_nodes, mut n_edges, mut is_dir, mut dens) = (0_usize, 0_usize, true, 0.0_f64);
        assert_eq!(
            tg_graph_stats(
                imported_g,
                &mut n_nodes,
                &mut n_edges,
                &mut is_dir,
                &mut dens
            ),
            TgStatus::Ok
        );
        assert_eq!(n_nodes, 4);
        assert_eq!(n_edges, 8);
        assert!(!is_dir);

        let mut deg2 = 0_u32;
        assert_eq!(tg_graph_degree(imported_g, 2, &mut deg2), TgStatus::Ok);
        assert_eq!(deg2, 3);

        let (mut has_01, mut w_01) = (false, 0.0_f32);
        assert_eq!(
            tg_graph_has_edge(imported_g, 0, 1, &mut has_01, &mut w_01),
            TgStatus::Ok
        );
        assert!(has_01);
        assert!((w_01 - 1.0).abs() < 1e-5);

        // 3. Explicit GPU on CPU-only `tg_graph_leiden` MUST return `TG_STATUS_BACKEND_UNSUPPORTED`!
        let mut dummy_lbl = FFI_ArrowArray::empty();
        let mut dummy_lbl_schema = FFI_ArrowSchema::empty();
        let mut dummy_comm = 0_usize;
        let mut dummy_q = 0.0_f64;
        assert_eq!(
            tg_graph_leiden(
                imported_g,
                1.0,
                TgEngine::Gpu,
                &mut dummy_lbl,
                &mut dummy_lbl_schema,
                &mut dummy_comm,
                &mut dummy_q
            ),
            TgStatus::BackendUnsupported
        );
        assert!(dummy_lbl.is_released());

        // 4. Triangles, K-Core, BFS, Betweenness, WCC, and Subgraph over FFI:
        let mut total_tris = 0_u64;
        let mut per_tris = FFI_ArrowArray::empty();
        let mut per_tris_schema = FFI_ArrowSchema::empty();
        let mut local_cc = FFI_ArrowArray::empty();
        let mut local_cc_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_triangles(
                imported_g,
                TgEngine::Cpu,
                &mut total_tris,
                &mut per_tris,
                &mut per_tris_schema,
                &mut local_cc,
                &mut local_cc_schema
            ),
            TgStatus::Ok
        );
        let local_cc = Float32Array::from(from_ffi(local_cc, &local_cc_schema).unwrap());
        let per_tris = UInt64Array::from(from_ffi(per_tris, &per_tris_schema).unwrap());
        assert_eq!(total_tris, 1);
        drop(per_tris);
        drop(local_cc);

        let mut kcore_buf = FFI_ArrowArray::empty();
        let mut kcore_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_k_core(
                imported_g,
                TgEngine::Cpu,
                &mut kcore_buf,
                &mut kcore_buf_schema
            ),
            TgStatus::Ok
        );
        let kcore_buf = UInt32Array::from(from_ffi(kcore_buf, &kcore_buf_schema).unwrap());
        assert_eq!(kcore_buf.len(), 4);
        drop(kcore_buf);

        let mut bfs_buf = FFI_ArrowArray::empty();
        let mut bfs_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_bfs(
                imported_g,
                0,
                TgEngine::Cpu,
                &mut bfs_buf,
                &mut bfs_buf_schema
            ),
            TgStatus::Ok
        );
        let bfs_buf = UInt32Array::from(from_ffi(bfs_buf, &bfs_buf_schema).unwrap());
        assert_eq!(bfs_buf.len(), 4);
        drop(bfs_buf);

        let mut betw_buf = FFI_ArrowArray::empty();
        let mut betw_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_betweenness_centrality(
                imported_g,
                0,
                true,
                TgEngine::Cpu,
                &mut betw_buf,
                &mut betw_buf_schema
            ),
            TgStatus::Ok
        );
        let betw_buf = Float32Array::from(from_ffi(betw_buf, &betw_buf_schema).unwrap());
        assert_eq!(betw_buf.len(), 4);
        drop(betw_buf);

        let mut wcc_buf = FFI_ArrowArray::empty();
        let mut wcc_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_wcc(imported_g, TgEngine::Cpu, &mut wcc_buf, &mut wcc_buf_schema),
            TgStatus::Ok
        );
        let wcc_buf = UInt32Array::from(from_ffi(wcc_buf, &wcc_buf_schema).unwrap());
        assert_eq!(wcc_buf.len(), 4);
        drop(wcc_buf);

        // Export to GraphAr and scan lazily via `tg_import_graphar`:
        let tag = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let gar_dir = std::env::temp_dir().join(format!("tg_ffi_gar_{}", tag));
        let gar_cstr = CString::new(gar_dir.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(
            tg_export_graphar(imported_g, gar_cstr.as_ptr(), 2),
            TgStatus::Ok
        );
        let mut scanned_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_graphar(
                gar_cstr.as_ptr(),
                &TgCatalogOptions {
                    version: 1,
                    struct_size: size_of::<TgCatalogOptions>() as u32,
                    flags: 0,
                    mode: c"lazy".as_ptr(),
                    chunk_nodes: 0,
                    host_limit_bytes: 0
                },
                &mut scanned_g
            ),
            TgStatus::Ok
        );
        let seeds: [u32; 1] = [3];
        let mut sub_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_graph_subgraph(scanned_g, seeds.as_ptr(), 1, 1, &mut sub_g),
            TgStatus::Ok
        );
        tg_graph_free(sub_g);
        tg_graph_free(scanned_g);
        let _ = std::fs::remove_dir_all(&gar_dir);
        tg_graph_free(imported_g);

        // 5. Dense Cosine KNN (`tg_load_vectors` -> `tg_build_cosine_knn`):
        let vec_data: [f32; 12] = [1.0, 0.0, 0.0, 0.9, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.9, 0.1];
        let mut vec_set: *mut TgVectorSet = ptr::null_mut();
        assert_eq!(
            tg_load_vectors(vec_data.as_ptr(), vec_data.len(), 3, &mut vec_set),
            TgStatus::Ok
        );
        let mut knn_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_build_cosine_knn(
                vec_set,
                &TgBuildOptions::new(1, 0.5),
                TgEngine::Cpu,
                &mut knn_g
            ),
            TgStatus::Ok
        );
        tg_graph_free(knn_g);
        tg_vectors_free(vec_set);

        // 6. Sparse Features (`tg_encode_features_csr` -> `tg_build_jaccard` -> Arrow C Data Interface):
        let indptr: [i64; 5] = [0, 3, 6, 9, 12];
        let indices: [u32; 12] = [10, 20, 99, 10, 20, 99, 30, 40, 99, 30, 40, 99];
        let mut feats: *mut TgFeatureSet = ptr::null_mut();
        assert_eq!(
            tg_encode_features_csr(
                4,
                indptr.as_ptr(),
                indptr.len(),
                indices.as_ptr(),
                indices.len(),
                true,
                &mut feats,
            ),
            TgStatus::Ok
        );

        let (mut fn_nodes, mut fn_feats) = (0_usize, 0_usize);
        assert_eq!(
            tg_features_dimensions(feats, &mut fn_nodes, &mut fn_feats),
            TgStatus::Ok
        );
        assert_eq!(fn_nodes, 4);
        assert_eq!(fn_feats, 5);

        let mut graph: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_build_jaccard(
                feats,
                &TgBuildOptions::new(2, 0.5),
                TgEngine::Cpu,
                &mut graph
            ),
            TgStatus::Ok
        );

        let (mut gn, mut ge) = (0_usize, 0_usize);
        let mut ip_ptr: *const i64 = ptr::null();
        let mut id_ptr: *const u32 = ptr::null();
        let mut wt_ptr: *const f32 = ptr::null();
        assert_eq!(
            tg_graph_as_raw_csr(
                graph,
                &mut gn,
                &mut ge,
                &mut ip_ptr,
                &mut id_ptr,
                &mut wt_ptr
            ),
            TgStatus::Ok
        );
        assert_eq!(gn, 4);
        assert_eq!(ge, 4);

        let mut ip_arr = FFI_ArrowArray::empty();
        let mut ip_sch = FFI_ArrowSchema::empty();
        let mut id_arr = FFI_ArrowArray::empty();
        let mut id_sch = FFI_ArrowSchema::empty();
        let mut wt_arr = FFI_ArrowArray::empty();
        let mut wt_sch = FFI_ArrowSchema::empty();

        assert_eq!(
            tg_graph_export_arrow_csr(
                graph,
                &mut ip_arr,
                &mut ip_sch,
                &mut id_arr,
                &mut id_sch,
                &mut wt_arr,
                &mut wt_sch,
            ),
            TgStatus::Ok
        );

        let imported_ip = Int64Array::from(from_ffi(ip_arr, &ip_sch).unwrap());
        let imported_id = UInt32Array::from(from_ffi(id_arr, &id_sch).unwrap());
        let imported_wt = Float32Array::from(from_ffi(wt_arr, &wt_sch).unwrap());
        assert_eq!(imported_ip.len(), 5);
        assert_eq!(imported_id.values(), &[1, 0, 3, 2]);
        assert!((imported_wt.value(0) - 1.0).abs() < 1e-5);

        let seeds_ppr: [u32; 1] = [0];
        let mut node_scores = FFI_ArrowArray::empty();
        let mut node_scores_schema = FFI_ArrowSchema::empty();
        let mut feat_scores = FFI_ArrowArray::empty();
        let mut feat_scores_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_features_implicit_ppr(
                feats,
                seeds_ppr.as_ptr(),
                1,
                0.85,
                30,
                1e-6,
                TgEngine::Cpu,
                &mut node_scores,
                &mut node_scores_schema,
                &mut feat_scores,
                &mut feat_scores_schema
            ),
            TgStatus::Ok
        );
        let feat_scores = Float32Array::from(from_ffi(feat_scores, &feat_scores_schema).unwrap());
        let node_scores = Float32Array::from(from_ffi(node_scores, &node_scores_schema).unwrap());
        assert_eq!(node_scores.len(), 4);
        drop(node_scores);
        drop(feat_scores);

        let mut pr_buf = FFI_ArrowArray::empty();
        let mut pr_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_pagerank(
                graph,
                0.85,
                30,
                1e-6,
                TgEngine::Cpu,
                &mut pr_buf,
                &mut pr_buf_schema
            ),
            TgStatus::Ok
        );
        let pr_buf = Float32Array::from(from_ffi(pr_buf, &pr_buf_schema).unwrap());
        assert_eq!(pr_buf.len(), 4);
        drop(pr_buf);

        let cpu_name = CString::new("cpu").unwrap();
        assert_eq!(tg_set_engine_name(cpu_name.as_ptr()), TgStatus::Ok);
        let mut cur_name_ptr: *mut std::os::raw::c_char = ptr::null_mut();
        assert_eq!(tg_current_engine_name(&mut cur_name_ptr), TgStatus::Ok);
        assert_eq!(CStr::from_ptr(cur_name_ptr).to_string_lossy(), "cpu");
        tg_string_free(cur_name_ptr);

        let mut backends_json_ptr: *mut std::os::raw::c_char = ptr::null_mut();
        assert_eq!(tg_list_backends_json(&mut backends_json_ptr), TgStatus::Ok);
        let backends_json = CStr::from_ptr(backends_json_ptr).to_string_lossy();
        assert!(backends_json.contains("\"cpu\""));
        assert!(backends_json.contains("\"graphscope\""));
        tg_string_free(backends_json_ptr);

        tg_graph_free(graph);
        tg_features_free(feats);
        tg_reset_engine();
    }
}

#[test]
fn ffi_named_column_csv_and_out_of_core_scan_csv_and_features() {
    unsafe {
        let tag = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("tg_ffi_csv_scan_{}", tag));
        std::fs::create_dir_all(&root).unwrap();

        let nodes_path = root.join("nodes.csv");
        let edges_path = root.join("edges.csv");
        let feats_path = root.join("features.csv");
        std::fs::write(
            &nodes_path,
            "label,node_id\nAlpha,N0\nBeta,N1\nGamma,N2\nIsolated,N3\n",
        )
        .unwrap();
        std::fs::write(
            &edges_path,
            "row,src_node,kind,dst_node,edge_w\n1,N0,rel,N1,0.8\n2,N1,rel,N2,0.9\n3,N2,rel,N0,0.7\n",
        )
        .unwrap();
        std::fs::write(
            &feats_path,
            "idx,node_id,note,entities\n0,N0,x,g1|g2|hub\n1,N1,y,g1|g2|hub\n2,N2,z,g3|g4|hub\n3,N3,w,g3|g4|hub\n",
        )
        .unwrap();

        let nodes_c = CString::new(nodes_path.to_string_lossy().as_bytes()).unwrap();
        let edges_c = CString::new(edges_path.to_string_lossy().as_bytes()).unwrap();
        let feats_c = CString::new(feats_path.to_string_lossy().as_bytes()).unwrap();
        let src_c = CString::new("src_node").unwrap();
        let dst_c = CString::new("dst_node").unwrap();
        let wt_c = CString::new("edge_w").unwrap();
        let nid_c = CString::new("node_id").unwrap();
        let ent_c = CString::new("entities").unwrap();
        let cache_edge_c =
            CString::new(root.join("edge_cache").to_string_lossy().as_bytes()).unwrap();
        let cache_feat_c =
            CString::new(root.join("feat_cache").to_string_lossy().as_bytes()).unwrap();

        let mut edge_opts = TgCsvEdgeOptions {
            version: 1,
            struct_size: size_of::<TgCsvEdgeOptions>() as u32,
            flags: 0,
            has_header: true,
            delimiter: b',',
            directed: false,
            src_col: src_c.as_ptr(),
            dst_col: dst_c.as_ptr(),
            weight_col: wt_c.as_ptr(),
            nodes_csv_path: nodes_c.as_ptr(),
            node_col: nid_c.as_ptr(),
            nodes_has_header: true,
            chunk_nodes: 2,
            cache_dir: cache_edge_c.as_ptr(),
            timestamp_col: ptr::null(),
            mode: ptr::null(),
        };

        let mut g_mem: *mut TgGraph = ptr::null_mut();
        let mut g_scan: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_csv_ex(edges_c.as_ptr(), &edge_opts, &mut g_mem),
            TgStatus::Ok
        );
        let mut report = ptr::null_mut();
        assert_eq!(
            tg_preflight_csv_json(edges_c.as_ptr(), &edge_opts, &mut report),
            TgStatus::Ok
        );
        assert!(!report.is_null());
        assert!(
            std::ffi::CStr::from_ptr(report)
                .to_str()
                .unwrap()
                .contains("peak_host_bytes")
        );
        tidegraph_ffi::tg_string_free(report);
        edge_opts.mode = c"lazy".as_ptr();
        assert_eq!(
            tg_import_csv_ex(edges_c.as_ptr(), &edge_opts, &mut g_scan),
            TgStatus::Ok
        );

        let (mut disk_mem, mut disk_scan) = (true, false);
        assert_eq!(tg_graph_is_disk_scanned(g_mem, &mut disk_mem), TgStatus::Ok);
        assert_eq!(
            tg_graph_is_disk_scanned(g_scan, &mut disk_scan),
            TgStatus::Ok
        );
        assert!(!disk_mem);
        assert!(disk_scan);

        let (mut n1, mut e1) = (0_usize, 0_usize);
        let (mut n2, mut e2) = (0_usize, 0_usize);
        assert_eq!(
            tg_graph_stats(g_mem, &mut n1, &mut e1, ptr::null_mut(), ptr::null_mut()),
            TgStatus::Ok
        );
        assert_eq!(
            tg_graph_stats(g_scan, &mut n2, &mut e2, ptr::null_mut(), ptr::null_mut()),
            TgStatus::Ok
        );
        assert_eq!(n1, 4);
        assert_eq!(n2, 4);
        assert_eq!(e1, 6);
        assert_eq!(e2, 6);

        tg_graph_free(g_mem);
        tg_graph_free(g_scan);

        let mut feat_opts = TgFeatureLoadOptions {
            mode: c"full".as_ptr(),
            host_limit_bytes: 0,
            version: 1,
            struct_size: size_of::<TgFeatureLoadOptions>() as u32,
            flags: 0,
            has_header: true,
            delimiter: b',',
            item_sep: b'|',
            weighted_idf: true,
            node_col: nid_c.as_ptr(),
            features_col: ent_c.as_ptr(),
            tile_nodes: 2,
            cache_dir: cache_feat_c.as_ptr(),
        };
        let mut fs_mem: *mut TgFeatureSet = ptr::null_mut();
        let mut fs_scan: *mut TgFeatureSet = ptr::null_mut();
        assert_eq!(
            tg_load_features_csv(feats_c.as_ptr(), &feat_opts, &mut fs_mem),
            TgStatus::Ok
        );
        feat_opts.mode = c"lazy".as_ptr();
        assert_eq!(
            tg_load_features_csv(feats_c.as_ptr(), &feat_opts, &mut fs_scan),
            TgStatus::Ok
        );
        let mut fs_disk = false;
        assert_eq!(
            tg_features_is_disk_scanned(fs_scan, &mut fs_disk),
            TgStatus::Ok
        );
        assert!(fs_disk);

        let mut jac_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_build_jaccard(
                fs_scan,
                &TgBuildOptions::new(2, 0.4),
                TgEngine::Cpu,
                &mut jac_g
            ),
            TgStatus::Ok
        );
        tg_graph_free(jac_g);
        tg_features_free(fs_mem);
        tg_features_free(fs_scan);
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[test]
fn ffi_dynamic_delta_temporal_arrow_batch_and_f16_knn() {
    use std::sync::Arc;

    unsafe {
        // 1. Temporal import, dynamic delta overlay mutations, and time-window slicing via C ABI:
        let srcs: [u32; 3] = [0, 1, 2];
        let dsts: [u32; 3] = [1, 2, 0];
        let wts: [f32; 3] = [1.0, 2.0, 1.5];
        let ts: [i64; 3] = [100, 200, 300];
        let mut g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_temporal_edges(
                4,
                srcs.as_ptr(),
                dsts.as_ptr(),
                wts.as_ptr(),
                ts.as_ptr(),
                3,
                true,
                &mut g
            ),
            TgStatus::Ok
        );

        let add_s: [u32; 1] = [2];
        let add_d: [u32; 1] = [3];
        let add_w: [f32; 1] = [0.75];
        let add_t: [i64; 1] = [400];
        assert_eq!(
            tg_graph_add_temporal_edges(
                g,
                add_s.as_ptr(),
                add_d.as_ptr(),
                add_w.as_ptr(),
                add_t.as_ptr(),
                1
            ),
            TgStatus::Ok
        );
        let extra_s: [u32; 1] = [3];
        let extra_d: [u32; 1] = [0];
        assert_eq!(
            tg_graph_add_edges(g, extra_s.as_ptr(), extra_d.as_ptr(), ptr::null(), 1),
            TgStatus::Ok
        );
        let mut pending = 0_usize;
        assert_eq!(tg_graph_pending_delta_edges(g, &mut pending), TgStatus::Ok);
        assert!(pending >= 2);

        let rm_s: [u32; 1] = [0];
        let rm_d: [u32; 1] = [1];
        assert_eq!(
            tg_graph_remove_edges(g, rm_s.as_ptr(), rm_d.as_ptr(), 1),
            TgStatus::Ok
        );
        let mut has_01 = true;
        assert_eq!(
            tg_graph_has_edge(g, 0, 1, &mut has_01, ptr::null_mut()),
            TgStatus::Ok
        );
        assert!(!has_01);

        assert_eq!(tg_graph_compact(g), TgStatus::Ok);
        assert_eq!(tg_graph_pending_delta_edges(g, &mut pending), TgStatus::Ok);
        assert_eq!(pending, 0);

        let mut win_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_graph_filter_time_window(g, 150, 350, &mut win_g),
            TgStatus::Ok
        );
        let (mut wn, mut we) = (0_usize, 0_usize);
        assert_eq!(
            tg_graph_stats(win_g, &mut wn, &mut we, ptr::null_mut(), ptr::null_mut()),
            TgStatus::Ok
        );
        assert_eq!(wn, 4);
        assert_eq!(we, 2); // (1,2)@200 and (2,0)@300
        tg_graph_free(win_g);
        tg_graph_free(g);

        // 2. Zero-copy Arrow C Data Interface `RecordBatch` import (`tg_import_arrow_batch`):
        let schema = Arc::new(Schema::new(vec![
            Field::new("from", DataType::Utf8, false),
            Field::new("to", DataType::Utf8, false),
            Field::new("w", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["A", "B", "C"])),
                Arc::new(StringArray::from(vec!["B", "C", "A"])),
                Arc::new(Float64Array::from(vec![1.0, 0.5, 0.8])),
            ],
        )
        .unwrap();
        let struct_data = StructArray::from(batch).into_data();
        let (mut ffi_arr, ffi_sch) = to_ffi(&struct_data).unwrap();
        let from_c = CString::new("from").unwrap();
        let to_c = CString::new("to").unwrap();
        let w_c = CString::new("w").unwrap();
        let mut arrow_g: *mut TgGraph = ptr::null_mut();
        let mut opts = TgArrowEdgeOptions {
            version: 1,
            struct_size: size_of::<TgArrowEdgeOptions>() as u32,
            flags: 0,
            src_col: from_c.as_ptr(),
            dst_col: to_c.as_ptr(),
            weight_col: w_c.as_ptr(),
            timestamp_col: ptr::null(),
            edge_type_col: ptr::null(),
            edge_seq_id_col: ptr::null(),
            directed: true,
            retain_extra_properties: true,
            cache_dir: ptr::null(),
            mode: c"full".as_ptr(),
            host_limit_bytes: 0,
            scratch_limit_bytes: 0,
            chunk_nodes: 1,
            num_nodes_hint: 0,
        };
        opts.struct_size = 8;
        assert_eq!(
            tg_import_arrow_batch(&mut ffi_arr, &ffi_sch, &opts, &mut arrow_g),
            TgStatus::InvalidArgument
        );
        assert!(!ffi_arr.is_released());
        assert!(arrow_g.is_null());
        opts.struct_size = size_of::<TgArrowEdgeOptions>() as u32;
        let mut report = ptr::null_mut();
        assert_eq!(
            tidegraph_ffi::tg_preflight_arrow_json(&mut ffi_arr, &ffi_sch, &opts, &mut report),
            TgStatus::Ok
        );
        assert!(ffi_arr.is_released());
        assert!(
            CStr::from_ptr(report)
                .to_str()
                .unwrap()
                .contains("recommendation")
        );
        tidegraph_ffi::tg_string_free(report);
        let (mut ffi_arr, ffi_sch) = to_ffi(&struct_data).unwrap();
        opts.flags = tidegraph_ffi::TG_IMPORT_HOST_LIMIT;
        assert_eq!(
            tg_import_arrow_batch(&mut ffi_arr, &ffi_sch, &opts, &mut arrow_g),
            TgStatus::BudgetExceeded
        );
        assert!(ffi_arr.is_released());
        assert!(arrow_g.is_null());
        let (mut ffi_arr, ffi_sch) = to_ffi(&struct_data).unwrap();
        opts.flags = 0;
        assert_eq!(
            tg_import_arrow_batch(&mut ffi_arr, &ffi_sch, &opts, &mut arrow_g),
            TgStatus::Ok
        );
        assert!(ffi_arr.is_released());
        let (mut an, mut ae) = (0_usize, 0_usize);
        assert_eq!(
            tg_graph_stats(arrow_g, &mut an, &mut ae, ptr::null_mut(), ptr::null_mut()),
            TgStatus::Ok
        );
        assert_eq!(an, 3);
        assert_eq!(ae, 3);
        tg_graph_free(arrow_g);

        // 3. Mixed-precision `f16` Cosine KNN (`tg_build_cosine_knn_f16`):
        let vec_data: [f32; 12] = [
            1.0, 0.0, 0.0, 0.95, 0.05, 0.0, 0.0, 1.0, 0.0, 0.0, 0.95, 0.05,
        ];
        let mut vs: *mut TgVectorSet = ptr::null_mut();
        assert_eq!(
            tg_load_vectors(vec_data.as_ptr(), vec_data.len(), 3, &mut vs),
            TgStatus::Ok
        );
        let mut f16_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_build_cosine_knn_f16(vs, &TgBuildOptions::new(1, 0.5), TgEngine::Cpu, &mut f16_g),
            TgStatus::Ok
        );
        let mut has_pair = false;
        assert_eq!(
            tg_graph_has_edge(f16_g, 0, 1, &mut has_pair, ptr::null_mut()),
            TgStatus::Ok
        );
        assert!(has_pair);
        let mut lx = FFI_ArrowArray::empty();
        let mut lx_schema = FFI_ArrowSchema::empty();
        let mut ly = FFI_ArrowArray::empty();
        let mut ly_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_layout_forceatlas2(
                f16_g,
                20,
                ptr::null(),
                0,
                &mut lx,
                &mut lx_schema,
                &mut ly,
                &mut ly_schema
            ),
            TgStatus::Ok
        );
        let ly = Float32Array::from(from_ffi(ly, &ly_schema).unwrap());
        let lx = Float32Array::from(from_ffi(lx, &lx_schema).unwrap());
        assert_eq!(lx.len(), 4);
        assert_eq!(ly.len(), 4);
        drop(lx);
        drop(ly);

        let html_file = std::env::temp_dir().join("tg_ffi_viz_smoke.html");
        let html_c = CString::new(html_file.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(
            tg_export_html(
                f16_g,
                html_c.as_ptr(),
                100,
                400,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0
            ),
            TgStatus::Ok
        );
        assert!(std::fs::metadata(&html_file).unwrap().len() > 2_000);
        let _ = std::fs::remove_file(&html_file);
        tg_graph_free(f16_g);
        tg_vectors_free(vs);
    }
}

#[test]
fn ffi_programmable_kernel_propagate_and_implicit_graph_smoke() {
    unsafe {
        // 1. Null-pointer safety check on `tg_build_edges_json`:
        assert_eq!(
            tg_build_edges_json(
                ptr::null(),
                ptr::null(),
                TgEngine::Cpu,
                ptr::null(),
                ptr::null(),
                ptr::null_mut()
            ),
            TgStatus::InvalidArgument
        );

        // 2. JSON Kernel IR `tg_build_edges_json`, `tg_graph_map_edges_kernel_json`, and `tg_graph_propagate_json`:
        let nodes_json = CString::new(
            r#"{"num_nodes":4,"f32_cols":[["score",[1.0,2.0,3.0,4.0]]],"i64_cols":[["grp",[1,1,2,2]]]}"#,
        )
        .unwrap();
        let spec_json = CString::new(
            r#"{
                "blocking":{"kind":"bucket_by","col":"grp"},
                "where_expr":null,
                "ir_version": 1,
                "weight_expr":{"op":"binary","func":"add","lhs":{"op":"node_attr","side":"u","col":"score"},"rhs":{"op":"node_attr","side":"v","col":"score"}},
                "edge_attrs":[],
                "direction":"forward",
                "top_k":2,
                "threshold_tau":0.0,
                "tile_nodes":64
            }"#,
        )
        .unwrap();
        let mut kg: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_build_edges_json(
                nodes_json.as_ptr(),
                spec_json.as_ptr(),
                TgEngine::Cpu,
                ptr::null(),
                ptr::null(),
                &mut kg
            ),
            TgStatus::Ok
        );
        let mut failed = kg;
        let work = CString::new("orphan-work").unwrap();
        assert_eq!(
            tg_build_edges_json(
                nodes_json.as_ptr(),
                spec_json.as_ptr(),
                TgEngine::Cpu,
                ptr::null(),
                work.as_ptr(),
                &mut failed
            ),
            TgStatus::InvalidArgument
        );
        assert!(failed.is_null());
        let map_spec = CString::new(
            r#"{
                "blocking":{"kind":"all_pairs"},
                "where_expr":null,
                "ir_version": 1,
                "weight_expr":{"op":"binary","func":"mul","lhs":{"op":"edge_weight"},"rhs":{"op":"const","val":0.5}},
                "edge_attrs":[],
                "direction":"forward",
                "top_k":2,
                "threshold_tau":0.0,
                "tile_nodes":64
            }"#,
        )
        .unwrap();
        let mut mg: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_graph_map_edges_kernel_json(kg, ptr::null(), map_spec.as_ptr(), &mut mg),
            TgStatus::Ok
        );

        let prop_spec = CString::new(
            r#"{
                "channels":1,
                "init_state":[1.0,0.0,1.0,0.0],
                "direction":"out_to_in",
                "active_expr":null,
                "ir_version": 1,
                "message_expr":{"op":"binary","func":"mul","lhs":{"op":"current_state","side":"u"},"rhs":{"op":"edge_weight"}},
                "reduce_op":"max",
                "update_expr":{"op":"binary","func":"max","lhs":{"op":"init_state_v"},"rhs":{"op":"agg"}},
                "max_iters":4,
                "tol_l1":1e-6
            }"#,
        )
        .unwrap();
        let mut prop_buf = FFI_ArrowArray::empty();
        let mut prop_buf_schema = FFI_ArrowSchema::empty();
        let mut out_ch = 0_usize;
        let mut out_it = 0_u32;
        let mut out_res = 0.0_f32;
        assert_eq!(
            tg_graph_propagate_json(
                mg,
                prop_spec.as_ptr(),
                TgEngine::Cpu,
                &mut prop_buf,
                &mut prop_buf_schema,
                &mut out_ch,
                &mut out_it,
                &mut out_res
            ),
            TgStatus::Ok
        );
        let prop_buf = Float32Array::from(from_ffi(prop_buf, &prop_buf_schema).unwrap());
        assert_eq!(prop_buf.len(), 4);
        assert_eq!(out_ch, 1);
        assert!(out_it >= 1);
        drop(prop_buf);
        tg_graph_free(mg);
        tg_graph_free(kg);

        // 4. Zero-Edge `TgImplicitGraph` lifecycle:
        let factors: [f32; 8] = [0.8, 0.2, 0.7, 0.3, 0.2, 0.8, 0.1, 0.9];
        let mut ig: *mut TgImplicitGraph = ptr::null_mut();
        assert_eq!(
            tg_implicit_graph_create(
                4,
                2,
                factors.as_ptr(),
                factors.len(),
                ptr::null(),
                0,
                ptr::null(),
                &mut ig
            ),
            TgStatus::Ok
        );
        let mut ig_pr = FFI_ArrowArray::empty();
        let mut ig_pr_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_implicit_graph_pagerank(
                ig,
                ptr::null(),
                0,
                0.85,
                30,
                1e-6,
                &mut ig_pr,
                &mut ig_pr_schema
            ),
            TgStatus::Ok
        );
        let ig_pr = Float32Array::from(from_ffi(ig_pr, &ig_pr_schema).unwrap());
        assert_eq!(ig_pr.len(), 4);
        drop(ig_pr);

        let mut h = FFI_ArrowArray::empty();
        let mut hs = FFI_ArrowSchema::empty();
        let mut a = FFI_ArrowArray::empty();
        let mut aschema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_implicit_graph_hits(ig, 30, 1e-6, &mut h, &mut hs, &mut a, &mut aschema),
            TgStatus::Ok
        );
        let hubs = Float32Array::from(from_ffi(h, &hs).unwrap());
        assert_eq!(hubs.len(), 4);
        drop(hubs);
        assert_eq!(Float32Array::from(from_ffi(a, &aschema).unwrap()).len(), 4);

        let mut mat_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_implicit_graph_materialize_topk(ig, 2, 0.0, &mut mat_g),
            TgStatus::Ok
        );
        let (mut mn, mut me) = (0_usize, 0_usize);
        let mut is_dir = true;
        assert_eq!(
            tg_graph_stats(mat_g, &mut mn, &mut me, &mut is_dir, ptr::null_mut()),
            TgStatus::Ok
        );
        assert_eq!(mn, 4);
        assert!(!is_dir);
        assert_eq!(me, 10); // 5 symmetrized undirected pairs = 10 stored symmetric CSR entries
        tg_graph_free(mat_g);
        tg_implicit_graph_free(ig);

        // 5. Streaming `tg_graph_compact_to_ipc` + PostgreSQL C99 ABI contract:
        let base_s: [u32; 2] = [0, 1];
        let base_d: [u32; 2] = [1, 2];
        let mut dg: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_edges(
                3,
                base_s.as_ptr(),
                base_d.as_ptr(),
                ptr::null(),
                2,
                true,
                &mut dg
            ),
            TgStatus::Ok
        );
        let add_s: [u32; 1] = [2];
        let add_d: [u32; 1] = [3];
        assert_eq!(
            tg_graph_add_edges(dg, add_s.as_ptr(), add_d.as_ptr(), ptr::null(), 1),
            TgStatus::Ok
        );
        let seed: [u32; 1] = [1];
        let mut sub_dg: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_graph_subgraph(dg, seed.as_ptr(), 1, 2, &mut sub_dg),
            TgStatus::Ok
        );
        let mut pend_after_sub = 0_usize;
        assert_eq!(
            tg_graph_pending_delta_edges(dg, &mut pend_after_sub),
            TgStatus::Ok
        );
        assert_eq!(pend_after_sub, 1);
        tg_graph_free(sub_dg);

        let ipc_tmp = std::env::temp_dir().join("tg_ffi_compact_ipc_smoke");
        let ipc_c = CString::new(ipc_tmp.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(tg_graph_compact_to_ipc(dg, ipc_c.as_ptr()), TgStatus::Ok);
        let mut mmap_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_ipc(ipc_c.as_ptr(), ptr::null(), &mut mmap_g),
            TgStatus::Ok
        );
        let (mut rn, mut re) = (0_usize, 0_usize);
        assert_eq!(
            tg_graph_stats(mmap_g, &mut rn, &mut re, ptr::null_mut(), ptr::null_mut()),
            TgStatus::Ok
        );
        assert_eq!((rn, re), (4, 3));
        tg_graph_free(mmap_g);
        tg_graph_free(dg);
        let _ = std::fs::remove_file(ipc_tmp.with_extension("indptr.arrow"));
        let _ = std::fs::remove_file(ipc_tmp.with_extension("edges.arrow"));

        // Empty query -> InvalidArgument across both feature builds:
        let dsn_c = CString::new("host=127.0.0.1 user=tg").unwrap();
        let empty_q = CString::new(" ; ").unwrap();
        let mut pg_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_pg(dsn_c.as_ptr(), empty_q.as_ptr(), true, &mut pg_g),
            TgStatus::InvalidArgument
        );
        // SQL injection target table -> InvalidArgument:
        let bad_tbl = CString::new("edges; DROP TABLE x").unwrap();
        let mut dummy_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_edges(
                2,
                base_s.as_ptr(),
                base_d.as_ptr(),
                ptr::null(),
                1,
                true,
                &mut dummy_g
            ),
            TgStatus::Ok
        );
        assert_eq!(
            tg_export_pg(dummy_g, dsn_c.as_ptr(), bad_tbl.as_ptr(), ptr::null_mut()),
            TgStatus::InvalidArgument
        );
        tg_graph_free(dummy_g);

        // 6. Portable RoaringBitmap C99 ABI (`tg_encode_roaring`, `tg_decode_roaring`, `tg_graph_*_roaring`)
        //    & `tg_meta_*` redb embedded store contract:
        let r_src: [u32; 4] = [0, 1, 2, 1];
        let r_dst: [u32; 4] = [1, 2, 0, 3];
        let mut rg: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_edges(
                4,
                r_src.as_ptr(),
                r_dst.as_ptr(),
                ptr::null(),
                4,
                false,
                &mut rg
            ),
            TgStatus::Ok
        );
        let allow: [u32; 3] = [0, 1, 2];
        let mut mask_buf = TgByteBuffer {
            data: ptr::null_mut(),
            len: 0,
            cap: 0,
        };
        assert_eq!(
            tg_encode_roaring(allow.as_ptr(), allow.len(), &mut mask_buf),
            TgStatus::Ok
        );
        assert!(mask_buf.len > 0);

        let mut decoded_buf = FFI_ArrowArray::empty();
        let mut decoded_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_decode_roaring(
                mask_buf.data,
                mask_buf.len,
                &mut decoded_buf,
                &mut decoded_buf_schema
            ),
            TgStatus::Ok
        );
        let decoded_buf = UInt32Array::from(from_ffi(decoded_buf, &decoded_buf_schema).unwrap());
        assert_eq!(decoded_buf.values().as_ref(), &allow);
        drop(decoded_buf);

        let mut sub_rg: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_graph_filter_nodes_roaring(rg, mask_buf.data, mask_buf.len, &mut sub_rg),
            TgStatus::Ok
        );
        let (mut sn, mut se) = (0_usize, 0_usize);
        assert_eq!(
            tg_graph_stats(sub_rg, &mut sn, &mut se, ptr::null_mut(), ptr::null_mut()),
            TgStatus::Ok
        );
        assert_eq!((sn, se), (3, 6));
        tg_graph_free(sub_rg);

        let s_one: [u32; 1] = [1];
        let mut khop_rg: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_graph_subgraph_roaring(
                rg,
                s_one.as_ptr(),
                1,
                2,
                mask_buf.data,
                mask_buf.len,
                &mut khop_rg
            ),
            TgStatus::Ok
        );
        assert_eq!(
            tg_graph_stats(khop_rg, &mut sn, &mut se, ptr::null_mut(), ptr::null_mut()),
            TgStatus::Ok
        );
        assert_eq!(sn, 3);
        tg_graph_free(khop_rg);

        let mut bfs_buf = FFI_ArrowArray::empty();
        let mut bfs_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_bfs_roaring(
                rg,
                0,
                mask_buf.data,
                mask_buf.len,
                &mut bfs_buf,
                &mut bfs_buf_schema
            ),
            TgStatus::Ok
        );
        let bfs_buf = UInt32Array::from(from_ffi(bfs_buf, &bfs_buf_schema).unwrap());
        assert_eq!(bfs_buf.values().as_ref()[3], u32::MAX);
        drop(bfs_buf);

        let mut pr_rbuf = FFI_ArrowArray::empty();
        let mut pr_rbuf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_pagerank_roaring(
                rg,
                0.85,
                40,
                1e-6,
                mask_buf.data,
                mask_buf.len,
                &mut pr_rbuf,
                &mut pr_rbuf_schema
            ),
            TgStatus::Ok
        );
        let pr_rbuf = Float32Array::from(from_ffi(pr_rbuf, &pr_rbuf_schema).unwrap());
        assert_eq!(pr_rbuf.value(3), 0.0);
        drop(pr_rbuf);

        let mut ppr_rbuf = FFI_ArrowArray::empty();
        let mut ppr_rbuf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_ppr_roaring(
                rg,
                s_one.as_ptr(),
                1,
                0.85,
                40,
                1e-6,
                mask_buf.data,
                mask_buf.len,
                &mut ppr_rbuf,
                &mut ppr_rbuf_schema
            ),
            TgStatus::Ok
        );
        let ppr_rbuf = Float32Array::from(from_ffi(ppr_rbuf, &ppr_rbuf_schema).unwrap());
        assert_eq!(ppr_rbuf.value(3), 0.0);
        drop(ppr_rbuf);

        let mut l_rbuf = FFI_ArrowArray::empty();
        let mut l_rbuf_schema = FFI_ArrowSchema::empty();
        let mut num_comm = 0_usize;
        let mut mod_q = 0.0_f64;
        assert_eq!(
            tg_graph_leiden_roaring(
                rg,
                1.0,
                mask_buf.data,
                mask_buf.len,
                &mut l_rbuf,
                &mut l_rbuf_schema,
                &mut num_comm,
                &mut mod_q
            ),
            TgStatus::Ok
        );
        let l_rbuf = UInt32Array::from(from_ffi(l_rbuf, &l_rbuf_schema).unwrap());
        assert_eq!(l_rbuf.values().as_ref()[3], u32::MAX);
        drop(l_rbuf);
        tg_byte_buffer_free(mask_buf);

        let meta_file = std::env::temp_dir().join("tg_ffi_meta_smoke.redb");
        let meta_c = CString::new(meta_file.to_string_lossy().as_bytes()).unwrap();
        let mut store: *mut TgMetaStore = ptr::null_mut();
        let st_open = tg_meta_store_open(meta_c.as_ptr(), &mut store);
        if tg_has_redb_backend() {
            assert_eq!(st_open, TgStatus::Ok);
            let k0 = CString::new("user:alice").unwrap();
            let k1 = CString::new("user:bob").unwrap();
            let keys = [k0.as_ptr(), k1.as_ptr()];
            let mut id_buf = FFI_ArrowArray::empty();
            let mut id_buf_schema = FFI_ArrowSchema::empty();
            assert_eq!(
                tg_meta_intern_nodes(store, keys.as_ptr(), 2, &mut id_buf, &mut id_buf_schema),
                TgStatus::Ok
            );
            let id_buf = UInt32Array::from(from_ffi(id_buf, &id_buf_schema).unwrap());
            assert_eq!(id_buf.values().as_ref(), &[0, 1]);
            drop(id_buf);

            let space_c = CString::new("tenant1:space_a").unwrap();
            let mut sp_id_buf = FFI_ArrowArray::empty();
            let mut sp_id_buf_schema = FFI_ArrowSchema::empty();
            assert_eq!(
                tg_meta_intern_space_nodes(
                    store,
                    space_c.as_ptr(),
                    keys.as_ptr(),
                    2,
                    &mut sp_id_buf,
                    &mut sp_id_buf_schema
                ),
                TgStatus::Ok
            );
            let sp_id_buf = UInt32Array::from(from_ffi(sp_id_buf, &sp_id_buf_schema).unwrap());
            assert_eq!(sp_id_buf.values().as_ref(), &[0, 1]);
            drop(sp_id_buf);

            let query_ids: [u32; 3] = [1, 99, 0];
            let mut out_keys: *mut *mut std::os::raw::c_char = ptr::null_mut();
            let mut out_count = 0_usize;
            assert_eq!(
                tg_meta_resolve_space_nodes(
                    store,
                    space_c.as_ptr(),
                    query_ids.as_ptr(),
                    query_ids.len(),
                    &mut out_keys,
                    &mut out_count
                ),
                TgStatus::Ok
            );
            assert_eq!(out_count, 3);
            let k_slice = std::slice::from_raw_parts(out_keys, out_count);
            assert_eq!(CStr::from_ptr(k_slice[0]).to_string_lossy(), "user:bob");
            assert_eq!(CStr::from_ptr(k_slice[1]).to_string_lossy(), "");
            assert_eq!(CStr::from_ptr(k_slice[2]).to_string_lossy(), "user:alice");
            tg_node_names_free(out_keys, out_count);

            tg_meta_store_free(store);
        } else {
            assert_eq!(st_open, TgStatus::BackendUnavailable);
        }
        let _ = std::fs::remove_file(&meta_file);
        tg_graph_free(rg);

        // 7. v0.5.0 C99 ABI: typed provenance edges, node types, ContextSubgraph, CausalSubgraph & object_store flag:
        let _has_os = tg_has_object_store_backend();
        let ts_src: [u32; 2] = [0, 1];
        let ts_dst: [u32; 2] = [1, 2];
        let ts_w: [f32; 2] = [1.5, 2.0];
        let ts_et: [u16; 2] = [1, 2];
        let ts_seq: [i64; 2] = [101, 102];
        let ts_nt: [u16; 3] = [1, 2, 3];
        let mut tg_typed: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_typed_edges(
                3,
                ts_src.as_ptr(),
                ts_dst.as_ptr(),
                ts_w.as_ptr(),
                ts_et.as_ptr(),
                ts_seq.as_ptr(),
                2,
                ts_nt.as_ptr(),
                3,
                true,
                &mut tg_typed
            ),
            TgStatus::Ok
        );
        let add_ts_src: [u32; 1] = [2];
        let add_ts_dst: [u32; 1] = [0];
        let add_ts_w: [f32; 1] = [1.0];
        let add_ts_et: [u16; 1] = [3];
        let add_ts_seq: [i64; 1] = [103];
        assert_eq!(
            tg_graph_add_typed_edges(
                tg_typed,
                add_ts_src.as_ptr(),
                add_ts_dst.as_ptr(),
                add_ts_w.as_ptr(),
                add_ts_et.as_ptr(),
                add_ts_seq.as_ptr(),
                1
            ),
            TgStatus::Ok
        );
        let upd_nid: [u32; 1] = [2];
        let upd_nt: [u16; 1] = [5];
        assert_eq!(
            tg_graph_set_node_types(tg_typed, upd_nid.as_ptr(), upd_nt.as_ptr(), 1),
            TgStatus::Ok
        );
        let ctx_json_opts =
            CString::new(r#"{"anchors":[[0,1.0]],"max_nodes":8,"max_edges":8}"#).unwrap();
        let mut out_ctx_json: *mut std::os::raw::c_char = ptr::null_mut();
        let mut out_ctx_sub: *mut TgGraph = ptr::null_mut();
        for (key, typo) in [("engine", false), ("engnie", true)] {
            let bad = CString::new(format!(r#"{{"anchors":[[0,1.0]],"{key}":"gpu"}}"#)).unwrap();
            let status = tg_graph_context_subgraph_json(
                tg_typed,
                bad.as_ptr(),
                &mut out_ctx_json,
                &mut out_ctx_sub,
            );
            if typo {
                assert_eq!(status, TgStatus::InvalidArgument);
            } else {
                assert!(matches!(
                    status,
                    TgStatus::BackendUnavailable | TgStatus::BackendUnsupported
                ));
            }
            assert!(out_ctx_json.is_null() && out_ctx_sub.is_null());
        }
        assert_eq!(
            tg_graph_context_subgraph_json(
                tg_typed,
                ctx_json_opts.as_ptr(),
                &mut out_ctx_json,
                &mut out_ctx_sub
            ),
            TgStatus::Ok
        );
        assert!(!out_ctx_json.is_null() && !out_ctx_sub.is_null());
        let ctx_str = std::ffi::CStr::from_ptr(out_ctx_json).to_string_lossy();
        assert!(ctx_str.contains("\"edge_seq_id\":101"));
        tg_string_free(out_ctx_json);
        tg_graph_free(out_ctx_sub);
        tg_graph_free(tg_typed);

        let c_ts: [i64; 2] = [100, 250];
        let mut tg_temp: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_import_temporal_edges(
                3,
                ts_src.as_ptr(),
                ts_dst.as_ptr(),
                ts_w.as_ptr(),
                c_ts.as_ptr(),
                2,
                true,
                &mut tg_temp
            ),
            TgStatus::Ok
        );
        let causal_opts =
            CString::new(r#"{"seeds":[[0,null]],"order":"strictly_increasing"}"#).unwrap();
        let mut out_causal_json: *mut std::os::raw::c_char = ptr::null_mut();
        let mut out_causal_sub: *mut TgGraph = ptr::null_mut();
        for (key, typo) in [("engine", false), ("engnie", true)] {
            let bad =
                CString::new(format!(r#"{{"seeds":[[0,null]],"{key}":"distributed"}}"#)).unwrap();
            let status = tg_graph_causal_subgraph_json(
                tg_temp,
                bad.as_ptr(),
                &mut out_causal_json,
                &mut out_causal_sub,
            );
            if typo {
                assert_eq!(status, TgStatus::InvalidArgument);
            } else {
                assert!(matches!(
                    status,
                    TgStatus::BackendUnavailable | TgStatus::BackendUnsupported
                ));
            }
            assert!(out_causal_json.is_null() && out_causal_sub.is_null());
        }
        assert_eq!(
            tg_graph_causal_subgraph_json(
                tg_temp,
                causal_opts.as_ptr(),
                &mut out_causal_json,
                &mut out_causal_sub
            ),
            TgStatus::Ok
        );
        assert!(!out_causal_json.is_null() && !out_causal_sub.is_null());
        let causal_str = std::ffi::CStr::from_ptr(out_causal_json).to_string_lossy();
        assert!(causal_str.contains("\"node_id\":2"));
        tg_string_free(out_causal_json);
        let mut replay: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tg_graph_causal_subgraph_json(
                out_causal_sub,
                causal_opts.as_ptr(),
                ptr::null_mut(),
                &mut replay
            ),
            TgStatus::Ok
        );
        assert!(!replay.is_null());
        tg_graph_free(replay);
        tg_graph_free(out_causal_sub);
        tg_graph_free(tg_temp);

        // 13. Smoke-check all 9 new combinatorial / flow / path / matching C99 ABI operators:
        let adv_src: [u32; 5] = [0, 1, 2, 0, 1];
        let adv_dst: [u32; 5] = [1, 2, 3, 2, 3];
        let adv_w: [f32; 5] = [1.0, 2.0, 1.5, 2.5, 3.0];
        let mut adv_g: *mut TgGraph = ptr::null_mut();
        assert_eq!(
            tidegraph_ffi::tg_import_edges(
                4,
                adv_src.as_ptr(),
                adv_dst.as_ptr(),
                adv_w.as_ptr(),
                5,
                false,
                &mut adv_g
            ),
            TgStatus::Ok
        );

        let mut bf_neg = true;
        let mut bf_d = FFI_ArrowArray::empty();
        let mut bf_d_schema = FFI_ArrowSchema::empty();
        let mut bf_p = FFI_ArrowArray::empty();
        let mut bf_p_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_bellman_ford(
                adv_g,
                0,
                TgEngine::Cpu,
                &mut bf_neg,
                &mut bf_d,
                &mut bf_d_schema,
                &mut bf_p,
                &mut bf_p_schema
            ),
            TgStatus::Ok
        );
        let bf_p = UInt32Array::from(from_ffi(bf_p, &bf_p_schema).unwrap());
        let bf_d = Float32Array::from(from_ffi(bf_d, &bf_d_schema).unwrap());
        assert!(!bf_neg && bf_d.len() == 4 && bf_p.len() == 4);
        drop(bf_d);
        drop(bf_p);

        let mut ksp_d = FFI_ArrowArray::empty();
        let mut ksp_d_schema = FFI_ArrowSchema::empty();
        let mut ksp_off = FFI_ArrowArray::empty();
        let mut ksp_off_schema = FFI_ArrowSchema::empty();
        let mut ksp_n = FFI_ArrowArray::empty();
        let mut ksp_n_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_k_shortest_paths(
                adv_g,
                0,
                3,
                3,
                TgEngine::Cpu,
                &mut ksp_d,
                &mut ksp_d_schema,
                &mut ksp_off,
                &mut ksp_off_schema,
                &mut ksp_n,
                &mut ksp_n_schema
            ),
            TgStatus::Ok
        );
        let ksp_n = UInt32Array::from(from_ffi(ksp_n, &ksp_n_schema).unwrap());
        let ksp_off = UInt32Array::from(from_ffi(ksp_off, &ksp_off_schema).unwrap());
        let ksp_d = Float32Array::from(from_ffi(ksp_d, &ksp_d_schema).unwrap());
        assert!(ksp_d.len() >= 2 && ksp_off.len() == ksp_d.len() + 1);
        drop(ksp_d);
        drop(ksp_off);
        drop(ksp_n);

        let mut has_cyc = false;
        let mut cyc_buf = FFI_ArrowArray::empty();
        let mut cyc_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_find_cycle(
                adv_g,
                false,
                0,
                TgEngine::Cpu,
                &mut has_cyc,
                &mut cyc_buf,
                &mut cyc_buf_schema
            ),
            TgStatus::Ok
        );
        let cyc_buf = UInt32Array::from(from_ffi(cyc_buf, &cyc_buf_schema).unwrap());
        assert!(has_cyc && cyc_buf.len() >= 3);
        drop(cyc_buf);

        let mut flow_val = 0.0_f64;
        let mut cut_buf = FFI_ArrowArray::empty();
        let mut cut_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_max_flow(
                adv_g,
                0,
                3,
                TgEngine::Cpu,
                &mut flow_val,
                &mut cut_buf,
                &mut cut_buf_schema
            ),
            TgStatus::Ok
        );
        let cut_buf = UInt8Array::from(from_ffi(cut_buf, &cut_buf_schema).unwrap());
        assert!((flow_val - 3.5).abs() < 1e-4 && cut_buf.len() == 4);
        drop(cut_buf);

        let mut max_tr = 0_u32;
        let mut kt_s = FFI_ArrowArray::empty();
        let mut kt_s_schema = FFI_ArrowSchema::empty();
        let mut kt_d = FFI_ArrowArray::empty();
        let mut kt_d_schema = FFI_ArrowSchema::empty();
        let mut kt_t = FFI_ArrowArray::empty();
        let mut kt_t_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_k_truss(
                adv_g,
                TgEngine::Cpu,
                &mut max_tr,
                &mut kt_s,
                &mut kt_s_schema,
                &mut kt_d,
                &mut kt_d_schema,
                &mut kt_t,
                &mut kt_t_schema
            ),
            TgStatus::Ok
        );
        let kt_t = UInt32Array::from(from_ffi(kt_t, &kt_t_schema).unwrap());
        let kt_d = UInt32Array::from(from_ffi(kt_d, &kt_d_schema).unwrap());
        let kt_s = UInt32Array::from(from_ffi(kt_s, &kt_s_schema).unwrap());
        assert_eq!(max_tr, 3);
        drop(kt_s);
        drop(kt_d);
        drop(kt_t);

        let mut num_col = 0_u32;
        let mut col_buf = FFI_ArrowArray::empty();
        let mut col_buf_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_greedy_coloring(
                adv_g,
                TgEngine::Cpu,
                &mut num_col,
                &mut col_buf,
                &mut col_buf_schema
            ),
            TgStatus::Ok
        );
        let col_buf = UInt32Array::from(from_ffi(col_buf, &col_buf_schema).unwrap());
        assert_eq!(num_col, 3);
        drop(col_buf);

        let lp_s: [u32; 1] = [0];
        let lp_d: [u32; 1] = [3];
        let mut lp_out = FFI_ArrowArray::empty();
        let mut lp_out_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_link_prediction(
                adv_g,
                lp_s.as_ptr(),
                lp_d.as_ptr(),
                1,
                TgLinkPredictionMetric::CommonNeighbors,
                TgEngine::Cpu,
                &mut lp_out,
                &mut lp_out_schema
            ),
            TgStatus::Ok
        );
        let lp_out = Float32Array::from(from_ffi(lp_out, &lp_out_schema).unwrap());
        assert_eq!(lp_out.len(), 1);
        assert!((lp_out.value(0) - 2.0).abs() < 1e-5);
        drop(lp_out);

        let mut mwm_w = 0.0_f64;
        let mut mwm_s = FFI_ArrowArray::empty();
        let mut mwm_s_schema = FFI_ArrowSchema::empty();
        let mut mwm_d = FFI_ArrowArray::empty();
        let mut mwm_d_schema = FFI_ArrowSchema::empty();
        let mut mwm_wt = FFI_ArrowArray::empty();
        let mut mwm_wt_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_max_weight_matching(
                adv_g,
                true,
                TgEngine::Cpu,
                &mut mwm_w,
                &mut mwm_s,
                &mut mwm_s_schema,
                &mut mwm_d,
                &mut mwm_d_schema,
                &mut mwm_wt,
                &mut mwm_wt_schema
            ),
            TgStatus::Ok
        );
        let mwm_wt = Float32Array::from(from_ffi(mwm_wt, &mwm_wt_schema).unwrap());
        let mwm_d = UInt32Array::from(from_ffi(mwm_d, &mwm_d_schema).unwrap());
        let mwm_s = UInt32Array::from(from_ffi(mwm_s, &mwm_s_schema).unwrap());
        assert_eq!(mwm_s.len(), 2);
        assert!((mwm_w - 5.5).abs() < 1e-4);
        drop(mwm_s);
        drop(mwm_d);
        drop(mwm_wt);

        let st_terms: [u32; 3] = [0, 2, 3];
        let mut st_s = FFI_ArrowArray::empty();
        let mut st_s_schema = FFI_ArrowSchema::empty();
        let mut st_d = FFI_ArrowArray::empty();
        let mut st_d_schema = FFI_ArrowSchema::empty();
        let mut st_w = FFI_ArrowArray::empty();
        let mut st_w_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            tg_graph_steiner_tree(
                adv_g,
                st_terms.as_ptr(),
                3,
                TgEngine::Cpu,
                &mut st_s,
                &mut st_s_schema,
                &mut st_d,
                &mut st_d_schema,
                &mut st_w,
                &mut st_w_schema
            ),
            TgStatus::Ok
        );
        let st_w = Float32Array::from(from_ffi(st_w, &st_w_schema).unwrap());
        let st_d = UInt32Array::from(from_ffi(st_d, &st_d_schema).unwrap());
        let st_s = UInt32Array::from(from_ffi(st_s, &st_s_schema).unwrap());
        assert_eq!(st_s.len(), 2);
        drop(st_s);
        drop(st_d);
        drop(st_w);
        tg_graph_free(adv_g);
    }
}

#[test]
fn malformed_csr_and_oversized_borrowed_columns_clear_outputs() {
    let indptr = [0_i64, 2, 1];
    let id = 1_u32;
    let weight = 1_f32;
    let mut out = ptr::dangling_mut::<TgGraph>();
    unsafe {
        assert_eq!(
            tidegraph_ffi::tg_import_csr(2, indptr.as_ptr(), 3, &id, &weight, 1, &mut out),
            TgStatus::InvalidArgument
        );
        assert!(out.is_null());
        out = ptr::dangling_mut();
        assert_eq!(
            tg_import_edges(2, &id, &id, &weight, usize::MAX, false, &mut out),
            TgStatus::InvalidArgument
        );
        assert!(out.is_null());
    }
}
