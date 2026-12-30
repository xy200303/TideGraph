//! Zero-`ctx` C99 handle lifecycle, null-pointer guards, CSV/lazy scans, and malformed CSR checks.
#![allow(unused_imports)]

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
            TgStatus::Ok,
            "{}",
            CStr::from_ptr(tg_last_error_message()).to_string_lossy()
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
