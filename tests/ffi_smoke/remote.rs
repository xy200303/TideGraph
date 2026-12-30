//! Streaming IPC compaction, PostgreSQL injection/empty-query guards, and `redb` `TgMetaStore`.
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
fn ffi_ipc_compaction_postgres_meta_space_and_remote_guards_smoke() {
    unsafe {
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
        assert_eq!(
            tg_graph_compact_to_ipc(dg, ipc_c.as_ptr()),
            TgStatus::Ok,
            "{}",
            CStr::from_ptr(tg_last_error_message()).to_string_lossy()
        );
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
        let _has_os = tg_has_object_store_backend();
    }
}
