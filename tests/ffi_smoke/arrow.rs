//! Arrow C Data Interface zero-copy batch imports, temporal deltas, f16 KNN, and Roaring codecs.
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
            tidegraph_ffi::tg_preflight_arrow_for_json(
                &mut ffi_arr,
                &ffi_sch,
                &opts,
                c"wcc_batches".as_ptr(),
                c"kruskal".as_ptr(),
                &mut report
            ),
            TgStatus::InvalidArgument
        );
        assert!(report.is_null());
        assert!(!ffi_arr.is_released());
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
fn ffi_roaring_bitmap_and_arrow_decode_smoke() {
    unsafe {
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

        tg_graph_free(rg);
    }
}
