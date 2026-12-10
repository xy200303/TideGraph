//! C-ABI (`tidegraph.h`) boundary smoke tests: lifecycle safety, null-pointer rejection,
//! zero-copy raw CSR views, and Arrow C Data Interface zero-copy handoff.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::ffi::CStr;
use std::ptr;

use arrow::array::{Float32Array, Int64Array, UInt32Array};
use arrow::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use tidegraph::{
    tg_bipartite_dimensions, tg_bipartite_free, tg_build_jaccard_graph, tg_compute_implicit_ppr,
    tg_compute_leiden, tg_compute_pagerank, tg_context_free, tg_context_new,
    tg_encode_bipartite_csr, tg_f32_buffer_free, tg_last_error_message, tg_sim_graph_as_raw_csr,
    tg_sim_graph_export_arrow_csr, tg_sim_graph_free, tg_u32_buffer_free, TgBipartite, TgContext,
    TgDevice, TgF32Buffer, TgSimGraph, TgSimilarityMode, TgStatus, TgU32Buffer,
};

#[test]
fn ffi_lifecycle_arrow_cdata_zero_copy_and_null_guards() {
    unsafe {
        // 1. Null-pointer guard returns InvalidArgument cleanly without panicking across FFI.
        let bad_st = tg_context_new(TgDevice::Auto, 1000, 0, ptr::null(), ptr::null_mut());
        assert_eq!(bad_st, TgStatus::InvalidArgument);
        let err_msg = CStr::from_ptr(tg_last_error_message()).to_string_lossy();
        assert!(err_msg.contains("out_ctx"));

        // 2. Construct valid context.
        let mut ctx: *mut TgContext = ptr::null_mut();
        assert_eq!(
            tg_context_new(
                TgDevice::CpuSimd,
                64,
                100 * 1024 * 1024,
                ptr::null(),
                &mut ctx
            ),
            TgStatus::Ok
        );
        assert!(!ctx.is_null());

        // 3. Encode 4 patent nodes with shared rare targets + shared hub target (ID 99).
        let indptr: [i64; 5] = [0, 3, 6, 9, 12];
        let indices: [u32; 12] = [
            10, 20, 99, // node 0 (cluster A)
            10, 20, 99, // node 1 (cluster A)
            30, 40, 99, // node 2 (cluster B)
            30, 40, 99, // node 3 (cluster B)
        ];
        let mut bi: *mut TgBipartite = ptr::null_mut();
        assert_eq!(
            tg_encode_bipartite_csr(
                ctx,
                4,
                indptr.as_ptr(),
                indptr.len(),
                indices.as_ptr(),
                indices.len(),
                true,
                &mut bi,
            ),
            TgStatus::Ok
        );

        let (mut n_nodes, mut n_ents) = (0_usize, 0_usize);
        assert_eq!(
            tg_bipartite_dimensions(bi, &mut n_nodes, &mut n_ents),
            TgStatus::Ok
        );
        assert_eq!(n_nodes, 4);
        assert_eq!(n_ents, 5);

        // 4. Build Exact Jaccard Top-K similarity graph.
        let mut graph: *mut TgSimGraph = ptr::null_mut();
        assert_eq!(
            tg_build_jaccard_graph(
                ctx,
                bi,
                2,
                0.5,
                TgSimilarityMode::Exact,
                ptr::null(),
                &mut graph,
            ),
            TgStatus::Ok
        );

        // 5. Borrow zero-copy raw CSR pointers.
        let (mut gn, mut ge) = (0_usize, 0_usize);
        let mut ip_ptr: *const i64 = ptr::null();
        let mut id_ptr: *const u32 = ptr::null();
        let mut wt_ptr: *const f32 = ptr::null();
        assert_eq!(
            tg_sim_graph_as_raw_csr(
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
        assert_eq!(ge, 4); // 0<->1 and 2<->3 pass tau=0.5; cross-cluster sharing only hub 99 is pruned!

        // 6. Export CSR via Arrow C Data Interface (`FFI_ArrowArray` + `FFI_ArrowSchema`) and re-import!
        let mut ip_arr = FFI_ArrowArray::empty();
        let mut ip_sch = FFI_ArrowSchema::empty();
        let mut id_arr = FFI_ArrowArray::empty();
        let mut id_sch = FFI_ArrowSchema::empty();
        let mut wt_arr = FFI_ArrowArray::empty();
        let mut wt_sch = FFI_ArrowSchema::empty();

        assert_eq!(
            tg_sim_graph_export_arrow_csr(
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

        // 7. Run implicit PPR, Leiden, and PageRank over FFI and free owned buffers.
        let seeds: [u32; 1] = [0];
        let mut node_scores = TgF32Buffer {
            data: ptr::null_mut(),
            len: 0,
            cap: 0,
        };
        let mut ent_scores = TgF32Buffer {
            data: ptr::null_mut(),
            len: 0,
            cap: 0,
        };
        assert_eq!(
            tg_compute_implicit_ppr(
                ctx,
                bi,
                seeds.as_ptr(),
                1,
                0.85,
                30,
                1e-6,
                &mut node_scores,
                &mut ent_scores
            ),
            TgStatus::Ok
        );
        assert_eq!(node_scores.len, 4);
        tg_f32_buffer_free(node_scores);
        tg_f32_buffer_free(ent_scores);

        let mut labels = TgU32Buffer {
            data: ptr::null_mut(),
            len: 0,
            cap: 0,
        };
        let mut num_comm = 0_usize;
        let mut modularity = 0.0_f64;
        assert_eq!(
            tg_compute_leiden(ctx, graph, 1.0, &mut labels, &mut num_comm, &mut modularity),
            TgStatus::Ok
        );
        assert_eq!(num_comm, 2);
        tg_u32_buffer_free(labels);

        let mut pr_buf = TgF32Buffer {
            data: ptr::null_mut(),
            len: 0,
            cap: 0,
        };
        assert_eq!(
            tg_compute_pagerank(ctx, graph, 0.85, 30, 1e-6, &mut pr_buf),
            TgStatus::Ok
        );
        assert_eq!(pr_buf.len, 4);
        tg_f32_buffer_free(pr_buf);

        tg_sim_graph_free(graph);
        tg_bipartite_free(bi);
        tg_context_free(ctx);
    }
}
