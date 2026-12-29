//! Zero-copy borrowed CSR pointer access and Arrow C Data Interface CSR export.

use crate::error::TgStatus;
use crate::guard::ffi_guard;
use crate::handles::TgGraph;
use arrow::array::Array;
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, to_ffi};
use tg_core::Error;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_as_raw_csr(
    graph: *const TgGraph,
    out_num_nodes: *mut usize,
    out_num_edges: *mut usize,
    out_indptr: *mut *const i64,
    out_indices: *mut *const u32,
    out_weights: *mut *const f32,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_num_nodes.is_null()
            || out_num_edges.is_null()
            || out_indptr.is_null()
            || out_indices.is_null()
            || out_weights.is_null()
        {
            return Err(Error::InvalidArgument("null output pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let csr = g.as_csr()?;
        unsafe {
            *out_num_nodes = csr.num_nodes;
            *out_num_edges = csr.num_edges();
            *out_indptr = csr.indptr.as_ptr();
            *out_indices = csr.indices.as_ptr();
            *out_weights = csr.weights.as_ptr();
        }
        Ok(())
    })
}

/// Export CSR arrays (`indptr`, `indices`, `weights`) via the Apache Arrow C Data Interface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_export_arrow_csr(
    graph: *const TgGraph,
    out_indptr_array: *mut FFI_ArrowArray,
    out_indptr_schema: *mut FFI_ArrowSchema,
    out_indices_array: *mut FFI_ArrowArray,
    out_indices_schema: *mut FFI_ArrowSchema,
    out_weights_array: *mut FFI_ArrowArray,
    out_weights_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_indptr_array.is_null()
            || out_indptr_schema.is_null()
            || out_indices_array.is_null()
            || out_indices_schema.is_null()
            || out_weights_array.is_null()
            || out_weights_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null Arrow C Data Interface pointer".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let view = g.as_arrow_csr()?;

        let (ip_arr, ip_sch) = to_ffi(&view.indptr.into_data())?;
        let (id_arr, id_sch) = to_ffi(&view.indices.into_data())?;
        let (wt_arr, wt_sch) = to_ffi(&view.weights.into_data())?;

        unsafe {
            *out_indptr_array = ip_arr;
            *out_indptr_schema = ip_sch;
            *out_indices_array = id_arr;
            *out_indices_schema = id_sch;
            *out_weights_array = wt_arr;
            *out_weights_schema = wt_sch;
        }
        Ok(())
    })
}
