//! Fixed-membership SBM input and result projection. Only the execution
//! metadata is serialized. All numerical output is held by Arrow owners.
use crate::{
    TgEngine, TgGraph, TgStatus, alloc_c_string, columns::IntoColumn, cstr_to_str, ffi_guard,
    resolve_c_engine,
};
use arrow::{
    array::{Array, StructArray, UInt32Array},
    datatypes::DataType,
    ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi},
};
use std::{ffi::c_char, ptr};
use tg_core::Error;
use tg_runtime::SbmFitOptions;

#[cfg(test)]
mod tests;

/// # Safety
/// The caller supplies a live graph, a valid Arrow C input, a terminated
/// method string and distinct empty output slots. Only execution is optional.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_sbm_fit(
    graph: *const TgGraph,
    labels: *mut FFI_ArrowArray,
    labels_schema: *const FFI_ArrowSchema,
    group_count: u32,
    method: *const c_char,
    engine: TgEngine,
    out_group_sizes: *mut FFI_ArrowArray,
    out_group_sizes_schema: *mut FFI_ArrowSchema,
    out_pairs: *mut FFI_ArrowArray,
    out_pairs_schema: *mut FFI_ArrowSchema,
    out_possible_dyads: *mut u64,
    out_observed_edges: *mut u64,
    out_execution_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || labels.is_null()
            || labels_schema.is_null()
            || method.is_null()
            || out_group_sizes.is_null()
            || out_group_sizes_schema.is_null()
            || out_pairs.is_null()
            || out_pairs_schema.is_null()
            || out_possible_dyads.is_null()
            || out_observed_edges.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_sbm_fit".into(),
            ));
        }
        let graph = unsafe { &(*graph).inner };
        let owned = unsafe { ptr::replace(labels, FFI_ArrowArray::empty()) };
        let schema = unsafe { &*labels_schema };
        if owned.is_released()
            || owned.len() != graph.num_nodes()
            || owned.offset() != 0
            || owned.null_count() != 0
            || owned.num_buffers() != 2
            || DataType::try_from(schema)? != DataType::UInt32
        {
            return Err(Error::InvalidArgument(
                "SBM needs one non-null Arrow UInt32 per node at offset zero".into(),
            ));
        }
        let input = UInt32Array::from(unsafe { from_ffi(owned, schema) }?);
        let mut opts = SbmFitOptions::new(unsafe { cstr_to_str(method, "method") }?.parse()?);
        if engine != TgEngine::Default {
            opts.engine = Some(resolve_c_engine(engine)?);
        }
        let groups = graph.sbm_groups(input.values(), group_count as usize)?;
        let fit = graph.sbm_fit(&groups, opts)?;
        let budget = graph.resource_budget();
        let mut sizes = budget.allocate_output::<u64>(fit.group_sizes.len())?;
        sizes.copy_from_slice(&fit.group_sizes);
        let sizes = sizes.into_column()?;
        let (pairs, schema) =
            to_ffi(&StructArray::from(fit.pair_batch(0..fit.pairs.len())?).into_data())?;
        // Do not publish a partial answer if any allocation or conversion fails.
        if !out_execution_json.is_null() {
            let json = alloc_c_string(serde_json::to_string(&fit.execution)?)?;
            unsafe { out_execution_json.write(json) };
        }
        unsafe {
            sizes.publish(out_group_sizes, out_group_sizes_schema);
            out_pairs.write(pairs);
            out_pairs_schema.write(schema);
            out_possible_dyads.write(fit.possible_dyads);
            out_observed_edges.write(fit.observed_edges);
        }
        Ok(())
    })
}
