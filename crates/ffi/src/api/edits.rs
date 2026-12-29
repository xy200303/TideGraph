//! Disk graph mutation. Arrow ownership ends once the engine seals the
//! batch. The graph handle must be exclusively borrowed throughout each call.
use crate::{TgCancellation, TgGraph, TgStatus, arrow_input, cstr_to_str, ffi_guard};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use std::{ffi::c_char, path::Path};
use tg_core::Error;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_remove_edges_by_id(
    graph: *mut TgGraph,
    batch_array: *mut FFI_ArrowArray,
    batch_schema: *const FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        let graph =
            unsafe { graph.as_mut() }.ok_or_else(|| Error::InvalidArgument("null graph".into()))?;
        let batch = unsafe { arrow_input::consume(batch_array, batch_schema) }?;
        graph.inner.remove_edges_by_id_batch(&batch)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_compact_disk(
    graph: *mut TgGraph,
    ipc_path: *const c_char,
    cancellation: *const TgCancellation,
) -> TgStatus {
    ffi_guard(|| {
        let graph =
            unsafe { graph.as_mut() }.ok_or_else(|| Error::InvalidArgument("null graph".into()))?;
        let path = Path::new(unsafe { cstr_to_str(ipc_path, "ipc_path")? });
        let token = unsafe { cancellation.as_ref() }
            .map(|c| c.0.clone())
            .unwrap_or_default();
        graph.inner.compact_disk(path, &token)
    })
}
