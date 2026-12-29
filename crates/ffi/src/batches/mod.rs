//! Ordered numeric batch delivery and cooperative cancellation tokens (`TgCancellation`).

mod cursor;
#[cfg(test)]
mod tests;

use crate::{TgStatus, ffi_guard};
use cursor::invalid;
use std::{
    ffi::c_char,
    panic::{AssertUnwindSafe, catch_unwind},
};
use tg_core::CancellationToken;

pub use cursor::{
    TgBatchCursor, tg_batch_free, tg_batch_next, tg_batch_report_json, tg_graph_bfs,
    tg_graph_bfs_open, tg_graph_explain_bfs_batches_json, tg_graph_explain_pagerank_batches_json,
    tg_graph_explain_wcc_batches_json, tg_graph_pagerank_open, tg_graph_wcc_open,
};

pub const TG_BATCH_OPTIONS_VERSION: u32 = 1;
pub const TG_BATCH_HOST_LIMIT: u32 = 1;
pub const TG_BATCH_SCRATCH_LIMIT: u32 = 2;
pub const TG_BATCH_CACHE_LIMIT: u32 = 4;

#[repr(C)]
pub struct TgBatchOptions {
    pub version: u32,
    pub struct_size: u32,
    pub flags: u32,
    pub host_limit_bytes: usize,
    pub scratch_limit_bytes: usize,
    pub chunk_cache_limit_bytes: usize,
    pub scratch_dir: *const c_char,
    pub cancellation: *const TgCancellation,
}

pub struct TgCancellation(pub(crate) CancellationToken);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_cancellation_new(out: *mut *mut TgCancellation) -> TgStatus {
    ffi_guard(|| {
        if out.is_null() {
            return Err(invalid("null cancellation output"));
        }
        let token = Box::new(TgCancellation(CancellationToken::default()));
        unsafe { out.write(Box::into_raw(token)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_cancel(token: *const TgCancellation) -> TgStatus {
    ffi_guard(|| {
        let token = unsafe { token.as_ref() }.ok_or_else(|| invalid("null cancellation token"))?;
        token.0.cancel();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_cancellation_free(token: *mut TgCancellation) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !token.is_null() {
            unsafe { drop(Box::from_raw(token)) };
        }
    }));
}
