//! Ordered numeric batch delivery. A live Arrow array owns a reference to the cursor.
//! Arc::get_mut prevents a writable page from being reused before release.
use super::{
    TgEngine, TgGraph, TgStatus, alloc_c_string, columns::IntoColumn, ffi_guard,
    parse_optional_path, resolve_c_engine,
};
use arrow::{
    array::{Array, Float32Array, UInt32Array},
    buffer::{Buffer, ScalarBuffer},
    ffi::{FFI_ArrowArray, FFI_ArrowSchema, to_ffi},
};
use std::{
    ffi::c_char,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr::{self, NonNull},
    sync::Arc,
};
use tg_core::{CancellationToken, Error};
use tg_runtime::{BatchOptions, BfsCursor, PageRankCursor, PageRankParams};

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

pub struct TgCancellation(pub(super) CancellationToken);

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

enum Stream {
    Distances(BfsCursor),
    Components(tg_runtime::wcc::Cursor),
    Scores(PageRankCursor),
}

pub struct TgBatchCursor {
    cursor: Arc<Stream>,
    failed: bool,
}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

unsafe fn options(engine: TgEngine, raw: *const TgBatchOptions) -> Result<BatchOptions, Error> {
    let engine = match engine {
        TgEngine::Default => None,
        other => Some(resolve_c_engine(other)?),
    };
    if raw.is_null() {
        return Ok(BatchOptions {
            engine,
            ..Default::default()
        });
    }
    let opts = unsafe {
        super::checked_options(
            raw,
            TG_BATCH_OPTIONS_VERSION,
            TG_BATCH_HOST_LIMIT | TG_BATCH_SCRATCH_LIMIT | TG_BATCH_CACHE_LIMIT,
        )?
    };
    Ok(BatchOptions {
        engine,
        host_limit_bytes: (opts.flags & TG_BATCH_HOST_LIMIT != 0).then_some(opts.host_limit_bytes),
        scratch_limit_bytes: (opts.flags & TG_BATCH_SCRATCH_LIMIT != 0)
            .then_some(opts.scratch_limit_bytes),
        chunk_cache_limit_bytes: (opts.flags & TG_BATCH_CACHE_LIMIT != 0)
            .then_some(opts.chunk_cache_limit_bytes),
        cancellation: unsafe { opts.cancellation.as_ref() }
            .map(|token| token.0.clone())
            .unwrap_or_default(),
        scratch_dir: parse_optional_path(opts.scratch_dir, "scratch_dir")?,
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_explain_bfs_batches_json(
    graph: *const TgGraph,
    source: u32,
    engine: TgEngine,
    opts: *const TgBatchOptions,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(invalid("null BFS plan output"));
        }
        unsafe { out_json.write(ptr::null_mut()) };
        let graph = unsafe { graph.as_ref() }.ok_or_else(|| invalid("null graph"))?;
        let plan = graph
            .inner
            .explain_bfs_batches(source, unsafe { options(engine, opts)? })?;
        let json = alloc_c_string(plan.to_json()?)?;
        unsafe { out_json.write(json) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_bfs_open(
    graph: *const TgGraph,
    source: u32,
    engine: TgEngine,
    opts: *const TgBatchOptions,
    out_cursor: *mut *mut TgBatchCursor,
) -> TgStatus {
    ffi_guard(|| {
        if out_cursor.is_null() {
            return Err(invalid("null batch cursor output"));
        }
        unsafe { out_cursor.write(ptr::null_mut()) };
        let graph = unsafe { graph.as_ref() }.ok_or_else(|| invalid("null graph"))?;
        let cursor = graph
            .inner
            .bfs_cursor(source, unsafe { options(engine, opts)? })?;
        let owner = Box::new(TgBatchCursor {
            cursor: Arc::new(Stream::Distances(cursor)),
            failed: false,
        });
        unsafe { out_cursor.write(Box::into_raw(owner)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_explain_wcc_batches_json(
    graph: *const TgGraph,
    engine: TgEngine,
    opts: *const TgBatchOptions,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(invalid("null WCC plan output"));
        }
        unsafe { out_json.write(ptr::null_mut()) };
        let graph = unsafe { graph.as_ref() }.ok_or_else(|| invalid("null graph"))?;
        let plan = graph
            .inner
            .explain_wcc_batches(unsafe { options(engine, opts)? })?;
        let json = alloc_c_string(plan.to_json()?)?;
        unsafe { out_json.write(json) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_wcc_open(
    graph: *const TgGraph,
    engine: TgEngine,
    opts: *const TgBatchOptions,
    out_cursor: *mut *mut TgBatchCursor,
) -> TgStatus {
    ffi_guard(|| {
        if out_cursor.is_null() {
            return Err(invalid("null batch cursor output"));
        }
        unsafe { out_cursor.write(ptr::null_mut()) };
        let graph = unsafe { graph.as_ref() }.ok_or_else(|| invalid("null graph"))?;
        let cursor = graph.inner.wcc_cursor(unsafe { options(engine, opts)? })?;
        let owner = Box::new(TgBatchCursor {
            cursor: Arc::new(Stream::Components(cursor)),
            failed: false,
        });
        unsafe { out_cursor.write(Box::into_raw(owner)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_explain_pagerank_batches_json(
    graph: *const TgGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    engine: TgEngine,
    opts: *const TgBatchOptions,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(invalid("null PageRank plan output"));
        }
        unsafe { out_json.write(ptr::null_mut()) };
        let graph = unsafe { graph.as_ref() }.ok_or_else(|| invalid("null graph"))?;
        let plan = graph.inner.explain_pagerank_batches(
            PageRankParams {
                alpha,
                max_iters,
                tol_l1,
            },
            unsafe { options(engine, opts)? },
        )?;
        let json = alloc_c_string(plan.to_json()?)?;
        unsafe { out_json.write(json) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_pagerank_open(
    graph: *const TgGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    engine: TgEngine,
    opts: *const TgBatchOptions,
    out_cursor: *mut *mut TgBatchCursor,
) -> TgStatus {
    ffi_guard(|| {
        if out_cursor.is_null() {
            return Err(invalid("null PageRank cursor output"));
        }
        unsafe { out_cursor.write(ptr::null_mut()) };
        let graph = unsafe { graph.as_ref() }.ok_or_else(|| invalid("null graph"))?;
        let cursor = graph.inner.pagerank_cursor(
            PageRankParams {
                alpha,
                max_iters,
                tol_l1,
            },
            unsafe { options(engine, opts)? },
        )?;
        let owner = Box::new(TgBatchCursor {
            cursor: Arc::new(Stream::Scores(cursor)),
            failed: false,
        });
        unsafe { out_cursor.write(Box::into_raw(owner)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_batch_next(
    handle: *mut TgBatchCursor,
    out_first_node: *mut usize,
    out_array: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if out_first_node.is_null() || out_array.is_null() || out_schema.is_null() {
            return Err(invalid("null batch output"));
        }
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null batch cursor"))?;
        if handle.failed {
            return Err(invalid("batch stream failed, close the cursor"));
        }
        let cursor = Arc::get_mut(&mut handle.cursor).ok_or_else(|| {
            invalid("release the previous batch array before requesting the next batch")
        })?;
        // A read or export failure is terminal. Never skip a failed page on retry.
        handle.failed = true;
        let next = match cursor {
            Stream::Distances(c) => c
                .next_batch()?
                .map(|(first, v)| (first, NonNull::from(v).cast::<u8>(), v.len(), false)),
            Stream::Components(c) => c
                .next_batch()?
                .map(|(first, v)| (first, NonNull::from(v).cast::<u8>(), v.len(), false)),
            Stream::Scores(c) => c
                .next_batch()?
                .map(|(first, v)| (first, NonNull::from(v).cast::<u8>(), v.len(), true)),
        };
        let (first, array, schema) = if let Some((first, ptr, len, scores)) = next {
            // SAFETY: both types have 4-byte elements. The typed slice above
            // supplies the correct alignment and length. Arrow retains the
            // sole workspace owner until every exported reference is dropped.
            let buffer =
                unsafe { Buffer::from_custom_allocation(ptr, len * 4, handle.cursor.clone()) };
            let data = if scores {
                Float32Array::new(ScalarBuffer::new(buffer, 0, len), None).into_data()
            } else {
                UInt32Array::new(ScalarBuffer::new(buffer, 0, len), None).into_data()
            };
            let (array, schema) = to_ffi(&data)?;
            (first, array, schema)
        } else {
            (0, FFI_ArrowArray::empty(), FFI_ArrowSchema::empty())
        };
        // Publish all outputs together. Caller provides fresh or released slots.
        unsafe {
            out_first_node.write(first);
            out_array.write(array);
            out_schema.write(schema);
        }
        handle.failed = false;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_batch_report_json(
    handle: *const TgBatchCursor,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(invalid("null batch report output"));
        }
        unsafe { out_json.write(ptr::null_mut()) };
        let handle = unsafe { handle.as_ref() }.ok_or_else(|| invalid("null batch cursor"))?;
        if handle.failed {
            return Err(invalid("failed batch stream has no final report"));
        }
        let report = alloc_c_string(match handle.cursor.as_ref() {
            Stream::Distances(c) => c.report()?.to_json()?,
            Stream::Components(c) => c.report()?.to_json()?,
            Stream::Scores(c) => c.report()?.to_json()?,
        })?;
        unsafe { out_json.write(report) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_batch_free(handle: *mut TgBatchCursor) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            unsafe { drop(Box::from_raw(handle)) };
        }
    }));
}

/// Compute full BFS hop distances from `source`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_bfs(
    graph: *const TgGraph,
    source: u32,
    engine: TgEngine,
    out_hops: *mut FFI_ArrowArray,
    out_hops_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_hops.is_null() || out_hops_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_bfs".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let hops = g.bfs_on(source, resolve_c_engine(engine)?)?;
        let hops_column = hops.into_column()?;
        unsafe {
            hops_column.publish(out_hops, out_hops_schema);
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests;
