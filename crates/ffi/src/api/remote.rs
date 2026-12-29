//! Stable C entry points, even in a build without Flight. No default engine
//! changes, implicit worker registration, mutable snapshot fields or retries.
use crate::*;
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow::ffi_stream::FFI_ArrowArrayStream;
use std::os::raw::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
#[cfg(feature = "flight")]
use std::sync::Mutex;
use tg_core::Error;
#[cfg(feature = "flight")]
use tg_core::RecordBatch;
#[cfg(feature = "flight")]
use tg_distributed::remote::{BlockingSpaceClient, EditSnapshot, ImportOptions};

pub struct TgSpaceClient {
    #[cfg(feature = "flight")]
    inner: Mutex<BlockingSpaceClient>,
}

pub struct TgEditSnapshot {
    #[cfg(feature = "flight")]
    inner: EditSnapshot,
}

#[repr(C)]
#[derive(Default)]
pub struct TgEditInfo {
    pub applied_seq: i64,
    pub num_nodes: usize,
    pub directed: bool,
}

#[repr(C)]
#[derive(Default)]
pub struct TgSpaceReceipt {
    pub applied_seq: i64,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub logical_num_edges: usize,
    pub num_self_loops: usize,
    pub directed: bool,
    pub disk_scanned: bool,
}

#[cfg(not(feature = "flight"))]
fn unavailable() -> Error {
    Error::BackendNotAvailable {
        backend: "flight".into(),
        reason: "build tg-ffi with the flight feature".into(),
    }
}

#[cfg(feature = "flight")]
unsafe fn borrow<'a>(
    ptr: *const TgSpaceClient,
) -> tg_core::Result<std::sync::MutexGuard<'a, BlockingSpaceClient>> {
    let client = unsafe { ptr.as_ref() }
        .ok_or_else(|| Error::InvalidArgument("null space client".into()))?;
    client.inner.try_lock().map_err(|err| match err {
        std::sync::TryLockError::WouldBlock => {
            Error::InvalidArgument("space client already in use".into())
        }
        std::sync::TryLockError::Poisoned(_) => {
            Error::Internal("space client lock poisoned".into())
        }
    })
}

#[cfg(feature = "flight")]
unsafe fn space_id(ptr: *const c_char) -> tg_core::Result<String> {
    let id = unsafe { cstr_to_str(ptr, "space_id") }?;
    tg_distributed::remote::validate_space_id(id)?;
    Ok(id.to_owned())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_space_client_connect(
    address: *const c_char,
    token: *const c_char,
    timeout_ms: u64,
    out_client: *mut *mut TgSpaceClient,
) -> TgStatus {
    ffi_guard(|| {
        if out_client.is_null() {
            return Err(Error::InvalidArgument("null out_client".into()));
        }
        unsafe { *out_client = ptr::null_mut() };
        #[cfg(not(feature = "flight"))]
        {
            let _ = (address, token, timeout_ms);
            Err(unavailable())
        }
        #[cfg(feature = "flight")]
        {
            let address = unsafe { cstr_to_str(address, "address") }?;
            let token = if token.is_null() {
                None
            } else {
                Some(unsafe { cstr_to_str(token, "token") }?)
            };
            let inner = Mutex::new(BlockingSpaceClient::connect(address, token, timeout_ms)?);
            unsafe { *out_client = Box::into_raw(Box::new(TgSpaceClient { inner })) };
            Ok(())
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_space_client_free(client: *mut TgSpaceClient) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !client.is_null() {
            unsafe { drop(Box::from_raw(client)) };
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_space_edit_snapshot(
    client: *const TgSpaceClient,
    name: *const c_char,
    out_snapshot: *mut *mut TgEditSnapshot,
    out_info: *mut TgEditInfo,
) -> TgStatus {
    ffi_guard(|| {
        if !out_snapshot.is_null() {
            unsafe { *out_snapshot = ptr::null_mut() };
        }
        if !out_info.is_null() {
            unsafe { *out_info = TgEditInfo::default() };
        }
        if out_snapshot.is_null() || out_info.is_null() {
            return Err(Error::InvalidArgument("null edit output".into()));
        }
        #[cfg(not(feature = "flight"))]
        {
            let _ = (client, name);
            Err(unavailable())
        }
        #[cfg(feature = "flight")]
        {
            let mut client = unsafe { borrow(client) }?;
            let inner = client.edit_snapshot(&unsafe { space_id(name) }?)?;
            let info = TgEditInfo {
                applied_seq: inner.applied_seq,
                num_nodes: inner.num_nodes,
                directed: inner.directed,
            };
            let snapshot = Box::new(TgEditSnapshot { inner });
            unsafe {
                *out_snapshot = Box::into_raw(snapshot);
                *out_info = info;
            }
            Ok(())
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_edit_snapshot_free(snapshot: *mut TgEditSnapshot) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !snapshot.is_null() {
            unsafe { drop(Box::from_raw(snapshot)) };
        }
    }));
}

// Feature-off builds keep the same exports but never inspect foreign buffers.
#[cfg_attr(not(feature = "flight"), allow(dead_code))]
enum Source {
    Batch(*mut FFI_ArrowArray, *const FFI_ArrowSchema),
    Stream(*mut FFI_ArrowArrayStream, usize),
}

#[cfg_attr(not(feature = "flight"), allow(dead_code))]
enum Target {
    Mount(*const c_char, *const TgArrowEdgeOptions),
    Remove(*const TgEditSnapshot, *const usize),
}

#[cfg(feature = "flight")]
unsafe fn import_options(
    opts: *const TgArrowEdgeOptions,
    seq_id: i64,
) -> tg_core::Result<ImportOptions> {
    let (columns, mode, limits) = unsafe { arrow_input::options(opts) }?;
    if columns.cache_dir.is_some() {
        return Err(Error::InvalidArgument(
            "remote imports cannot set a server cache directory".into(),
        ));
    }
    Ok(ImportOptions {
        mode,
        seq_id,
        directed: columns.directed,
        src_col: columns.src_col,
        dst_col: columns.dst_col,
        weight_col: columns.weight_col,
        timestamp_col: columns.timestamp_col,
        edge_type_col: columns.edge_type_col,
        edge_seq_id_col: columns.edge_seq_id_col,
        num_nodes_hint: columns.num_nodes_hint,
        retain_extra_properties: columns.retain_extra_properties,
        chunk_nodes: Some(columns.chunk_nodes),
        host_limit_bytes: limits.host_limit_bytes,
        scratch_limit_bytes: limits.scratch_limit_bytes,
    })
}

#[cfg(feature = "flight")]
type Pages = Box<dyn Iterator<Item = tg_core::Result<RecordBatch>> + Send>;

#[cfg(feature = "flight")]
impl Source {
    unsafe fn take(self) -> tg_core::Result<(Pages, usize)> {
        match self {
            Self::Stream(ptr, rows) => Ok((
                Box::new(unsafe { arrow_input::ArrowPages::take(ptr) }?),
                rows,
            )),
            Self::Batch(array, schema) => {
                let page = unsafe { arrow_input::consume(array, schema) }?;
                let rows = page.num_rows();
                Ok((Box::new(std::iter::once(Ok(page))), rows))
            }
        }
    }
}

unsafe fn upload(
    client: *const TgSpaceClient,
    source: Source,
    target: Target,
    seq_id: i64,
    output: *mut TgSpaceReceipt,
) -> tg_core::Result<()> {
    if output.is_null() {
        return Err(Error::InvalidArgument("null space receipt".into()));
    }
    unsafe { *output = TgSpaceReceipt::default() };
    #[cfg(not(feature = "flight"))]
    {
        let _ = (client, source, target, seq_id);
        Err(unavailable())
    }
    #[cfg(feature = "flight")]
    {
        // Acquire before invoking any callback, so re-entry fails without
        // borrowing or consuming a second input on the same client.
        let mut client = unsafe { borrow(client) }?;
        let info = match target {
            Target::Mount(name, opts) => {
                let id = unsafe { space_id(name) }?;
                let opts = unsafe { import_options(opts, seq_id) }?;
                let (pages, rows) = unsafe { source.take() }?;
                client.import_arrow(&id, pages, rows, &opts)?
            }
            Target::Remove(parent, limit) => {
                let snapshot = unsafe { parent.as_ref() }
                    .ok_or_else(|| Error::InvalidArgument("null edit snapshot".into()))?;
                let expected = match source {
                    Source::Stream(_, rows) => Some(rows),
                    Source::Batch(_, _) => None,
                };
                snapshot.inner.validate_removal(seq_id, expected)?;
                let limit = unsafe { limit.as_ref() }.copied();
                let (pages, rows) = unsafe { source.take() }?;
                client.remove_edges_by_id(&snapshot.inner, pages, rows, seq_id, limit)?
            }
        };
        unsafe {
            *output = TgSpaceReceipt {
                applied_seq: info.applied_seq,
                num_nodes: info.num_nodes,
                num_edges: info.num_edges,
                logical_num_edges: info.logical_num_edges,
                num_self_loops: info.num_self_loops,
                directed: info.directed,
                disk_scanned: info.disk_scanned,
            }
        };
        Ok(())
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_space_import_arrow_batch(
    client: *const TgSpaceClient,
    name: *const c_char,
    batch: *mut FFI_ArrowArray,
    schema: *const FFI_ArrowSchema,
    seq_id: i64,
    opts: *const TgArrowEdgeOptions,
    out: *mut TgSpaceReceipt,
) -> TgStatus {
    ffi_guard(|| unsafe {
        upload(
            client,
            Source::Batch(batch, schema),
            Target::Mount(name, opts),
            seq_id,
            out,
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_space_import_arrow_stream(
    client: *const TgSpaceClient,
    name: *const c_char,
    stream: *mut FFI_ArrowArrayStream,
    expected_rows: usize,
    seq_id: i64,
    opts: *const TgArrowEdgeOptions,
    out: *mut TgSpaceReceipt,
) -> TgStatus {
    ffi_guard(|| unsafe {
        upload(
            client,
            Source::Stream(stream, expected_rows),
            Target::Mount(name, opts),
            seq_id,
            out,
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_space_remove_edges_by_id(
    client: *const TgSpaceClient,
    parent: *const TgEditSnapshot,
    batch: *mut FFI_ArrowArray,
    schema: *const FFI_ArrowSchema,
    seq_id: i64,
    host_limit_bytes: *const usize,
    out: *mut TgSpaceReceipt,
) -> TgStatus {
    ffi_guard(|| unsafe {
        upload(
            client,
            Source::Batch(batch, schema),
            Target::Remove(parent, host_limit_bytes),
            seq_id,
            out,
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_space_remove_edges_by_id_stream(
    client: *const TgSpaceClient,
    parent: *const TgEditSnapshot,
    stream: *mut FFI_ArrowArrayStream,
    expected_rows: usize,
    seq_id: i64,
    host_limit_bytes: *const usize,
    out: *mut TgSpaceReceipt,
) -> TgStatus {
    ffi_guard(|| unsafe {
        upload(
            client,
            Source::Stream(stream, expected_rows),
            Target::Remove(parent, host_limit_bytes),
            seq_id,
            out,
        )
    })
}
