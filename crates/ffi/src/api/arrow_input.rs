//! Validate options before taking ownership of an Arrow C Data array or C Stream.
//! Only publish a handle after all producer calls succeed.
use crate::*;
use arrow::array::StructArray;
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi};
use arrow::ffi_stream::FFI_ArrowArrayStream;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::ptr;
use tg_core::{ArrowEdgeOpts, Error, RecordBatch};
use tg_runtime::{ExecutionPlanner, GraphSource, LoadMode, PreflightOpts, preflight_import};

#[repr(C)]
pub struct TgArrowEdgeOptions {
    pub version: u32,
    pub struct_size: u32,
    pub flags: u32,
    pub directed: bool,
    pub retain_extra_properties: bool,
    pub src_col: *const c_char,
    pub dst_col: *const c_char,
    pub weight_col: *const c_char,
    pub timestamp_col: *const c_char,
    pub edge_type_col: *const c_char,
    pub edge_seq_id_col: *const c_char,
    pub num_nodes_hint: usize,
    pub chunk_nodes: usize,
    pub cache_dir: *const c_char,
    pub mode: *const c_char,
    pub host_limit_bytes: usize,
    pub scratch_limit_bytes: usize,
}

pub(crate) unsafe fn options(
    raw: *const TgArrowEdgeOptions,
) -> tg_core::Result<(ArrowEdgeOpts, LoadMode, PreflightOpts)> {
    if raw.is_null() {
        return Ok(Default::default());
    }
    let o = unsafe {
        checked_options(
            raw,
            TG_IMPORT_OPTIONS_VERSION,
            TG_IMPORT_HOST_LIMIT | TG_IMPORT_SCRATCH_LIMIT,
        )?
    };
    let mode = parse_optional_string(o.mode, "mode")?
        .as_deref()
        .unwrap_or("auto")
        .parse()?;
    let columns = ArrowEdgeOpts {
        src_col: parse_optional_string(o.src_col, "src_col")?.unwrap_or_else(|| "src".into()),
        dst_col: parse_optional_string(o.dst_col, "dst_col")?.unwrap_or_else(|| "dst".into()),
        weight_col: parse_optional_string(o.weight_col, "weight_col")?,
        timestamp_col: parse_optional_string(o.timestamp_col, "timestamp_col")?,
        edge_type_col: parse_optional_string(o.edge_type_col, "edge_type_col")?,
        edge_seq_id_col: parse_optional_string(o.edge_seq_id_col, "edge_seq_id_col")?,
        directed: o.directed,
        retain_extra_properties: o.retain_extra_properties,
        num_nodes_hint: (o.num_nodes_hint != 0).then_some(o.num_nodes_hint),
        chunk_nodes: if o.chunk_nodes == 0 {
            tg_core::DEFAULT_IPC_CHUNK_NODES
        } else {
            o.chunk_nodes
        },
        cache_dir: parse_optional_string(o.cache_dir, "cache_dir")?.map(Into::into),
        ..Default::default()
    };
    let limits = PreflightOpts {
        host_limit_bytes: (o.flags & TG_IMPORT_HOST_LIMIT != 0).then_some(o.host_limit_bytes),
        scratch_limit_bytes: (o.flags & TG_IMPORT_SCRATCH_LIMIT != 0)
            .then_some(o.scratch_limit_bytes),
        ..Default::default()
    };
    Ok((columns, mode, limits))
}

pub(crate) unsafe fn consume(
    array: *mut FFI_ArrowArray,
    schema: *const FFI_ArrowSchema,
) -> tg_core::Result<RecordBatch> {
    if array.is_null() || schema.is_null() || unsafe { &*array }.is_released() {
        return Err(Error::InvalidArgument(
            "missing or released Arrow graph input".into(),
        ));
    }
    let owned = unsafe { ptr::replace(array, FFI_ArrowArray::empty()) };
    let data = unsafe { from_ffi(owned, &*schema) }?;
    if !matches!(data.data_type(), arrow::datatypes::DataType::Struct(_)) || data.null_count() != 0
    {
        return Err(Error::InvalidArgument(
            "expected an Arrow struct without null records".into(),
        ));
    }
    Ok(RecordBatch::from(&StructArray::from(data)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_arrow_batch(
    batch_array: *mut FFI_ArrowArray,
    batch_schema: *const FFI_ArrowSchema,
    opts: *const TgArrowEdgeOptions,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(Error::InvalidArgument("null out_graph".into()));
        }
        unsafe {
            *out_graph = ptr::null_mut();
        }
        let (opts, mode, limits) = unsafe { options(opts) }?;
        let batches = [unsafe { consume(batch_array, batch_schema) }?];
        let inner = ExecutionPlanner::default().import(
            GraphSource::Arrow {
                batches: &batches,
                opts: &opts,
            },
            mode,
            &limits,
        )?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner }));
        }
        Ok(())
    })
}

// C Stream allows a null error message. Read it before the next producer
// callback invalidates it and always retain the numeric error code.
fn producer_error(stream: &mut FFI_ArrowArrayStream, code: i32) -> Error {
    let detail = stream
        .get_last_error
        .map(|get| unsafe { get(stream) })
        .filter(|p| !p.is_null())
        .map(|p| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        .unwrap_or_default();
    Error::Io(std::io::Error::other(format!(
        "Arrow C Stream error {code} {detail}"
    )))
}

/// Owns the stream and schema. An empty stream still supplies one typed
/// zero-row batch, so the same validation runs on local and remote imports.
pub(crate) struct ArrowPages {
    schema: FFI_ArrowSchema,
    stream: FFI_ArrowArrayStream,
    seen: bool,
    done: bool,
}

impl ArrowPages {
    pub(crate) unsafe fn take(stream: *mut FFI_ArrowArrayStream) -> tg_core::Result<Self> {
        let slot = unsafe { stream.as_mut() }
            .ok_or_else(|| Error::InvalidArgument("null Arrow stream".into()))?;
        let (Some(get_schema), Some(_), Some(_)) = (slot.get_schema, slot.get_next, slot.release)
        else {
            return Err(Error::InvalidArgument(
                "incomplete or released Arrow stream".into(),
            ));
        };
        let mut pages = Self {
            stream: std::mem::replace(slot, FFI_ArrowArrayStream::empty()),
            schema: FFI_ArrowSchema::empty(),
            seen: false,
            done: false,
        };
        let code = unsafe { get_schema(&mut pages.stream, &mut pages.schema) };
        if code != 0 {
            return Err(producer_error(&mut pages.stream, code));
        }
        Ok(pages)
    }

    fn read(&mut self) -> tg_core::Result<Option<RecordBatch>> {
        let get_next = self
            .stream
            .get_next
            .ok_or_else(|| Error::InvalidArgument("missing Arrow get_next".into()))?;
        let mut array = FFI_ArrowArray::empty();
        let code = unsafe { get_next(&mut self.stream, &mut array) };
        if code != 0 {
            return Err(producer_error(&mut self.stream, code));
        }
        if array.is_released() {
            self.done = true;
            return if self.seen {
                Ok(None)
            } else {
                let schema = std::sync::Arc::new((&self.schema).try_into()?);
                Ok(Some(RecordBatch::new_empty(schema)))
            };
        }
        self.seen = true;
        unsafe { consume(&mut array, &self.schema) }.map(Some)
    }
}

impl Iterator for ArrowPages {
    type Item = tg_core::Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let next = self.read();
        if next.is_err() {
            self.done = true;
        }
        next.transpose()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_arrow_stream(
    stream: *mut FFI_ArrowArrayStream,
    opts: *const TgArrowEdgeOptions,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(Error::InvalidArgument("null out_graph".into()));
        }
        unsafe { *out_graph = ptr::null_mut() };
        let (opts, mode, limits) = unsafe { options(opts) }?;
        let pages = unsafe { ArrowPages::take(stream) }?;
        let mut input = ExecutionPlanner::default().arrow_stream(opts, mode, limits, usize::MAX);
        for page in pages {
            input = input.push(page?)?;
        }
        let inner = input.finish()?.into_graph();
        unsafe { *out_graph = Box::into_raw(Box::new(TgGraph { inner })) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_preflight_arrow_json(
    batch_array: *mut FFI_ArrowArray,
    batch_schema: *const FFI_ArrowSchema,
    opts: *const TgArrowEdgeOptions,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| unsafe {
        inspect_arrow(
            batch_array,
            batch_schema,
            opts,
            ptr::null(),
            ptr::null(),
            out_json,
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_preflight_arrow_for_json(
    batch_array: *mut FFI_ArrowArray,
    batch_schema: *const FFI_ArrowSchema,
    opts: *const TgArrowEdgeOptions,
    target_op: *const c_char,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| unsafe {
        inspect_arrow(
            batch_array,
            batch_schema,
            opts,
            target_op,
            algorithm,
            out_json,
        )
    })
}

unsafe fn inspect_arrow(
    batch_array: *mut FFI_ArrowArray,
    batch_schema: *const FFI_ArrowSchema,
    opts: *const TgArrowEdgeOptions,
    target_op: *const c_char,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> Result<(), Error> {
    if out_json.is_null() {
        return Err(Error::InvalidArgument("null out_json".into()));
    }
    unsafe {
        *out_json = ptr::null_mut();
    }
    let target_op = unsafe { crate::options::preflight_target(target_op, algorithm) }?;
    let (opts, _, limits) = unsafe { options(opts) }?;
    let batches = [unsafe { consume(batch_array, batch_schema) }?];
    let report = preflight_import(
        GraphSource::Arrow {
            batches: &batches,
            opts: &opts,
        },
        &PreflightOpts {
            target_op,
            ..limits
        },
    )?;
    let raw = alloc_c_string(report.to_json()?)?;
    unsafe {
        *out_json = raw;
    }
    Ok(())
}
