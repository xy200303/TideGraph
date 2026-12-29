//! `TgStatus` codes and thread-local / process-fallback FFI error diagnostics.
#![allow(unused_imports)]

use std::cell::RefCell;
use std::ffi::CString;
use std::os::raw::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use tg_core::Error;

static FFI_CALL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static LAST_FFI_ERROR: Mutex<(u64, String)> = Mutex::new((0, String::new()));

struct TlsFfiError {
    err_seq: u64,
    ok_seq: u64,
    buf: Vec<u8>,
}

std::thread_local! {
    static TLS_FFI_ERROR: std::cell::RefCell<TlsFfiError> = const {
        std::cell::RefCell::new(TlsFfiError {
            err_seq: 0,
            ok_seq: 0,
            buf: Vec::new(),
        })
    };
}

pub(crate) fn set_last_error(msg: impl Into<String>) {
    let clean: String = msg.into().chars().filter(|&c| c != '\0').collect();
    let seq = FFI_CALL_SEQ.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    TLS_FFI_ERROR.with(|cell| {
        let mut tls = cell.borrow_mut();
        tls.err_seq = seq;
        tls.buf.clear();
        tls.buf.extend_from_slice(clean.as_bytes());
        tls.buf.push(0);
    });
    if let Ok(mut slot) = LAST_FFI_ERROR.lock() {
        *slot = (seq, clean);
    }
}

pub(crate) fn mark_call_ok() {
    let seq = FFI_CALL_SEQ.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    TLS_FFI_ERROR.with(|cell| {
        let mut tls = cell.borrow_mut();
        tls.ok_seq = seq;
        tls.buf.clear();
    });
}

/// C-ABI return status codes (`TgStatus`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgStatus {
    /// Operation succeeded.
    Ok = 0,
    /// Null pointer, out-of-range index, or invalid configuration value.
    InvalidArgument = 1,
    /// Disk, CSV, Parquet, or Arrow IPC `mmap` I/O failure.
    IoError = 2,
    /// Explicitly requested GPU or C plugin is not compiled in or physically absent.
    BackendUnavailable = 3,
    /// Distributed Arrow Flight transport or internal runtime error.
    RuntimeError = 4,
    /// Explicitly requested backend does not support the target algorithm (zero silent fallback).
    BackendUnsupported = 5,
    /// The caller cancelled the operation.
    Cancelled = 6,
    /// The operation exceeds a resource budget (host, device or scratch).
    BudgetExceeded = 7,
    /// Unexpected Rust panic intercepted safely at FFI boundary.
    PanicCaught = 99,
}

pub(crate) fn map_err_to_status(err: Error) -> TgStatus {
    set_last_error(err.to_string());
    match err {
        Error::Cancelled => TgStatus::Cancelled,
        Error::InvalidArgument(_) | Error::VersionUnavailable { .. } => TgStatus::InvalidArgument,
        Error::Io(_) | Error::Csv(_) | Error::Arrow(_) | Error::Parquet(_) => TgStatus::IoError,
        Error::BackendNotAvailable { .. } => TgStatus::BackendUnavailable,
        Error::BackendUnsupported { .. } => TgStatus::BackendUnsupported,
        Error::BudgetExceeded { .. } => TgStatus::BudgetExceeded,
        Error::Json(_) | Error::Runtime(_) | Error::Internal(_) => TgStatus::RuntimeError,
    }
}

static EMPTY: &[u8] = b"\0";

/// Return the message for the most recent failed call, as a NUL-terminated UTF-8 string.
///
/// The returned pointer lives in the calling thread's TLS buffer (never null, immune to concurrent
/// reallocation on other threads) and falls back to the latest global error when a Go goroutine
/// migrates OS threads between the failing `cgo` call and `tg_last_error_message()`.
#[unsafe(no_mangle)]
pub extern "C" fn tg_last_error_message() -> *const c_char {
    catch_unwind(|| {
        TLS_FFI_ERROR.with(|cell| {
            let mut tls = cell.borrow_mut();
            if tls.err_seq > tls.ok_seq && !tls.buf.is_empty() {
                return tls.buf.as_ptr().cast::<c_char>();
            }
            if let Ok(global) = LAST_FFI_ERROR.lock()
                && global.0 > tls.ok_seq
                && !global.1.is_empty()
            {
                tls.buf.clear();
                tls.buf.extend_from_slice(global.1.as_bytes());
                tls.buf.push(0);
                return tls.buf.as_ptr().cast::<c_char>();
            }
            EMPTY.as_ptr().cast::<c_char>()
        })
    })
    .unwrap_or_else(|_| EMPTY.as_ptr().cast())
}
