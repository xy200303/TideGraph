//! C string, string-array, and byte-buffer allocation and `tg_*_free` release helpers.

use std::ffi::CString;
use std::os::raw::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::{ptr, slice};
use tg_core::Error;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TgByteBuffer {
    pub data: *mut u8,
    pub len: usize,
    pub cap: usize,
}

pub(crate) fn alloc_c_string(text: String) -> Result<*mut c_char, Error> {
    let clean = text.replace('\0', " ");
    CString::new(clean)
        .map(CString::into_raw)
        .map_err(|e| Error::Internal(format!("NUL byte in FFI string: {}", e)))
}

/// Set the process-wide default engine by registered plugin name (e.g. `"cpu"`, `"gpu"`,
/// `"cuda"`, `"wgpu"`, `"distributed"`, `"graphscope"`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_string_free(s: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !s.is_null() {
            unsafe {
                drop(CString::from_raw(s));
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_node_names_free(names: *mut *mut c_char, count: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if names.is_null() || count == 0 {
            return;
        }
        let slice = unsafe { slice::from_raw_parts_mut(names, count) };
        for pointer in slice.iter_mut() {
            if !pointer.is_null() {
                drop(unsafe { CString::from_raw(*pointer) });
            }
        }
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(names, count)) });
    }));
}

pub(crate) fn vec_u8_into_buf(mut v: Vec<u8>) -> TgByteBuffer {
    let buf = TgByteBuffer {
        data: v.as_mut_ptr(),
        len: v.len(),
        cap: v.capacity(),
    };
    std::mem::forget(v);
    buf
}

/// Free a [`TgByteBuffer`] returned by TideGraph FFI calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_byte_buffer_free(buf: TgByteBuffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buf.data.is_null() && buf.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(buf.data, buf.len, buf.cap));
            }
        }
    }));
}
