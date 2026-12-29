//! Panic boundary (`ffi_guard`) isolating every `extern "C"` entry point.

use crate::error::{TgStatus, map_err_to_status, mark_call_ok, set_last_error};
use std::panic::{AssertUnwindSafe, catch_unwind};
use tg_core::Error;

pub(crate) fn ffi_guard<F>(f: F) -> TgStatus
where
    F: FnOnce() -> Result<(), Error>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            mark_call_ok();
            TgStatus::Ok
        }
        Ok(Err(e)) => map_err_to_status(e),
        Err(_) => {
            set_last_error("caught unexpected panic across C-ABI boundary");
            TgStatus::PanicCaught
        }
    }
}
