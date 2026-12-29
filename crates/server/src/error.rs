//! Unified `tg_core::Error` -> `tonic::Status` mapping shared by Flight and gRPC services.
#![allow(clippy::result_large_err)]

use tg_core::Error;
use tonic::Status;

pub(crate) fn tg_err_to_status(err: Error) -> Status {
    match err {
        Error::Cancelled => Status::cancelled(err.to_string()),
        Error::InvalidArgument(msg) => Status::invalid_argument(msg),
        Error::BudgetExceeded { .. } => Status::resource_exhausted(err.to_string()),
        Error::VersionUnavailable { .. } => Status::failed_precondition(err.to_string()),
        Error::BackendNotAvailable { .. } => Status::unavailable(err.to_string()),
        Error::BackendUnsupported { .. } => Status::failed_precondition(err.to_string()),
        Error::Runtime(msg) if msg.contains("stale watermark") => Status::failed_precondition(msg),
        other => Status::internal(other.to_string()),
    }
}
