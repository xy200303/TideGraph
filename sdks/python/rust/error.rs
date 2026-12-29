//! Python exception hierarchy and GIL-releasing worker helper (`on_thread`).

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use tidegraph::{self as tg, Error};

create_exception!(_native, TideGraphError, PyException);
create_exception!(_native, InvalidArgumentError, TideGraphError);
create_exception!(_native, IoError, TideGraphError);
create_exception!(_native, BackendUnavailableError, TideGraphError);
create_exception!(_native, BackendUnsupportedError, TideGraphError);
create_exception!(_native, TideGraphRuntimeError, TideGraphError);
create_exception!(_native, BudgetExceededError, TideGraphRuntimeError);

pub(crate) fn to_py_err(err: Error) -> PyErr {
    let message = err.to_string();
    match err {
        Error::Cancelled => pyo3::exceptions::PyInterruptedError::new_err(message),
        Error::VersionUnavailable { .. } => pyo3::exceptions::PyLookupError::new_err(message),
        Error::InvalidArgument(_) => InvalidArgumentError::new_err(message),
        Error::Io(_) | Error::Csv(_) | Error::Arrow(_) | Error::Parquet(_) => {
            IoError::new_err(message)
        }
        Error::BackendNotAvailable { .. } => BackendUnavailableError::new_err(message),
        Error::BackendUnsupported { .. } => BackendUnsupportedError::new_err(message),
        Error::BudgetExceeded {
            worker,
            resource,
            requested_bytes,
            available_bytes,
        } => {
            let (kind, id) = match resource {
                tg::Resource::Host => ("host", None),
                tg::Resource::Device(id) => ("device", Some(id)),
                tg::Resource::Scratch(id) => ("scratch", Some(id)),
                tg::Resource::Flight => ("flight", None),
            };
            // Preserve the native reservation failure without parsing display text.
            let error = BudgetExceededError::new_err(message);
            let details = Python::with_gil(|py| {
                let value = error.value(py);
                value.setattr("worker", worker)?;
                value.setattr("resource", kind)?;
                value.setattr("resource_id", id)?;
                value.setattr("requested_bytes", requested_bytes)?;
                value.setattr("available_bytes", available_bytes)
            });
            match details {
                Ok(()) => error,
                Err(err) => err,
            }
        }
        Error::Json(_) | Error::Runtime(_) | Error::Internal(_) => {
            TideGraphRuntimeError::new_err(message)
        }
    }
}

/// Run `f` on the calling thread with the GIL released.
///
/// Every native call that can take longer than a few microseconds goes through here, so other
/// Python threads keep running and `Ctrl-C` reaches the interpreter.
pub(crate) fn on_thread<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> tg::Result<T> + Send,
{
    py.allow_threads(f).map_err(to_py_err)
}
