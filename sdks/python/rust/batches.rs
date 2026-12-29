//! Python owns each delivered list. No Rust page pointer crosses a callback.
use super::{Engine, Error, PathBuf, tg, to_py_err};
use pyo3::prelude::*;

/// One-way signal for cooperative cancellation. Use a fresh token for each job.
#[pyclass(name = "CancellationToken")]
pub(super) struct PyCancellationToken(tg::CancellationToken);

#[pymethods]
impl PyCancellationToken {
    #[new]
    fn new() -> Self {
        Self(tg::CancellationToken::default())
    }

    fn cancel(&self) {
        self.0.cancel();
    }
}

pub(super) fn token(cancellation: Option<&PyCancellationToken>) -> tg::CancellationToken {
    cancellation.map(|t| t.0.clone()).unwrap_or_default()
}

pub(super) fn options(
    engine: Option<&str>,
    host_limit_bytes: Option<usize>,
    scratch_limit_bytes: Option<usize>,
    scratch_dir: Option<PathBuf>,
    chunk_cache_limit_bytes: Option<usize>,
    cancellation: Option<&PyCancellationToken>,
) -> PyResult<tg::BatchOptions> {
    Ok(tg::BatchOptions {
        cancellation: token(cancellation),
        engine: engine
            .map(Engine::parse_str)
            .transpose()
            .map_err(to_py_err)?,
        host_limit_bytes,
        scratch_limit_bytes,
        scratch_dir,
        chunk_cache_limit_bytes,
    })
}

pub(super) fn deliver<T: Copy>(
    py: Python<'_>,
    visit: Py<PyAny>,
    run: impl FnOnce(&mut dyn FnMut(usize, &[T]) -> tg::Result<()>) -> tg::Result<String> + Send,
) -> PyResult<String>
where
    for<'a> Vec<T>: IntoPyObject<'a>,
{
    if !visit.bind(py).is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "visit must be callable",
        ));
    }
    py.allow_threads(move || {
        let mut raised = None;
        let result = run(&mut |first, values| {
            Python::with_gil(|py| {
                visit
                    .bind(py)
                    .call1((first, values.to_vec()))
                    .map(|_| ())
                    .map_err(|err| {
                        raised = Some(err);
                        Error::Runtime("consumer stopped".into())
                    })
            })
        });
        if let Some(err) = raised {
            return Err(err);
        }
        result.map_err(to_py_err)
    })
}
