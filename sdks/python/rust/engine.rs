//! Scoped and global `Engine` configuration bridges for Python.

use crate::error::to_py_err;
use pyo3::prelude::*;
use tidegraph::{self as tg, Engine};

pub(crate) fn parse_py_engine(engine: Option<&str>) -> PyResult<Engine> {
    tg::ensure_builtin_backends().map_err(to_py_err)?;
    match engine {
        None => tg::resolve_engine(None).map_err(to_py_err),
        Some(name) => Engine::parse_str(name).map_err(to_py_err),
    }
}

#[pyfunction]
pub fn py_set_engine(engine: &str) -> PyResult<()> {
    tg::ensure_builtin_backends().map_err(to_py_err)?;
    let eng = Engine::parse_str(engine).map_err(to_py_err)?;
    tg::set_engine(eng);
    Ok(())
}

#[pyfunction]
pub fn py_reset_engine() {
    tg::reset_engine();
}

#[pyfunction]
pub fn py_push_scoped_engine(engine: &str) -> PyResult<()> {
    tg::ensure_builtin_backends().map_err(to_py_err)?;
    let eng = Engine::parse_str(engine).map_err(to_py_err)?;
    tg::push_scoped_engine(eng);
    Ok(())
}

#[pyfunction]
pub fn py_pop_scoped_engine() {
    tg::pop_scoped_engine();
}
