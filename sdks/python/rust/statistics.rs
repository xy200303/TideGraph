//! SBM and ERGM statistical network inference helpers on `PyGraph`.
#![allow(unused_imports)]

use crate::batches;
use crate::batches::PyCancellationToken;
use crate::engine::parse_py_engine;
use crate::error::{
    BackendUnavailableError, BackendUnsupportedError, BudgetExceededError, InvalidArgumentError,
    IoError, TideGraphError, TideGraphRuntimeError, on_thread, to_py_err,
};
use crate::features::{PyFeatureSet, PyVectorSet};
use crate::graph::PyGraph;
use crate::io::{
    f32_payload, try_extract_array_interface_f32, try_extract_array_interface_u32, u32_payload,
};
use crate::rules::extract_node_feature_table;
use crate::zero_copy::{BufferDType, PyArrowRecordBatchView, PyBufferView, extract_arrow_batches};
use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow_array::RecordBatch;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyString};
use std::path::PathBuf;
use std::sync::Arc;
use tidegraph::{
    self as tg, CsvEdgeOpts, EdgeKernelSpec, Engine, Error, FeatureLoadOpts, Graph,
    ImplicitFeatureMap, ImplicitGraph, LocalMetaStore, NodeFeatureTable, PropagateSpec,
    QualityObjective, VizOpts,
};

impl PyGraph {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sbm_fit_json_impl(
        &self,
        py: Python<'_>,
        labels: &Bound<'_, PyAny>,
        group_count: usize,
        method: &str,
        engine: Option<&str>,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<String> {
        let mut opts = tg::SbmFitOptions::new(method.parse().map_err(to_py_err)?);
        opts.engine = engine
            .map(Engine::parse_str)
            .transpose()
            .map_err(to_py_err)?;
        opts.cancellation = batches::token(cancellation);
        opts.cancellation.check().map_err(to_py_err)?;
        let labels = u32_payload(labels, "labels")?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let groups = inner.sbm_groups(&labels, group_count)?;
            inner.sbm_fit(&groups, opts)?.to_json()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ergm_fit_json_impl(
        &self,
        py: Python<'_>,
        opts_json: String,
        engine: Option<&str>,
    ) -> PyResult<String> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.ergm_fit_json(&opts_json, eng))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ergm_simulate_json_impl(
        &self,
        py: Python<'_>,
        opts_json: String,
        engine: Option<&str>,
    ) -> PyResult<PyGraph> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.ergm_simulate_json(&opts_json, eng)?;
            Ok(PyGraph { inner: g })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ergm_gof_json_impl(
        &self,
        py: Python<'_>,
        opts_json: String,
        engine: Option<&str>,
    ) -> PyResult<String> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.ergm_gof_json(&opts_json, eng))
    }
}
