//! Programmable edge kernel and semiring propagation helpers.
#![allow(unused_imports)]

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

pub(crate) fn extract_node_feature_table(
    py: Python<'_>,
    nodes: Option<&Bound<'_, PyAny>>,
    node_name_col: Option<&str>,
    vectors: Option<&Bound<'_, PyAny>>,
    vector_dim: Option<usize>,
    sparse_features: Option<&PyFeatureSet>,
    num_nodes_hint: Option<usize>,
) -> PyResult<Option<NodeFeatureTable>> {
    let has_any = nodes.is_some_and(|n| !n.is_none())
        || vectors.is_some_and(|v| !v.is_none())
        || sparse_features.is_some();
    if !has_any {
        return Ok(num_nodes_hint.map(NodeFeatureTable::new));
    }

    let mut table = if let Some(n_obj) = nodes
        && !n_obj.is_none()
    {
        let batches = extract_arrow_batches(py, n_obj)?;
        NodeFeatureTable::from_arrow_batches(batches.as_slice(), node_name_col)
            .map_err(to_py_err)?
    } else if let Some(v_obj) = vectors
        && !v_obj.is_none()
    {
        let inferred_n = if let Ok(vs) = v_obj.downcast::<PyVectorSet>() {
            vs.borrow().inner.num_nodes()
        } else {
            let dim = vector_dim.ok_or_else(|| {
                InvalidArgumentError::new_err(
                    "vector_dim is required when passing raw f32 vectors without a VectorSet",
                )
            })?;
            if dim == 0 {
                return Err(InvalidArgumentError::new_err("vector_dim must be >= 1"));
            }
            let flat = f32_payload(v_obj, "vectors")?;
            if flat.len() % dim != 0 {
                return Err(InvalidArgumentError::new_err(format!(
                    "vectors length {} is not divisible by vector_dim {}",
                    flat.len(),
                    dim
                )));
            }
            flat.len() / dim
        };
        NodeFeatureTable::new(inferred_n)
    } else if let Some(fs) = sparse_features {
        NodeFeatureTable::new(fs.inner.num_nodes())
    } else {
        NodeFeatureTable::new(num_nodes_hint.unwrap_or(0))
    };

    if let Some(v_obj) = vectors
        && !v_obj.is_none()
    {
        if let Ok(vs) = v_obj.downcast::<PyVectorSet>() {
            table = table
                .with_dense_vector_set(vs.borrow().inner.as_dense_arc())
                .map_err(to_py_err)?;
        } else {
            let dim = vector_dim.ok_or_else(|| {
                InvalidArgumentError::new_err("vector_dim is required when passing raw f32 vectors")
            })?;
            let flat = f32_payload(v_obj, "vectors")?;
            table = table.with_raw_vectors(dim, flat).map_err(to_py_err)?;
        }
    }

    if let Some(fs) = sparse_features {
        let bip = fs.inner.to_bipartite_arc().map_err(to_py_err)?;
        table = table.with_sparse_feature_set(bip).map_err(to_py_err)?;
    }

    Ok(Some(table))
}

#[pyfunction]
#[pyo3(signature = (spec_json, nodes=None, node_name_col=None, vectors=None, vector_dim=None, sparse_features=None, num_nodes=None, engine=None, out_dir=None, work_dir=None))]
pub fn py_build_from_kernel(
    py: Python<'_>,
    spec_json: &str,
    nodes: Option<&Bound<'_, PyAny>>,
    node_name_col: Option<&str>,
    vectors: Option<&Bound<'_, PyAny>>,
    vector_dim: Option<usize>,
    sparse_features: Option<&PyFeatureSet>,
    num_nodes: Option<usize>,
    engine: Option<&str>,
    out_dir: Option<PathBuf>,
    work_dir: Option<PathBuf>,
) -> PyResult<PyGraph> {
    let spec = EdgeKernelSpec::from_json(spec_json).map_err(to_py_err)?;
    let table = extract_node_feature_table(
        py,
        nodes,
        node_name_col,
        vectors,
        vector_dim,
        sparse_features,
        num_nodes,
    )?
    .ok_or_else(|| {
        InvalidArgumentError::new_err(
            "build_edges requires at least one of nodes, vectors, sparse_features, or num_nodes",
        )
    })?;
    let eng = parse_py_engine(engine)?;
    on_thread(py, move || {
        let g =
            tg::ExecutionPlanner::default().build_edges(&table, &spec, eng, out_dir, work_dir)?;
        Ok(PyGraph { inner: g })
    })
}

impl PyGraph {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn map_edges_kernel_impl(
        &self,
        py: Python<'_>,
        spec_json: &str,
        nodes: Option<&Bound<'_, PyAny>>,
        node_name_col: Option<&str>,
        vectors: Option<&Bound<'_, PyAny>>,
        vector_dim: Option<usize>,
        sparse_features: Option<&PyFeatureSet>,
        engine: Option<&str>,
    ) -> PyResult<PyGraph> {
        let spec = EdgeKernelSpec::from_json(spec_json).map_err(to_py_err)?;
        let eng = parse_py_engine(engine)?;
        let nt_opt = extract_node_feature_table(
            py,
            nodes,
            node_name_col,
            vectors,
            vector_dim,
            sparse_features,
            None,
        )?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let mapped = inner.map_edges_kernel_on(nt_opt.as_ref(), &spec, eng)?;
            Ok(PyGraph { inner: mapped })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propagate_kernel_impl(
        &self,
        py: Python<'_>,
        spec_json: &str,
        init_state: &Bound<'_, PyAny>,
        channels: usize,
        nodes: Option<&Bound<'_, PyAny>>,
        node_name_col: Option<&str>,
        vectors: Option<&Bound<'_, PyAny>>,
        vector_dim: Option<usize>,
        sparse_features: Option<&PyFeatureSet>,
        engine: Option<&str>,
    ) -> PyResult<(Vec<f32>, usize, u32, f32)> {
        let mut spec = PropagateSpec::from_json(spec_json).map_err(to_py_err)?;
        spec.init_state = f32_payload(init_state, "init_state")?;
        spec.channels = channels.max(1);
        spec.node_features = extract_node_feature_table(
            py,
            nodes,
            node_name_col,
            vectors,
            vector_dim,
            sparse_features,
            None,
        )?;
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.propagate_on(&spec, eng)?;
            Ok((res.states, res.channels, res.iterations, res.residual_l1))
        })
    }
}
