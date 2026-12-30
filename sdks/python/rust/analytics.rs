//! Centrality, traversal, MST, community, combinatorial CSR, and GraphRAG subgraph helpers.
#![allow(unused_imports, clippy::type_complexity)]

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

pub(crate) type MstOutput = (Vec<(u32, u32, f32)>, Option<String>);
pub(crate) type TrussResult = (u32, Vec<(u32, u32, u32)>);
pub(crate) type MatchingResult = (f64, Vec<(u32, u32, f32)>);

fn mst_options(algorithm: Option<&str>, engine: Option<&str>) -> PyResult<tg::MstOptions> {
    Ok(tg::MstOptions {
        algorithm: algorithm.map(str::parse).transpose().map_err(to_py_err)?,
        engine: engine
            .map(Engine::parse_str)
            .transpose()
            .map_err(to_py_err)?,
    })
}

impl PyGraph {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bfs_roaring_impl(
        &self,
        py: Python<'_>,
        source: u32,
        roaring_bytes: &[u8],
    ) -> PyResult<Vec<u32>> {
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            inner.bfs_roaring(source, &mask).map(|v| v.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pagerank_roaring_impl(
        &self,
        py: Python<'_>,
        roaring_bytes: &[u8],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> PyResult<Vec<f32>> {
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            Ok(inner
                .pagerank_roaring(alpha, max_iters, tol_l1, &mask)?
                .scores
                .into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ppr_roaring_impl(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        roaring_bytes: &[u8],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> PyResult<Vec<f32>> {
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            Ok(inner
                .ppr_roaring(&seeds, alpha, max_iters, tol_l1, &mask)?
                .scores
                .into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn leiden_roaring_impl(
        &self,
        py: Python<'_>,
        roaring_bytes: &[u8],
        resolution: f32,
    ) -> PyResult<(Vec<u32>, f64)> {
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            let res = inner.leiden_roaring(resolution, &mask)?;
            Ok((res.labels.into_vec(), res.modularity))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn degree_centrality_impl(
        &self,
        py: Python<'_>,
        weighted: bool,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .degree_centrality_on(weighted, eng)
                .map(|v| v.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eigenvector_centrality_impl(
        &self,
        py: Python<'_>,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .eigenvector_centrality_on(max_iters, tol, eng)
                .map(|r| r.scores.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn katz_centrality_impl(
        &self,
        py: Python<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .katz_centrality_on(alpha, beta, max_iters, tol, eng)
                .map(|r| r.scores.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pagerank_impl(
        &self,
        py: Python<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .pagerank_on(alpha, max_iters, tol_l1, eng)
                .map(|r| r.scores.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pagerank_view_impl(
        &self,
        py: Python<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<PyBufferView> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .pagerank_on(alpha, max_iters, tol_l1, eng)
                .map(|r| PyBufferView::from_scores(r.scores))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ppr_impl(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .ppr_on(&seeds, alpha, max_iters, tol_l1, eng)
                .map(|r| r.scores.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ppr_view_impl(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<PyBufferView> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .ppr_on(&seeds, alpha, max_iters, tol_l1, eng)
                .map(|r| PyBufferView::from_scores(r.scores))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hits_impl(
        &self,
        py: Python<'_>,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.hits_on(max_iters, tol, eng)?;
            Ok((res.hubs.into_vec(), res.authorities.into_vec()))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn betweenness_centrality_impl(
        &self,
        py: Python<'_>,
        k_samples: Option<usize>,
        normalized: bool,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .betweenness_centrality_on(k_samples, normalized, eng)
                .map(tg::ResultBuffer::into_vec)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn closeness_centrality_impl(
        &self,
        py: Python<'_>,
        k_samples: Option<usize>,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .closeness_centrality_on(k_samples, eng)
                .map(|v| v.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn harmonic_centrality_impl(
        &self,
        py: Python<'_>,
        k_samples: Option<usize>,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .harmonic_centrality_on(k_samples, eng)
                .map(|v| v.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bfs_impl(
        &self,
        py: Python<'_>,
        source: u32,
        engine: Option<&str>,
    ) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.bfs_on(source, eng).map(|hops| hops.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sssp_impl(
        &self,
        py: Python<'_>,
        source: u32,
        delta: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .sssp_on(source, delta, eng)
                .map(tg::ResultBuffer::into_vec)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn astar_impl(
        &self,
        py: Python<'_>,
        source: u32,
        target: u32,
        engine: Option<&str>,
    ) -> PyResult<Option<(f32, Vec<u32>)>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .astar_with_heuristic_on(source, target, |_| 0.0, eng)
                .map(|found| found.map(|(cost, path)| (cost, path.into_vec())))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wcc_impl(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.wcc_on(eng).map(tg::ResultBuffer::into_vec)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scc_impl(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.scc_on(eng).map(tg::ResultBuffer::into_vec)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn toposort_impl(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.toposort_on(eng).map(tg::ResultBuffer::into_vec)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mst_run_impl(
        &self,
        py: Python<'_>,
        algorithm: Option<&str>,
        engine: Option<&str>,
        report: bool,
    ) -> PyResult<MstOutput> {
        let opts = mst_options(algorithm, engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let forest = inner.mst_with(opts)?;
            let execution = report.then(|| forest.execution.to_json()).transpose()?;
            Ok((forest.into_edges(), execution))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn explain_mst_json_impl(
        &self,
        py: Python<'_>,
        algorithm: Option<&str>,
        engine: Option<&str>,
    ) -> PyResult<String> {
        let opts = mst_options(algorithm, engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.explain_mst(opts)?.to_json())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn articulation_points_impl(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
    ) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.articulation_points_on(eng))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bridges_impl(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
    ) -> PyResult<Vec<(u32, u32)>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.bridges_on(eng))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn leiden_impl(
        &self,
        py: Python<'_>,
        resolution: f32,
        objective: &str,
        engine: Option<&str>,
    ) -> PyResult<(Vec<u32>, f64)> {
        let obj = match objective.to_ascii_lowercase().as_str() {
            "modularity" => QualityObjective::Modularity,
            "cpm" => QualityObjective::Cpm,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown Leiden objective '{}'; expected 'modularity' or 'cpm'",
                    other
                )));
            }
        };
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.leiden_on(resolution, obj, eng)?;
            Ok((res.labels.into_vec(), res.modularity))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn louvain_impl(
        &self,
        py: Python<'_>,
        resolution: f32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<u32>, f64)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.louvain_on(resolution, eng)?;
            Ok((res.labels.into_vec(), res.modularity))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lpa_impl(
        &self,
        py: Python<'_>,
        max_iters: u32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<u32>, usize)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.lpa_on(max_iters, eng)?;
            Ok((res.labels.into_vec(), res.num_communities))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn k_core_impl(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || Ok(inner.k_core_on(eng)?.into_vec()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn triangles_impl(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
    ) -> PyResult<(u64, Vec<u64>, Vec<f32>, f64, f64)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.triangles_on(eng)?;
            Ok((
                res.total_triangles,
                res.per_node_triangles.into_vec(),
                res.local_clustering.into_vec(),
                res.average_clustering,
                res.transitivity,
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clustering_coefficient_impl(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            Ok(inner.clustering_coefficient_on(eng)?.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bellman_ford_impl(
        &self,
        py: Python<'_>,
        source: u32,
        engine: Option<&str>,
    ) -> PyResult<(bool, Vec<f32>, Vec<u32>)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.bellman_ford_on(source, eng)?;
            Ok((res.has_negative_cycle, res.distances, res.predecessors))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn k_shortest_paths_impl(
        &self,
        py: Python<'_>,
        source: u32,
        target: u32,
        k: usize,
        engine: Option<&str>,
    ) -> PyResult<Vec<(f32, Vec<u32>)>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let paths = inner.k_shortest_paths_on(source, target, k, eng)?;
            Ok(paths.into_iter().map(|p| (p.distance, p.nodes)).collect())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_cycle_impl(
        &self,
        py: Python<'_>,
        source: Option<u32>,
        engine: Option<&str>,
    ) -> PyResult<Option<Vec<u32>>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.find_cycle_on(source, eng))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn max_flow_impl(
        &self,
        py: Python<'_>,
        source: u32,
        sink: u32,
        engine: Option<&str>,
    ) -> PyResult<(f64, Vec<bool>)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.max_flow_on(source, sink, eng)?;
            Ok((res.max_flow, res.source_partition))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn k_truss_impl(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
    ) -> PyResult<TrussResult> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.k_truss_on(eng)?;
            let edges = res
                .edges
                .into_iter()
                .map(|e| (e.src, e.dst, e.trussness))
                .collect();
            Ok((res.max_truss, edges))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn greedy_coloring_impl(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
    ) -> PyResult<(u32, Vec<u32>)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.greedy_coloring_on(eng)?;
            Ok((res.num_colors, res.colors))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn link_prediction_impl(
        &self,
        py: Python<'_>,
        pairs: Vec<(u32, u32)>,
        metric: &str,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let m = tidegraph::LinkPredictionMetric::parse_str(metric).map_err(to_py_err)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .link_prediction_on(&pairs, m, eng)
                .map(|v| v.into_vec())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn max_weight_matching_impl(
        &self,
        py: Python<'_>,
        max_cardinality: bool,
        engine: Option<&str>,
    ) -> PyResult<MatchingResult> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.max_weight_matching_on(max_cardinality, eng)?;
            Ok((res.total_weight, res.pairs))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn steiner_tree_impl(
        &self,
        py: Python<'_>,
        terminals: Vec<u32>,
        engine: Option<&str>,
    ) -> PyResult<Vec<(u32, u32, f32)>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.steiner_tree_on(&terminals, eng))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn context_subgraph_impl(
        &self,
        py: Python<'_>,
        anchors: Vec<(u32, f32)>,
        alpha: f32,
        eps: f32,
        degree_penalty: f32,
        reverse_weight_scale: f32,
        max_nodes: usize,
        max_edges: usize,
        max_hops: usize,
        bridge_anchors: bool,
        node_type_mask: u64,
        edge_type_mask: u64,
        roaring_mask: Option<Vec<u8>>,
        time_half_life_ms: Option<i64>,
        reference_ts_ms: Option<i64>,
        time_window_ms: Option<(i64, i64)>,
        causal_order: &str,
        max_hop_lag_ms: Option<i64>,
        engine: Option<&str>,
    ) -> PyResult<(
        Vec<(u32, Option<String>, u16, f32, f32, f32, u32, bool, bool)>,
        Vec<(u32, u32, f32, u16, i64, Option<i64>, bool)>,
        PyGraph,
    )> {
        let co = match causal_order.trim().to_ascii_lowercase().as_str() {
            "" | "none" => tg::CausalTimeOrder::None,
            "non_decreasing" | "nondecreasing" | "gte" | ">=" => tg::CausalTimeOrder::NonDecreasing,
            "strictly_increasing" | "strictlyincreasing" | "gt" | ">" => {
                tg::CausalTimeOrder::StrictlyIncreasing
            }
            other => {
                return Err(to_py_err(tg::Error::InvalidArgument(format!(
                    "unknown causal_order '{}'",
                    other
                ))));
            }
        };
        let opts = tg::ContextSubgraphOpts {
            cancellation: Default::default(),
            anchors,
            alpha,
            eps,
            degree_penalty,
            reverse_weight_scale,
            max_nodes,
            max_edges,
            max_hops,
            bridge_anchors,
            node_type_mask,
            edge_type_mask,
            roaring_mask,
            time_half_life_ms,
            reference_ts_ms,
            time_window_ms,
            causal_order: co,
            max_hop_lag_ms,
        };
        let engine = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.context_subgraph_on(&opts, engine)?;
            let nodes = res
                .nodes
                .into_iter()
                .map(|n| {
                    (
                        n.node_id,
                        n.external_id,
                        n.node_type,
                        n.anchor_score,
                        n.ppr_score,
                        n.fused_score,
                        n.hop,
                        n.is_anchor,
                        n.is_bridge,
                    )
                })
                .collect();
            let edges = res
                .edges
                .into_iter()
                .map(|e| {
                    (
                        e.src,
                        e.dst,
                        e.weight,
                        e.edge_type,
                        e.edge_seq_id,
                        e.timestamp_ms,
                        e.is_bridge,
                    )
                })
                .collect();
            Ok((
                nodes,
                edges,
                PyGraph {
                    inner: res.subgraph,
                },
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn causal_subgraph_impl(
        &self,
        py: Python<'_>,
        seeds: Vec<(u32, Option<i64>)>,
        max_hops: usize,
        max_nodes: usize,
        max_edges: usize,
        order: &str,
        time_window_ms: Option<(i64, i64)>,
        max_hop_lag_ms: Option<i64>,
        node_type_mask: u64,
        edge_type_mask: u64,
        roaring_mask: Option<Vec<u8>>,
        engine: Option<&str>,
    ) -> PyResult<(
        Vec<(u32, Option<String>, u16, Option<i64>, u32)>,
        Vec<(u32, u32, f32, u16, i64, Option<i64>, bool)>,
        PyGraph,
    )> {
        let co = match order.trim().to_ascii_lowercase().as_str() {
            "" | "non_decreasing" | "nondecreasing" | "gte" | ">=" => {
                tg::CausalTimeOrder::NonDecreasing
            }
            "strictly_increasing" | "strictlyincreasing" | "gt" | ">" => {
                tg::CausalTimeOrder::StrictlyIncreasing
            }
            other => {
                return Err(to_py_err(tg::Error::InvalidArgument(format!(
                    "unknown causal order '{}'",
                    other
                ))));
            }
        };
        let opts = tg::CausalSubgraphOpts {
            cancellation: Default::default(),
            seeds,
            max_hops,
            max_nodes,
            max_edges,
            order: co,
            time_window_ms,
            max_hop_lag_ms,
            node_type_mask,
            edge_type_mask,
            roaring_mask,
        };
        let engine = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.causal_subgraph_on(&opts, engine)?;
            let nodes = res
                .nodes
                .into_iter()
                .map(|n| {
                    (
                        n.node_id,
                        n.external_id,
                        n.node_type,
                        n.earliest_arrival_ts_ms,
                        n.hop,
                    )
                })
                .collect();
            let edges = res
                .edges
                .into_iter()
                .map(|e| {
                    (
                        e.src,
                        e.dst,
                        e.weight,
                        e.edge_type,
                        e.edge_seq_id,
                        e.timestamp_ms,
                        e.is_bridge,
                    )
                })
                .collect();
            Ok((
                nodes,
                edges,
                PyGraph {
                    inner: res.subgraph,
                },
            ))
        })
    }
}
