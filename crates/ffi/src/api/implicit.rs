//! Bipartite `tg_features_implicit_ppr` and matrix-free `TgImplicitGraph` operations.

use crate::columns::IntoColumn;
use crate::error::TgStatus;
use crate::guard::ffi_guard;
use crate::handles::{TgFeatureSet, TgGraph, TgImplicitGraph};
use crate::options::{TgEngine, cstr_to_str, resolve_c_engine};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use std::os::raw::c_char;
use std::slice;
use tg_core::Error;
use tg_runtime::{ImplicitFeatureMap, ImplicitGraph};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_features_implicit_ppr(
    features: *const TgFeatureSet,
    seed_nodes: *const u32,
    seed_len: usize,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    engine: TgEngine,
    out_node_scores: *mut FFI_ArrowArray,
    out_node_scores_schema: *mut FFI_ArrowSchema,
    out_feature_scores: *mut FFI_ArrowArray,
    out_feature_scores_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if features.is_null()
            || seed_nodes.is_null()
            || out_node_scores.is_null()
            || out_node_scores_schema.is_null()
            || out_feature_scores.is_null()
            || out_feature_scores_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_features_implicit_ppr".into(),
            ));
        }
        let fs = unsafe { &(*features).inner };
        let seeds = unsafe { slice::from_raw_parts(seed_nodes, seed_len) };
        let res = fs.implicit_ppr_on(seeds, alpha, max_iters, tol_l1, resolve_c_engine(engine)?)?;
        let node_scores_column = res.node_scores.into_column()?;
        let feature_scores_column = res.entity_scores.into_column()?;
        unsafe {
            node_scores_column.publish(out_node_scores, out_node_scores_schema);
            feature_scores_column.publish(out_feature_scores, out_feature_scores_schema);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_implicit_graph_create(
    num_nodes: usize,
    dim: usize,
    query_factors: *const f32,
    query_len: usize,
    key_factors: *const f32,
    key_len: usize,
    feature_map_json: *const c_char,
    out_implicit: *mut *mut TgImplicitGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_implicit.is_null() || (query_len > 0 && query_factors.is_null()) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_implicit_graph_create".into(),
            ));
        }
        let q_slice = if query_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(query_factors, query_len) }
        };
        let k_slice = if key_factors.is_null() || key_len == 0 {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(key_factors, key_len) })
        };
        let fmap = if feature_map_json.is_null() {
            ImplicitFeatureMap::Identity
        } else {
            let s = unsafe { cstr_to_str(feature_map_json, "feature_map_json")? };
            if s.trim().is_empty() {
                ImplicitFeatureMap::Identity
            } else {
                ImplicitFeatureMap::from_json(s)?
            }
        };
        let ig = ImplicitGraph::from_factors(num_nodes, dim, q_slice, k_slice, fmap, None)?;
        unsafe {
            *out_implicit = Box::into_raw(Box::new(TgImplicitGraph { inner: ig }));
        }
        Ok(())
    })
}

/// Materialize the Top-$K$ explicit [`TgGraph`] from a [`TgImplicitGraph`] without $O(N^2)$ memory allocation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_implicit_graph_materialize_topk(
    implicit_graph: *const TgImplicitGraph,
    top_k: usize,
    threshold_tau: f32,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if implicit_graph.is_null() || out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_implicit_graph_materialize_topk".into(),
            ));
        }
        let ig = unsafe { &(*implicit_graph).inner };
        let g = ig.materialize_topk(top_k, threshold_tau)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}
