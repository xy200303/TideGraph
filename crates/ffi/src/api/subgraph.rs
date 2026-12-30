//! Local subgraph options and result ownership for C, C++ and Go callers.
use crate::{TgGraph, TgStatus, cstr_to_str, ffi_guard};
use std::{ffi::CString, os::raw::c_char, ptr};
use tg_core::{CausalSubgraphOpts, CausalTimeOrder, ContextEdge, ContextSubgraphOpts, Error};
use tg_runtime::{Engine, Graph, resolve_engine};

unsafe fn clear_outputs(json: *mut *mut c_char, graph: *mut *mut TgGraph) {
    if !json.is_null() {
        unsafe { json.write(ptr::null_mut()) };
    }
    if !graph.is_null() {
        unsafe { graph.write(ptr::null_mut()) };
    }
}

/// Serialize borrowed slices once. Publish both outputs only after all fallible work.
unsafe fn publish<T: serde::Serialize>(
    nodes: &[T],
    edges: &[ContextEdge],
    graph: Graph,
    out_json: *mut *mut c_char,
    out_graph: *mut *mut TgGraph,
) -> Result<(), Error> {
    #[derive(serde::Serialize)]
    struct ResultRows<'a, T> {
        nodes: &'a [T],
        edges: &'a [ContextEdge],
    }
    let payload = if out_json.is_null() {
        None
    } else {
        let bytes = serde_json::to_vec(&ResultRows { nodes, edges })?;
        Some(CString::new(bytes).map_err(|_| Error::Internal("NUL byte in subgraph JSON".into()))?)
    };
    if !out_graph.is_null() {
        unsafe { out_graph.write(Box::into_raw(Box::new(TgGraph { inner: graph }))) };
    }
    if let Some(payload) = payload {
        unsafe { out_json.write(payload.into_raw()) };
    }
    Ok(())
}

fn decode_optional_hex_mask(hex_opt: Option<&str>) -> Result<Option<Vec<u8>>, Error> {
    let Some(raw) = hex_opt else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() % 2 != 0 {
        return Err(Error::InvalidArgument(
            "roaring_mask_hex must have even length".into(),
        ));
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    for pair in trimmed.as_bytes().as_chunks::<2>().0 {
        let hi = (pair[0] as char).to_digit(16).ok_or_else(|| {
            Error::InvalidArgument("invalid hex digit in roaring_mask_hex".into())
        })?;
        let lo = (pair[1] as char).to_digit(16).ok_or_else(|| {
            Error::InvalidArgument("invalid hex digit in roaring_mask_hex".into())
        })?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(Some(out))
}

fn parse_causal_order_str(
    raw: Option<&str>,
    default_order: CausalTimeOrder,
) -> Result<CausalTimeOrder, Error> {
    let Some(s) = raw else {
        return Ok(default_order);
    };
    match s.trim().to_ascii_lowercase().as_str() {
        "" => Ok(default_order),
        "none" => Ok(CausalTimeOrder::None),
        "non_decreasing" | "nondecreasing" | "gte" => Ok(CausalTimeOrder::NonDecreasing),
        "strictly_increasing" | "strictlyincreasing" | "gt" => {
            Ok(CausalTimeOrder::StrictlyIncreasing)
        }
        other => Err(Error::InvalidArgument(format!(
            "invalid causal time order '{}' (expected none, non_decreasing, or strictly_increasing)",
            other
        ))),
    }
}

/// Execute a bounded context query from JSON options, returning
/// JSON `{ "nodes": [...], "edges": [...] }` (freed via `tg_string_free`) and/or induced `TgGraph`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_context_subgraph_json(
    graph: *const TgGraph,
    opts_json: *const c_char,
    out_result_json: *mut *mut c_char,
    out_subgraph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct JsonOpts {
            engine: Option<String>,
            anchors: Vec<(u32, f32)>,
            #[serde(default)]
            alpha: Option<f32>,
            #[serde(default)]
            eps: Option<f32>,
            #[serde(default)]
            degree_penalty: Option<f32>,
            #[serde(default)]
            reverse_weight_scale: Option<f32>,
            #[serde(default)]
            max_nodes: Option<usize>,
            #[serde(default)]
            max_edges: Option<usize>,
            #[serde(default)]
            max_hops: Option<usize>,
            #[serde(default)]
            bridge_anchors: Option<bool>,
            #[serde(default)]
            node_type_mask: Option<u64>,
            #[serde(default)]
            edge_type_mask: Option<u64>,
            #[serde(default)]
            roaring_mask_hex: Option<String>,
            #[serde(default)]
            time_half_life_ms: Option<i64>,
            #[serde(default)]
            reference_ts_ms: Option<i64>,
            #[serde(default)]
            time_window_ms: Option<(i64, i64)>,
            #[serde(default)]
            causal_order: Option<String>,
            #[serde(default)]
            max_hop_lag_ms: Option<i64>,
        }

        if graph.is_null() || (out_result_json.is_null() && out_subgraph.is_null()) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_context_subgraph_json".into(),
            ));
        }
        unsafe { clear_outputs(out_result_json, out_subgraph) };
        let raw_s = unsafe { cstr_to_str(opts_json, "opts_json")? };
        let parsed: JsonOpts = serde_json::from_str(raw_s).map_err(|e| {
            Error::InvalidArgument(format!("invalid ContextSubgraph JSON options: {}", e))
        })?;
        let def = ContextSubgraphOpts::default();
        let opts = ContextSubgraphOpts {
            cancellation: Default::default(),
            anchors: parsed.anchors,
            alpha: parsed.alpha.unwrap_or(def.alpha),
            eps: parsed.eps.unwrap_or(def.eps),
            degree_penalty: parsed.degree_penalty.unwrap_or(def.degree_penalty),
            reverse_weight_scale: parsed
                .reverse_weight_scale
                .unwrap_or(def.reverse_weight_scale),
            max_nodes: parsed.max_nodes.unwrap_or(def.max_nodes),
            max_edges: parsed.max_edges.unwrap_or(def.max_edges),
            max_hops: parsed.max_hops.unwrap_or(def.max_hops),
            bridge_anchors: parsed.bridge_anchors.unwrap_or(def.bridge_anchors),
            node_type_mask: parsed.node_type_mask.unwrap_or(0),
            edge_type_mask: parsed.edge_type_mask.unwrap_or(0),
            roaring_mask: decode_optional_hex_mask(parsed.roaring_mask_hex.as_deref())?,
            time_half_life_ms: parsed.time_half_life_ms,
            reference_ts_ms: parsed.reference_ts_ms,
            time_window_ms: parsed.time_window_ms,
            causal_order: parse_causal_order_str(
                parsed.causal_order.as_deref(),
                CausalTimeOrder::None,
            )?,
            max_hop_lag_ms: parsed.max_hop_lag_ms,
        };

        let g = unsafe { &(*graph).inner };
        let engine = resolve_engine(
            parsed
                .engine
                .as_deref()
                .map(Engine::parse_str)
                .transpose()?,
        )?;
        let res = g.context_subgraph_on(&opts, engine)?;
        unsafe {
            publish(
                &res.nodes,
                &res.edges,
                res.subgraph,
                out_result_json,
                out_subgraph,
            )
        }
    })
}

/// Execute cross-hop monotonic temporal `CausalSubgraph` retrieval from JSON options, returning
/// JSON `{ "nodes": [...], "edges": [...] }` (freed via `tg_string_free`) and/or induced `TgGraph`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_causal_subgraph_json(
    graph: *const TgGraph,
    opts_json: *const c_char,
    out_result_json: *mut *mut c_char,
    out_subgraph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct JsonOpts {
            engine: Option<String>,
            seeds: Vec<(u32, Option<i64>)>,
            #[serde(default)]
            max_hops: Option<usize>,
            #[serde(default)]
            max_nodes: Option<usize>,
            #[serde(default)]
            max_edges: Option<usize>,
            #[serde(default)]
            order: Option<String>,
            #[serde(default)]
            time_window_ms: Option<(i64, i64)>,
            #[serde(default)]
            max_hop_lag_ms: Option<i64>,
            #[serde(default)]
            node_type_mask: Option<u64>,
            #[serde(default)]
            edge_type_mask: Option<u64>,
            #[serde(default)]
            roaring_mask_hex: Option<String>,
        }

        if graph.is_null() || (out_result_json.is_null() && out_subgraph.is_null()) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_causal_subgraph_json".into(),
            ));
        }
        unsafe { clear_outputs(out_result_json, out_subgraph) };
        let raw_s = unsafe { cstr_to_str(opts_json, "opts_json")? };
        let parsed: JsonOpts = serde_json::from_str(raw_s).map_err(|e| {
            Error::InvalidArgument(format!("invalid CausalSubgraph JSON options: {}", e))
        })?;
        let def = CausalSubgraphOpts::default();
        let opts = CausalSubgraphOpts {
            cancellation: Default::default(),
            seeds: parsed.seeds,
            max_hops: parsed.max_hops.unwrap_or(def.max_hops),
            max_nodes: parsed.max_nodes.unwrap_or(def.max_nodes),
            max_edges: parsed.max_edges.unwrap_or(def.max_edges),
            order: parse_causal_order_str(parsed.order.as_deref(), CausalTimeOrder::NonDecreasing)?,
            time_window_ms: parsed.time_window_ms,
            max_hop_lag_ms: parsed.max_hop_lag_ms,
            node_type_mask: parsed.node_type_mask.unwrap_or(0),
            edge_type_mask: parsed.edge_type_mask.unwrap_or(0),
            roaring_mask: decode_optional_hex_mask(parsed.roaring_mask_hex.as_deref())?,
        };

        let g = unsafe { &(*graph).inner };
        let engine = resolve_engine(
            parsed
                .engine
                .as_deref()
                .map(Engine::parse_str)
                .transpose()?,
        )?;
        let res = g.causal_subgraph_on(&opts, engine)?;
        unsafe {
            publish(
                &res.nodes,
                &res.edges,
                res.subgraph,
                out_result_json,
                out_subgraph,
            )
        }
    })
}
