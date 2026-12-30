//! Programmable message passing / generalized semiring execution (`Graph::propagate`) across
//! multi-core in-memory CSR (`compute_propagate_cpu_rayon`) and `< 1 MB` out-of-core 2-slot
//! Ping-Pong disk streaming (`compute_propagate_ooc_stream`).

use rayon::prelude::*;
use tg_backend::{
    CompiledExpr, EdgeFeatureTable, EvalContext, PropagateDirection, PropagateReduceOp,
    PropagateResult, PropagateSpec,
};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

/// IEEE-754-safe L1 state difference treating identical `+INF == +INF` / `-INF == -INF` bit patterns as `0.0`.
#[inline]
pub fn state_l1_diff(a: f32, b: f32) -> f64 {
    if a.to_bits() == b.to_bits() || a.is_nan() || b.is_nan() {
        0.0
    } else {
        ((a - b).abs() as f64).min(1e30)
    }
}

/// Multi-core Rayon in-memory programmable message passing (`*_cpu_rayon`).
pub fn compute_propagate_cpu_rayon(
    graph: &CsrGraph,
    spec: &PropagateSpec,
) -> Result<PropagateResult> {
    let ws = graph.workspace();
    let n = graph.num_nodes;
    let inputs = spec.graph_inputs(n, graph.timestamps_ms.is_some(), graph.directed)?;
    let channels = spec.channels.max(1);
    if n == 0 {
        return Ok(PropagateResult {
            states: Default::default(),
            channels,
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    if spec.init_state.len() != n * channels {
        return Err(Error::InvalidArgument(format!(
            "PropagateSpec init_state length {} must equal num_nodes ({}) * channels ({})",
            spec.init_state.len(),
            n,
            channels
        )));
    }

    let owned_nodes = if let Some(nodes) = spec.node_features.as_ref() {
        Some(nodes.prepared()?)
    } else if let Some(rb) = graph
        .node_properties
        .as_ref()
        .filter(|_| !inputs.node_columns.is_empty())
    {
        Some(std::borrow::Cow::Owned(
            tg_backend::NodeFeatureTable::from_arrow_batches(std::slice::from_ref(rb), None)?,
        ))
    } else {
        None
    };
    let nodes_ref = owned_nodes.as_deref();

    let undir_holder: Option<CsrGraph> =
        if spec.direction == PropagateDirection::Undirected && graph.directed {
            Some(graph.to_undirected()?)
        } else {
            None
        };
    let work_csr: &CsrGraph = undir_holder.as_ref().unwrap_or(graph);

    let edge_table = EdgeFeatureTable::project(
        work_csr.num_edges(),
        None,
        work_csr.edge_properties.as_ref(),
        Some(&inputs.edge_columns),
    )?;

    let active_prog = match &spec.active_expr {
        Some(e) => Some(CompiledExpr::compile(e, nodes_ref, Some(&edge_table))?),
        None => None,
    };
    let msg_prog = CompiledExpr::compile(&spec.message_expr, nodes_ref, Some(&edge_table))?;
    let upd_prog = CompiledExpr::compile(&spec.update_expr, nodes_ref, Some(&edge_table))?;

    let index = (inputs.in_degree || spec.direction == PropagateDirection::OutToIn)
        .then(|| work_csr.incoming_csc())
        .transpose()?;
    let out_degs = &work_csr.degrees;
    let in_degs = index
        .as_ref()
        .map_or(&[][..], |csc| csc.in_degrees.as_slice());
    let incoming = index.as_deref();
    let mut out_wsums = ws.alloc_filled(if inputs.out_weight_sum { n } else { 0 }, 0.0f32)?;
    out_wsums.par_iter_mut().enumerate().for_each(|(u, sum)| {
        let s = work_csr.indptr[u] as usize;
        let e = work_csr.indptr[u + 1] as usize;
        *sum = work_csr.weights[s..e].iter().copied().sum();
    });

    let mut cur_states = ws.copy(&spec.init_state)?;
    let mut next_states = ws.alloc_filled(n * channels, 0.0_f32)?;
    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..spec.max_iters.max(1) {
        next_states
            .par_chunks_mut(channels)
            .enumerate()
            .for_each(|(v, out_row)| {
                for (c, out_slot) in out_row.iter_mut().enumerate() {
                    let mut acc = spec.reduce_op.identity();
                    let mut active_cnt = 0_u32;

                    match (spec.direction, incoming) {
                        (PropagateDirection::OutToIn, Some(csc)) => {
                            let s = csc.indptr[v];
                            let e = csc.indptr[v + 1];
                            for pos in s..e {
                                let u = csc.srcs[pos] as usize;
                                let e_idx = csc.edge_ids[pos];
                                let w = work_csr.weights[e_idx];
                                let ts = work_csr.timestamps_ms.as_ref().map(|t| t[e_idx]);
                                let ctx = EvalContext {
                                    u,
                                    v,
                                    nodes: nodes_ref,
                                    edges: Some(&edge_table),
                                    edge_idx: e_idx,
                                    edge_weight: w,
                                    edge_ts_ms: ts,
                                    states: &cur_states,
                                    init_states: &spec.init_state,
                                    channels,
                                    cur_channel: c,
                                    agg_val: 0.0,
                                    has_msg: false,
                                    out_degrees: out_degs,
                                    in_degrees: in_degs,
                                    out_weight_sums: &out_wsums,
                                    iter,
                                };
                                if let Some(ref ap) = active_prog
                                    && ap.eval(&ctx) == 0.0
                                {
                                    continue;
                                }
                                let m = msg_prog.eval(&ctx);
                                acc = spec.reduce_op.combine(acc, m);
                                active_cnt += 1;
                            }
                        }
                        _ => {
                            let s = work_csr.indptr[v] as usize;
                            let e = work_csr.indptr[v + 1] as usize;
                            for e_idx in s..e {
                                let u = work_csr.indices[e_idx] as usize;
                                let w = work_csr.weights[e_idx];
                                let ts = work_csr.timestamps_ms.as_ref().map(|t| t[e_idx]);
                                let ctx = EvalContext {
                                    u,
                                    v,
                                    nodes: nodes_ref,
                                    edges: Some(&edge_table),
                                    edge_idx: e_idx,
                                    edge_weight: w,
                                    edge_ts_ms: ts,
                                    states: &cur_states,
                                    init_states: &spec.init_state,
                                    channels,
                                    cur_channel: c,
                                    agg_val: 0.0,
                                    has_msg: false,
                                    out_degrees: out_degs,
                                    in_degrees: in_degs,
                                    out_weight_sums: &out_wsums,
                                    iter,
                                };
                                if let Some(ref ap) = active_prog
                                    && ap.eval(&ctx) == 0.0
                                {
                                    continue;
                                }
                                let m = msg_prog.eval(&ctx);
                                acc = spec.reduce_op.combine(acc, m);
                                active_cnt += 1;
                            }
                        }
                    }

                    let has_msg = active_cnt > 0;
                    let agg_val = if !has_msg {
                        0.0
                    } else if spec.reduce_op == PropagateReduceOp::Mean {
                        acc / (active_cnt as f32)
                    } else {
                        acc
                    };

                    let upd_ctx = EvalContext {
                        u: v,
                        v,
                        nodes: nodes_ref,
                        edges: Some(&edge_table),
                        edge_idx: 0,
                        edge_weight: 0.0,
                        edge_ts_ms: None,
                        states: &cur_states,
                        init_states: &spec.init_state,
                        channels,
                        cur_channel: c,
                        agg_val,
                        has_msg,
                        out_degrees: out_degs,
                        in_degrees: in_degs,
                        out_weight_sums: &out_wsums,
                        iter,
                    };
                    *out_slot = upd_prog.eval(&upd_ctx);
                }
            });

        let diff_sum: f64 = next_states
            .par_iter()
            .zip(cur_states.par_iter())
            .map(|(&a, &b)| state_l1_diff(a, b))
            .sum();
        residual = diff_sum as f32;
        std::mem::swap(&mut cur_states, &mut next_states);
        executed_iters = iter + 1;
        if residual <= spec.tol_l1 {
            break;
        }
    }

    Ok(PropagateResult {
        states: cur_states.into_column(),
        channels,
        iterations: executed_iters,
        residual_l1: residual,
    })
}

/// Out-of-Core 2-slot Ping-Pong streaming programmable message passing (`*_ooc_stream`, `< 1 MB` topology RAM).
pub fn compute_propagate_ooc_stream(
    catalog: &DiskGraphCatalog,
    spec: &PropagateSpec,
) -> Result<PropagateResult> {
    let ws = catalog.workspace();
    let n = catalog.num_nodes;
    let inputs = spec.graph_inputs(n, catalog.has_timestamps, catalog.directed)?;
    let channels = spec.channels.max(1);
    if n == 0 {
        return Ok(PropagateResult {
            states: Default::default(),
            channels,
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    if spec.init_state.len() != n * channels {
        return Err(Error::InvalidArgument(format!(
            "PropagateSpec init_state length {} must equal num_nodes ({}) * channels ({})",
            spec.init_state.len(),
            n,
            channels
        )));
    }
    if spec.direction == PropagateDirection::Undirected && catalog.directed {
        // Symmetrizing `max(w_uv, w_vu)` across arbitrary cross-chunk reverse edges:
        let mem = catalog.materialize_for("cpu", "propagate")?;
        return compute_propagate_cpu_rayon(&mem, spec);
    }

    let owned_nodes = spec
        .node_features
        .as_ref()
        .map(tg_backend::NodeFeatureTable::prepared)
        .transpose()?;
    let nodes_ref = owned_nodes.as_deref();

    let empty_edges = EdgeFeatureTable::default();
    let active_prog = match &spec.active_expr {
        Some(e) => Some(CompiledExpr::compile(e, nodes_ref, Some(&empty_edges))?),
        None => None,
    };
    let msg_prog = CompiledExpr::compile(&spec.message_expr, nodes_ref, Some(&empty_edges))?;
    let upd_prog = CompiledExpr::compile(&spec.update_expr, nodes_ref, Some(&empty_edges))?;

    // An edge-only message needs no statistics pass. For degree-dependent
    // programs a single streaming pass serves all requested vertex columns.
    let mut out_degs = ws.alloc_filled(if inputs.out_degree { n } else { 0 }, 0_u32)?;
    let mut in_degs = ws.alloc_filled(if inputs.in_degree { n } else { 0 }, 0_u32)?;
    let mut out_wsums = ws.alloc_filled(if inputs.out_weight_sum { n } else { 0 }, 0.0_f32)?;
    if inputs.out_degree || inputs.in_degree || inputs.out_weight_sum {
        catalog.stream_chunks_ping_pong(|chunk| {
            for local_u in 0..chunk.num_nodes {
                let u = chunk.start_node + local_u;
                let start = chunk.indptr[local_u] as usize;
                let end = chunk.indptr[local_u + 1] as usize;
                if inputs.out_degree {
                    out_degs[u] = (end - start) as u32;
                }
                if inputs.in_degree {
                    for &v in &chunk.indices[start..end] {
                        let count = &mut in_degs[v as usize];
                        *count = count.checked_add(1).ok_or_else(|| {
                            Error::InvalidArgument("in-degree exceeds u32".into())
                        })?;
                    }
                }
                if inputs.out_weight_sum {
                    out_wsums[u] = chunk.weights[start..end].iter().sum();
                }
            }
            Ok(())
        })?;
        tg_backend::RuleWork::disk_pass();
    }

    let mut cur_states = ws.copy(&spec.init_state)?;
    let mut next_states = ws.alloc_filled(n * channels, 0.0_f32)?;
    let mut acc_buf = ws.alloc_filled(n * channels, spec.reduce_op.identity())?;
    let mut cnt_buf = ws.alloc_filled(n * channels, 0_u32)?;
    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..spec.max_iters.max(1) {
        acc_buf.fill(spec.reduce_op.identity());
        cnt_buf.fill(0);

        catalog.stream_chunks_ping_pong(|chunk| {
            for local_row in 0..chunk.num_nodes {
                let row_node = chunk.start_node + local_row;
                let s = chunk.indptr[local_row] as usize;
                let e = chunk.indptr[local_row + 1] as usize;
                for pos in s..e {
                    let col_node = chunk.indices[pos] as usize;
                    let w = chunk.weights[pos];
                    let (msg_src_u, msg_dst_v) = match spec.direction {
                        PropagateDirection::OutToIn => (row_node, col_node),
                        PropagateDirection::InToOut | PropagateDirection::Undirected => {
                            (col_node, row_node)
                        }
                    };
                    for c in 0..channels {
                        let ctx = EvalContext {
                            u: msg_src_u,
                            v: msg_dst_v,
                            nodes: nodes_ref,
                            edges: Some(&empty_edges),
                            edge_idx: pos,
                            edge_weight: w,
                            edge_ts_ms: chunk.timestamps_ms.as_ref().map(|ts| ts[pos]),
                            states: &cur_states,
                            init_states: &spec.init_state,
                            channels,
                            cur_channel: c,
                            agg_val: 0.0,
                            has_msg: false,
                            out_degrees: &out_degs,
                            in_degrees: &in_degs,
                            out_weight_sums: &out_wsums,
                            iter,
                        };
                        if let Some(ref ap) = active_prog
                            && ap.eval(&ctx) == 0.0
                        {
                            continue;
                        }
                        let m = msg_prog.eval(&ctx);
                        let slot = msg_dst_v * channels + c;
                        acc_buf[slot] = spec.reduce_op.combine(acc_buf[slot], m);
                        cnt_buf[slot] += 1;
                    }
                }
            }
            Ok(())
        })?;
        tg_backend::RuleWork::disk_pass();

        next_states
            .par_chunks_mut(channels)
            .enumerate()
            .for_each(|(v, out_row)| {
                for (c, out_slot) in out_row.iter_mut().enumerate() {
                    let slot = v * channels + c;
                    let cnt = cnt_buf[slot];
                    let has_msg = cnt > 0;
                    let agg_val = if !has_msg {
                        0.0
                    } else if spec.reduce_op == PropagateReduceOp::Mean {
                        acc_buf[slot] / (cnt as f32)
                    } else {
                        acc_buf[slot]
                    };
                    let upd_ctx = EvalContext {
                        u: v,
                        v,
                        nodes: nodes_ref,
                        edges: Some(&empty_edges),
                        edge_idx: 0,
                        edge_weight: 0.0,
                        edge_ts_ms: None,
                        states: &cur_states,
                        init_states: &spec.init_state,
                        channels,
                        cur_channel: c,
                        agg_val,
                        has_msg,
                        out_degrees: &out_degs,
                        in_degrees: &in_degs,
                        out_weight_sums: &out_wsums,
                        iter,
                    };
                    *out_slot = upd_prog.eval(&upd_ctx);
                }
            });

        let diff_sum: f64 = next_states
            .par_iter()
            .zip(cur_states.par_iter())
            .map(|(&a, &b)| state_l1_diff(a, b))
            .sum();
        residual = diff_sum as f32;
        std::mem::swap(&mut cur_states, &mut next_states);
        executed_iters = iter + 1;
        if residual <= spec.tol_l1 {
            break;
        }
    }

    Ok(PropagateResult {
        states: cur_states.into_column(),
        channels,
        iterations: executed_iters,
        residual_l1: residual,
    })
}
