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
    let n = graph.num_nodes;
    let channels = spec.channels.max(1);
    if n == 0 {
        return Ok(PropagateResult {
            states: Vec::new(),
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

    let mut owned_nodes = spec.node_features.clone();
    if let Some(ref mut nt) = owned_nodes {
        if nt.num_nodes != n {
            return Err(Error::InvalidArgument(format!(
                "PropagateSpec node_features num_nodes {} != graph num_nodes {}",
                nt.num_nodes, n
            )));
        }
        nt.ensure_derived_caches()?;
    } else if let Some(ref rb) = graph.node_properties {
        owned_nodes = Some(tg_backend::NodeFeatureTable::from_arrow_batches(
            std::slice::from_ref(rb),
            None,
        )?);
    }
    let nodes_ref = owned_nodes.as_ref();

    let undir_holder: Option<CsrGraph> =
        if spec.direction == PropagateDirection::Undirected && graph.directed {
            Some(graph.to_undirected()?)
        } else {
            None
        };
    let work_csr: &CsrGraph = undir_holder.as_ref().unwrap_or(graph);

    let edge_table = EdgeFeatureTable::from_arrow_and_timestamps(
        work_csr.num_edges(),
        work_csr.timestamps_ms.as_deref(),
        work_csr.edge_properties.as_ref(),
    )?;

    let active_prog = match &spec.active_expr {
        Some(e) => Some(CompiledExpr::compile(e, nodes_ref, Some(&edge_table))?),
        None => None,
    };
    let msg_prog = CompiledExpr::compile(&spec.message_expr, nodes_ref, Some(&edge_table))?;
    let upd_prog = CompiledExpr::compile(&spec.update_expr, nodes_ref, Some(&edge_table))?;

    let csc = work_csr.incoming_csc();
    let out_degs = &work_csr.degrees;
    let in_degs = &csc.in_degrees;
    let out_wsums: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|u| {
            let s = work_csr.indptr[u] as usize;
            let e = work_csr.indptr[u + 1] as usize;
            work_csr.weights[s..e].iter().copied().sum()
        })
        .collect();

    let mut cur_states = spec.init_state.clone();
    let mut next_states = vec![0.0_f32; n * channels];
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

                    match spec.direction {
                        PropagateDirection::OutToIn => {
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
                        PropagateDirection::InToOut | PropagateDirection::Undirected => {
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
        states: cur_states,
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
    let n = catalog.num_nodes;
    let channels = spec.channels.max(1);
    if n == 0 {
        return Ok(PropagateResult {
            states: Vec::new(),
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
        let mem = catalog.materialize_in_memory()?;
        return compute_propagate_cpu_rayon(&mem, spec);
    }

    let mut owned_nodes = spec.node_features.clone();
    if let Some(ref mut nt) = owned_nodes {
        if nt.num_nodes != n {
            return Err(Error::InvalidArgument(format!(
                "PropagateSpec node_features num_nodes {} != graph num_nodes {}",
                nt.num_nodes, n
            )));
        }
        nt.ensure_derived_caches()?;
    }
    let nodes_ref = owned_nodes.as_ref();

    let empty_edges = EdgeFeatureTable::default();
    let active_prog = match &spec.active_expr {
        Some(e) => Some(CompiledExpr::compile(e, nodes_ref, Some(&empty_edges))?),
        None => None,
    };
    let msg_prog = CompiledExpr::compile(&spec.message_expr, nodes_ref, Some(&empty_edges))?;
    let upd_prog = CompiledExpr::compile(&spec.update_expr, nodes_ref, Some(&empty_edges))?;

    // Single lightweight pre-pass to gather vertex out-degrees, in-degrees, and out-weight sums:
    let mut out_degs = vec![0_u32; n];
    let mut in_degs = vec![0_u32; n];
    let mut out_wsums = vec![0.0_f32; n];
    catalog.stream_chunks_ping_pong(|chunk| {
        for local_u in 0..chunk.num_nodes {
            let u = chunk.start_node + local_u;
            let s = chunk.indptr[local_u] as usize;
            let e = chunk.indptr[local_u + 1] as usize;
            out_degs[u] = (e - s) as u32;
            let mut ws = 0.0_f32;
            for pos in s..e {
                in_degs[chunk.indices[pos] as usize] += 1;
                ws += chunk.weights[pos];
            }
            out_wsums[u] = ws;
        }
        Ok(())
    })?;

    let mut cur_states = spec.init_state.clone();
    let mut next_states = vec![0.0_f32; n * channels];
    let mut acc_buf = vec![spec.reduce_op.identity(); n * channels];
    let mut cnt_buf = vec![0_u32; n * channels];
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
                            edge_idx: 0,
                            edge_weight: w,
                            edge_ts_ms: None,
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
        states: cur_states,
        channels,
        iterations: executed_iters,
        residual_l1: residual,
    })
}
