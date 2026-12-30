//! Programmable feature-driven graph construction kernels (`build_from_kernel`, `map_edges_kernel`)
//! supporting `AllPairs`, `BucketBy`, `WindowBy`, `SharedFeatures`, and `SimHashLsh` candidate
//! pruning with zero per-node heap allocations in hot loops.

use std::sync::Arc;

use arrow_array::{ArrayRef, Float32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;
use tg_backend::{
    CompiledExpr, EdgeDirectionMode, EdgeFeatureTable, EdgeKernelSpec, EvalContext,
    NodeFeatureTable, TopKHeapWorkspace, update_row_topk_heap_inplace,
};
use tg_core::{CsrGraph, Error, Result};

pub(crate) mod blocks;
mod candidates;
mod index;
pub(crate) mod stream;
pub(crate) use candidates::build_candidate_rows_cpu;

/// Compile the predicate and score once. No expression parsing or schema
/// lookup occurs in the anchor by candidate loop.
pub fn prepare_edge_tile_cpu_rayon<'a>(
    nodes: &'a NodeFeatureTable,
    spec: &'a EdgeKernelSpec,
) -> Result<tg_backend::EdgeTile<'a>> {
    let rule = candidates::Rule::compile(nodes, spec)?;
    Ok(Box::new(move |start, count, workspace| {
        let end = start
            .checked_add(count)
            .filter(|&end| end <= nodes.num_nodes)
            .ok_or_else(|| Error::InvalidArgument("invalid CPU rule tile bounds".into()))?;
        score_rows_cpu_rayon(nodes.num_nodes, spec, workspace, |u, heap, len| {
            for v in start..end {
                if let Some(weight) = rule.score(u, v as u32) {
                    update_row_topk_heap_inplace(
                        spec.top_k,
                        heap,
                        len,
                        u as u32,
                        v as u32,
                        weight,
                        spec.threshold_tau,
                    );
                }
            }
            Ok(())
        })
    }))
}

fn score_rows_cpu_rayon(
    num_nodes: usize,
    spec: &EdgeKernelSpec,
    workspace: &mut TopKHeapWorkspace,
    visit: impl Fn(usize, &mut [tg_backend::NeighborCandidate], &mut u32) -> Result<()> + Sync,
) -> Result<()> {
    let start = workspace.start_node_id as usize;
    if start.saturating_add(workspace.num_anchor_nodes) > num_nodes
        || workspace.top_k != spec.top_k
        || spec.top_k == 0
    {
        return Err(Error::InvalidArgument(
            "invalid CPU rule tile bounds or top_k".into(),
        ));
    }
    let (entries, lengths) = workspace.row_slices_mut();
    entries
        .par_chunks_mut(spec.top_k)
        .zip(lengths.par_iter_mut())
        .enumerate()
        .try_for_each(|(local, (heap, len))| visit(start + local, heap, len))
}

#[inline]
fn eval_raw_pair(
    src_u: usize,
    dst_v: usize,
    nodes: &NodeFeatureTable,
    where_prog: Option<&CompiledExpr>,
    weight_prog: &CompiledExpr,
) -> Option<f32> {
    let ctx = EvalContext {
        u: src_u,
        v: dst_v,
        nodes: Some(nodes),
        edges: None,
        edge_idx: 0,
        edge_weight: 1.0,
        edge_ts_ms: None,
        states: &[],
        init_states: &[],
        channels: 1,
        cur_channel: 0,
        agg_val: 0.0,
        has_msg: false,
        out_degrees: &[],
        in_degrees: &[],
        out_weight_sums: &[],
        iter: 0,
    };
    if let Some(wp) = where_prog
        && wp.eval(&ctx) == 0.0
    {
        return None;
    }
    Some(weight_prog.eval(&ctx))
}

#[inline]
fn eval_pair_directed(
    row_owner_u: usize,
    cand_v: usize,
    dir: EdgeDirectionMode,
    nodes: &NodeFeatureTable,
    where_prog: Option<&CompiledExpr>,
    weight_prog: &CompiledExpr,
) -> Option<f32> {
    match dir {
        EdgeDirectionMode::Forward => {
            eval_raw_pair(row_owner_u, cand_v, nodes, where_prog, weight_prog)
        }
        EdgeDirectionMode::Reverse => {
            // Pair `(cand_v, row_owner_u)` emits reversed edge `row_owner_u -> cand_v`.
            eval_raw_pair(cand_v, row_owner_u, nodes, where_prog, weight_prog)
        }
        EdgeDirectionMode::Undirected => {
            let fwd = eval_raw_pair(row_owner_u, cand_v, nodes, where_prog, weight_prog);
            let rev = eval_raw_pair(cand_v, row_owner_u, nodes, where_prog, weight_prog);
            match (fwd, rev) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
    }
}

fn assemble_rows_to_csr(
    n: usize,
    mut rows: Vec<Vec<(u32, f32)>>,
    top_k: usize,
) -> Result<CsrGraph> {
    rows.par_iter_mut().for_each(|row| {
        row.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        row.dedup_by(|a, b| a.0 == b.0);
        if top_k > 0 && row.len() > top_k {
            row.select_nth_unstable_by(top_k, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            row.truncate(top_k);
            row.sort_unstable_by_key(|&(dst, _)| dst);
        }
    });

    let total_edges: usize = rows.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(total_edges);
    let mut weights = Vec::with_capacity(total_edges);
    indptr.push(0);
    for row in rows {
        for (dst, w) in row {
            indices.push(dst);
            weights.push(w);
        }
        indptr.push(indices.len() as i64);
    }
    CsrGraph::new(n, indptr, indices, weights)
}

/// Evaluate `edge_attrs` on surviving edges of `csr` and store the resulting Arrow `RecordBatch`.
pub fn attach_edge_attrs_cpu_rayon(
    csr: &mut CsrGraph,
    first_node: usize,
    nodes: Option<&NodeFeatureTable>,
    old_edges: Option<&EdgeFeatureTable>,
    attr_progs: &[(String, CompiledExpr)],
) -> Result<()> {
    if attr_progs.is_empty() {
        return Ok(());
    }
    let m = csr.num_edges();
    // One binary search per page handles runs of empty rows and hubs crossing
    // a page boundary. No O(E) edge-to-source array is needed.
    const PAGE: usize = 4096;
    let mut fields = Vec::with_capacity(attr_progs.len());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(attr_progs.len());
    for (col_name, prog) in attr_progs {
        fields.push(Field::new(col_name, DataType::Float32, false));
        let mut col_vals = Vec::new();
        col_vals
            .try_reserve_exact(m)
            .map_err(|e| tg_core::Error::Runtime(e.to_string()))?;
        col_vals.resize(m, 0.0_f32);
        col_vals
            .par_chunks_mut(PAGE)
            .enumerate()
            .for_each(|(i, out)| {
                let first = i * PAGE;
                let mut u = csr.indptr.partition_point(|&p| p <= first as i64) - 1;
                for (j, slot) in out.iter_mut().enumerate() {
                    let e_idx = first + j;
                    while csr.indptr[u + 1] <= e_idx as i64 {
                        u += 1;
                    }
                    let v = csr.indices[e_idx] as usize;
                    let w = csr.weights[e_idx];
                    let ts = csr.timestamps_ms.as_ref().map(|t| t[e_idx]);
                    let ctx = EvalContext {
                        u: first_node + u,
                        v,
                        nodes,
                        edges: old_edges,
                        edge_idx: e_idx,
                        edge_weight: w,
                        edge_ts_ms: ts,
                        states: &[],
                        init_states: &[],
                        channels: 1,
                        cur_channel: 0,
                        agg_val: 0.0,
                        has_msg: false,
                        out_degrees: &[],
                        in_degrees: &[],
                        out_weight_sums: &[],
                        iter: 0,
                    };
                    *slot = prog.eval(&ctx);
                }
            });
        arrays.push(Arc::new(Float32Array::from(col_vals)));
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?;
    csr.edge_properties = Some(batch);
    Ok(())
}

/// Two-stage candidate edge refinement over an existing [`CsrGraph`]: reweights, filters (`where_expr` & `threshold_tau`),
/// re-orients (`Forward`, `Reverse`, `Undirected`), applies per-vertex Top-$K$ pruning, and materializes new Arrow `edge_attrs`.
pub fn map_edges_kernel_cpu(
    csr: &CsrGraph,
    nodes: Option<&NodeFeatureTable>,
    spec: &EdgeKernelSpec,
) -> Result<CsrGraph> {
    let n = csr.num_nodes;
    if let Some(nt) = nodes
        && nt.num_nodes != n
    {
        return Err(Error::InvalidArgument(format!(
            "NodeFeatureTable num_nodes {} != graph num_nodes {}",
            nt.num_nodes, n
        )));
    }
    let inputs = spec.inputs(nodes, Some(csr))?;
    let edge_table = EdgeFeatureTable::project(
        csr.num_edges(),
        None,
        csr.edge_properties.as_ref(),
        Some(&inputs.edge_columns),
    )?;
    let where_prog = match &spec.where_expr {
        Some(e) => Some(CompiledExpr::compile(e, nodes, Some(&edge_table))?),
        None => None,
    };
    let weight_prog = CompiledExpr::compile(&spec.weight_expr, nodes, Some(&edge_table))?;
    let mut attr_progs = Vec::with_capacity(spec.edge_attrs.len());
    for (name, expr) in &spec.edge_attrs {
        attr_progs.push((
            name.clone(),
            CompiledExpr::compile(expr, nodes, Some(&edge_table))?,
        ));
    }

    let out_degs = &csr.degrees;
    let csc = inputs.in_degree.then(|| csr.incoming_csc()).transpose()?;
    let in_degrees = csc
        .as_ref()
        .map_or(&[][..], |index| index.in_degrees.as_slice());
    let mut out_wsums = vec![0.0_f32; if inputs.out_weight_sum { n } else { 0 }];
    for u in 0..out_wsums.len() {
        let s = csr.indptr[u] as usize;
        let e = csr.indptr[u + 1] as usize;
        out_wsums[u] = csr.weights[s..e].iter().sum();
    }

    let tau = spec.threshold_tau;
    let per_u_emits: Vec<Vec<(u32, u32, f32)>> = (0..n)
        .into_par_iter()
        .map(|u| {
            let s = csr.indptr[u] as usize;
            let e = csr.indptr[u + 1] as usize;
            let mut local_edges = Vec::new();
            for pos in s..e {
                let v = csr.indices[pos] as usize;
                let w_old = csr.weights[pos];
                let ts = csr.timestamps_ms.as_ref().map(|t| t[pos]);
                let ctx = EvalContext {
                    u,
                    v,
                    nodes,
                    edges: Some(&edge_table),
                    edge_idx: pos,
                    edge_weight: w_old,
                    edge_ts_ms: ts,
                    states: &[],
                    init_states: &[],
                    channels: 1,
                    cur_channel: 0,
                    agg_val: 0.0,
                    has_msg: false,
                    out_degrees: out_degs,
                    in_degrees,
                    out_weight_sums: &out_wsums,
                    iter: 0,
                };
                if let Some(ref wp) = where_prog
                    && wp.eval(&ctx) == 0.0
                {
                    continue;
                }
                let w_new = weight_prog.eval(&ctx);
                if !w_new.is_finite() || w_new < tau {
                    continue;
                }
                match spec.direction {
                    EdgeDirectionMode::Forward => local_edges.push((u as u32, v as u32, w_new)),
                    EdgeDirectionMode::Reverse => local_edges.push((v as u32, u as u32, w_new)),
                    EdgeDirectionMode::Undirected => {
                        local_edges.push((u as u32, v as u32, w_new));
                        local_edges.push((v as u32, u as u32, w_new));
                    }
                }
            }
            local_edges
        })
        .collect();

    let mut rows = vec![Vec::new(); n];
    for batch in per_u_emits {
        for (src, dst, w) in batch {
            if src != dst {
                rows[src as usize].push((dst, w));
            }
        }
    }
    let mut refined = assemble_rows_to_csr(n, rows, spec.top_k)?;
    if spec.direction == EdgeDirectionMode::Undirected {
        refined = refined.to_undirected()?;
    } else {
        refined.directed = true;
    }
    refined.node_names = csr
        .node_names
        .clone()
        .or_else(|| nodes.and_then(|nt| nt.node_names.clone()));
    refined.node_properties = csr.node_properties.clone();

    if !attr_progs.is_empty() {
        attach_edge_attrs_cpu_rayon(&mut refined, 0, nodes, None, &attr_progs)?;
    }
    Ok(refined)
}
