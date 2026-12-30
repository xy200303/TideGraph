//! Programmable feature-driven graph construction kernels (`build_from_kernel`, `map_edges_kernel`)
//! supporting `AllPairs`, `BucketBy`, `WindowBy`, `SharedFeatures`, and `SimHashLsh` candidate
//! pruning with zero per-node heap allocations in hot loops.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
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
    ws: &tg_core::Workspace,
    n: usize,
    edges: &mut [(u32, u32, f32)],
    top_k: usize,
) -> Result<CsrGraph> {
    // A single sorted stream works for both forward and reversed emissions.
    edges.par_sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.total_cmp(&a.2))
    });
    let mut indptr = ws.with_capacity(n + 1)?;
    indptr.push(0i64)?;
    let mut start = 0;
    let mut kept = 0;
    for src in 0..n {
        let mut last = None;
        let first = kept;
        while start < edges.len() && edges[start].0 as usize == src {
            let entry = edges[start];
            if last != Some(entry.1) {
                edges[kept] = entry;
                last = Some(entry.1);
                kept += 1;
            }
            start += 1;
        }
        if top_k != 0 && kept - first > top_k {
            edges[first..kept].select_nth_unstable_by(top_k, |a, b| {
                b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1))
            });
            kept = first + top_k;
            edges[first..kept].sort_unstable_by_key(|edge| edge.1);
        }
        indptr.push(kept as i64)?;
    }
    let indices = ws.collect(edges[..kept].iter().map(|e| e.1))?;
    let weights = ws.collect(edges[..kept].iter().map(|e| e.2))?;
    CsrGraph::new(
        n,
        indptr.into_column(),
        indices.into_column(),
        weights.into_column(),
    )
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
    let ws = csr.workspace();
    let mut fields = ws.with_capacity(attr_progs.len())?;
    let mut arrays = ws.with_capacity::<ArrayRef>(attr_progs.len())?;
    for (col_name, prog) in attr_progs {
        fields.push(Field::new(col_name, DataType::Float32, false))?;
        let mut col_vals = ws.alloc_filled(m, 0f32)?;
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
        arrays.push(Arc::new(col_vals.into_result()?.into_arrow()))?;
    }
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(fields.into_column())),
        arrays.into_column(),
    )?;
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
    let ws = csr.workspace();
    let mut attr_progs = ws.with_capacity(spec.edge_attrs.len())?;
    for (name, expr) in &spec.edge_attrs {
        attr_progs.push((
            name.clone(),
            CompiledExpr::compile(expr, nodes, Some(&edge_table))?,
        ))?;
    }

    let out_degs = &csr.degrees;
    let csc = inputs.in_degree.then(|| csr.incoming_csc()).transpose()?;
    let in_degrees = csc
        .as_ref()
        .map_or(&[][..], |index| index.in_degrees.as_slice());
    let mut out_wsums = ws.alloc_filled(if inputs.out_weight_sum { n } else { 0 }, 0f32)?;
    for u in 0..out_wsums.len() {
        let s = csr.indptr[u] as usize;
        let e = csr.indptr[u + 1] as usize;
        out_wsums[u] = csr.weights[s..e].iter().sum();
    }

    let tau = spec.threshold_tau;
    let stride = if spec.direction == EdgeDirectionMode::Undirected {
        2
    } else {
        1
    };
    let slots = csr
        .num_edges()
        .checked_mul(stride)
        .ok_or_else(|| Error::InvalidArgument("edge count overflow".into()))?;
    let mut edges = ws.alloc_filled(slots, (0u32, 0u32, 0f32))?;
    edges
        .par_chunks_mut(1024 * stride)
        .enumerate()
        .for_each(|(block, chunk)| {
            let first = 1024 * block;
            let mut u = csr.indptr.partition_point(|&p| p <= first as i64) - 1;
            for (i, pair) in chunk.chunks_mut(stride).enumerate() {
                let pos = first + i;
                while csr.indptr[u + 1] <= pos as i64 {
                    u += 1;
                }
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
                    EdgeDirectionMode::Forward => pair[0] = (u as u32, v as u32, w_new),
                    EdgeDirectionMode::Reverse => pair[0] = (v as u32, u as u32, w_new),
                    EdgeDirectionMode::Undirected => {
                        pair[0] = (u as u32, v as u32, w_new);
                        pair[1] = (v as u32, u as u32, w_new);
                    }
                }
            }
        });
    edges.retain(|&(src, dst, _)| src != dst);
    let mut refined = assemble_rows_to_csr(&ws, n, &mut edges, spec.top_k)?;
    drop(edges);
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
