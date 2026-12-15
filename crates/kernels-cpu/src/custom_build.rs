//! Programmable feature-driven graph construction kernels (`build_from_kernel`, `build_pairwise`,
//! `map_edges_kernel`) supporting `AllPairs`, `BucketBy`, `WindowBy`, `SharedFeatures`, and
//! `SimHashLsh` candidate pruning with zero per-node heap allocations in hot loops.

use std::sync::Arc;

use ahash::AHashMap;
use arrow_array::{ArrayRef, Float32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;
use tg_backend::{
    CandidateBlocking, CompiledExpr, EdgeDirectionMode, EdgeFeatureTable, EdgeKernelSpec,
    EvalContext, NeighborCandidate, NodeFeatureTable, TopKHeapWorkspace,
    update_row_topk_heap_inplace,
};
use tg_core::{CsrGraph, Error, Result};

type RowSliceChunk = (usize, Vec<Vec<(u32, f32)>>);

/// Evaluate `EdgeKernelSpec` across `anchor_start..anchor_start+anchor_count` $\times$
/// `incoming_start..incoming_start+incoming_count`, updating `workspace` Top-$K$ min-heaps in place.
pub fn custom_edge_kernel_tile_cpu_inplace(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    anchor_start: usize,
    anchor_count: usize,
    incoming_start: usize,
    incoming_count: usize,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if anchor_count == 0 || incoming_count == 0 {
        return Ok(());
    }
    let where_prog = match &spec.where_expr {
        Some(e) => Some(CompiledExpr::compile(e, Some(nodes), None)?),
        None => None,
    };
    let weight_prog = CompiledExpr::compile(&spec.weight_expr, Some(nodes), None)?;

    let top_k = workspace.top_k;
    let tau = spec.threshold_tau;
    let dir = spec.direction;
    let (entries, lengths) = workspace.row_slices_mut();

    entries
        .par_chunks_mut(top_k)
        .zip(lengths.par_iter_mut())
        .enumerate()
        .for_each(|(local_a, (row_heap, row_len))| {
            let u = anchor_start + local_a;
            let u_u32 = u as u32;
            for local_b in 0..incoming_count {
                let v = incoming_start + local_b;
                if u == v {
                    continue;
                }
                if let Some(w) =
                    eval_pair_directed(u, v, dir, nodes, where_prog.as_ref(), &weight_prog)
                    && w.is_finite()
                    && w >= tau
                {
                    update_row_topk_heap_inplace(top_k, row_heap, row_len, u_u32, v as u32, w, tau);
                }
            }
        });

    Ok(())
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

/// Full CPU graph builder supporting all 5 [`CandidateBlocking`] modes, unbounded (`top_k == 0`) or
/// bounded Top-$K$ pruning, directed/undirected orientation, and Arrow `edge_attrs` materialization.
pub fn build_from_kernel_cpu(nodes: &NodeFeatureTable, spec: &EdgeKernelSpec) -> Result<CsrGraph> {
    let n = nodes.num_nodes;
    if n == 0 {
        let mut g = CsrGraph::new(0, vec![0], Vec::new(), Vec::new())?;
        g.directed = spec.direction != EdgeDirectionMode::Undirected;
        return Ok(g);
    }

    let where_prog = match &spec.where_expr {
        Some(e) => Some(CompiledExpr::compile(e, Some(nodes), None)?),
        None => None,
    };
    let weight_prog = CompiledExpr::compile(&spec.weight_expr, Some(nodes), None)?;
    // Validate edge_attrs up front before doing pair work:
    let mut attr_progs = Vec::with_capacity(spec.edge_attrs.len());
    for (name, expr) in &spec.edge_attrs {
        attr_progs.push((
            name.clone(),
            CompiledExpr::compile(expr, Some(nodes), None)?,
        ));
    }

    let mut csr = match &spec.blocking {
        CandidateBlocking::AllPairs => {
            build_all_pairs_cpu(nodes, spec, where_prog.as_ref(), &weight_prog)?
        }
        CandidateBlocking::BucketBy { col } => {
            build_bucket_by_cpu(nodes, spec, col, where_prog.as_ref(), &weight_prog)?
        }
        CandidateBlocking::WindowBy {
            col,
            window,
            forward_only,
        } => build_window_by_cpu(
            nodes,
            spec,
            col,
            *window,
            *forward_only,
            where_prog.as_ref(),
            &weight_prog,
        )?,
        CandidateBlocking::SharedFeatures { min_shared } => build_shared_features_cpu(
            nodes,
            spec,
            (*min_shared).max(1),
            where_prog.as_ref(),
            &weight_prog,
        )?,
        CandidateBlocking::SimHashLsh {
            num_tables,
            bits_per_table,
            seed,
        } => build_simhash_lsh_cpu(
            nodes,
            spec,
            (*num_tables).max(1),
            (*bits_per_table).clamp(1, 24),
            *seed,
            where_prog.as_ref(),
            &weight_prog,
        )?,
    };

    if spec.direction == EdgeDirectionMode::Undirected {
        csr = csr.to_undirected()?;
    } else {
        csr.directed = true;
    }
    csr.node_names = nodes.node_names.clone();

    if !attr_progs.is_empty() {
        attach_computed_edge_attrs(&mut csr, Some(nodes), None, &attr_progs)?;
    }

    Ok(csr)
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

fn build_all_pairs_cpu(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    where_prog: Option<&CompiledExpr>,
    weight_prog: &CompiledExpr,
) -> Result<CsrGraph> {
    let n = nodes.num_nodes;
    let tau = spec.threshold_tau;
    let dir = spec.direction;

    if spec.top_k > 0 {
        let tile = spec.tile_nodes.max(1);
        let num_tiles = n.div_ceil(tile);
        let mut csr_tiles = Vec::with_capacity(num_tiles);
        for ta in 0..num_tiles {
            let a_start = ta * tile;
            let a_cnt = (a_start + tile).min(n) - a_start;
            let mut ws = TopKHeapWorkspace::new(a_start as u32, a_cnt, spec.top_k)?;
            for tb in 0..num_tiles {
                let b_start = tb * tile;
                let b_cnt = (b_start + tile).min(n) - b_start;
                custom_edge_kernel_tile_cpu_inplace(
                    nodes, spec, a_start, a_cnt, b_start, b_cnt, &mut ws,
                )?;
            }
            csr_tiles.push(ws.into_csr_tile()?);
        }
        return CsrGraph::concat_tiles(&csr_tiles);
    }

    // `top_k == 0`: retain all edges passing `where_expr` and `weight >= tau`.
    let rows: Vec<Vec<(u32, f32)>> = (0..n)
        .into_par_iter()
        .map(|u| {
            let mut row = Vec::new();
            for v in 0..n {
                if u == v {
                    continue;
                }
                if let Some(w) = eval_pair_directed(u, v, dir, nodes, where_prog, weight_prog)
                    && w.is_finite()
                    && w >= tau
                {
                    row.push((v as u32, w));
                }
            }
            row
        })
        .collect();
    assemble_rows_to_csr(n, rows, 0)
}

fn build_bucket_by_cpu(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    col: &str,
    where_prog: Option<&CompiledExpr>,
    weight_prog: &CompiledExpr,
) -> Result<CsrGraph> {
    let n = nodes.num_nodes;
    let mut buckets: AHashMap<i64, Vec<u32>> = AHashMap::new();
    let mut node_key = vec![0_i64; n];

    if let Some((_, ivals)) = nodes.find_i64_col(col) {
        for (u, &k) in ivals.iter().enumerate() {
            node_key[u] = k;
            buckets.entry(k).or_default().push(u as u32);
        }
    } else if let Some((_, fvals)) = nodes.find_f32_col(col) {
        for (u, &fv) in fvals.iter().enumerate() {
            let k = fv.to_bits() as i64;
            node_key[u] = k;
            buckets.entry(k).or_default().push(u as u32);
        }
    } else {
        return Err(Error::InvalidArgument(format!(
            "BucketBy column '{}' not found in NodeFeatureTable",
            col
        )));
    }

    let tau = spec.threshold_tau;
    let dir = spec.direction;
    let top_k = spec.top_k;

    let rows: Vec<Vec<(u32, f32)>> = (0..n)
        .into_par_iter()
        .map(|u| {
            let members = &buckets[&node_key[u]];
            eval_candidates_for_row(
                u,
                members.iter().copied(),
                top_k,
                tau,
                dir,
                nodes,
                where_prog,
                weight_prog,
            )
        })
        .collect();
    assemble_rows_to_csr(n, rows, top_k)
}

fn build_window_by_cpu(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    col: &str,
    window: f64,
    forward_only: bool,
    where_prog: Option<&CompiledExpr>,
    weight_prog: &CompiledExpr,
) -> Result<CsrGraph> {
    if window < 0.0 || !window.is_finite() {
        return Err(Error::InvalidArgument(
            "WindowBy window must be finite and >= 0".into(),
        ));
    }
    let n = nodes.num_nodes;
    let mut order: Vec<(f64, u32)> = Vec::with_capacity(n);
    if let Some((_, ivals)) = nodes.find_i64_col(col) {
        for (u, &v) in ivals.iter().enumerate() {
            order.push((v as f64, u as u32));
        }
    } else if let Some((_, fvals)) = nodes.find_f32_col(col) {
        for (u, &v) in fvals.iter().enumerate() {
            order.push((v as f64, u as u32));
        }
    } else {
        return Err(Error::InvalidArgument(format!(
            "WindowBy column '{}' not found in NodeFeatureTable",
            col
        )));
    }
    order.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let sorted_vals: Vec<f64> = order.iter().map(|&(val, _)| val).collect();
    let tau = spec.threshold_tau;
    let dir = spec.direction;
    let top_k = spec.top_k;

    // For `forward_only = true`:
    // - If `dir == Forward`, `u` pairs with later `v` (`val_u <= val_v <= val_u + window`).
    // - If `dir == Reverse`, pair `(earlier, later)` emits `later -> earlier`, so row owner `u` (later)
    //   looks backward in `[val_u - window, val_u]`.
    let look_backward_only = forward_only && dir == EdgeDirectionMode::Reverse;
    let look_forward_only = forward_only && dir == EdgeDirectionMode::Forward;

    let mut rows = vec![Vec::new(); n];
    let indexed_rows: Vec<(usize, Vec<(u32, f32)>)> = (0..n)
        .into_par_iter()
        .map(|pos| {
            let (val_u, gid_u) = order[pos];
            let u = gid_u as usize;
            let lo_val = if look_forward_only {
                val_u
            } else {
                val_u - window
            };
            let hi_val = if look_backward_only {
                val_u
            } else {
                val_u + window
            };
            let lo_idx = sorted_vals.partition_point(|&x| x < lo_val);
            let hi_idx = sorted_vals.partition_point(|&x| x <= hi_val);

            let cands = order[lo_idx..hi_idx].iter().filter_map(|&(val_v, gid_v)| {
                if gid_v == gid_u {
                    return None;
                }
                if look_forward_only && (val_v < val_u || (val_v == val_u && gid_v < gid_u)) {
                    return None;
                }
                if look_backward_only && (val_v > val_u || (val_v == val_u && gid_v > gid_u)) {
                    return None;
                }
                Some(gid_v)
            });

            let row =
                eval_candidates_for_row(u, cands, top_k, tau, dir, nodes, where_prog, weight_prog);
            (u, row)
        })
        .collect();

    for (u, r) in indexed_rows {
        rows[u] = r;
    }
    assemble_rows_to_csr(n, rows, top_k)
}

fn build_shared_features_cpu(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    min_shared: u32,
    where_prog: Option<&CompiledExpr>,
    weight_prog: &CompiledExpr,
) -> Result<CsrGraph> {
    let fs = nodes.sparse_features.as_ref().ok_or_else(|| {
        Error::InvalidArgument(
            "SharedFeatures blocking requires sparse_features attached to NodeFeatureTable".into(),
        )
    })?;
    let n = nodes.num_nodes;
    let mut inv_lists: Vec<Vec<u32>> = vec![Vec::new(); fs.num_entities];
    for u in 0..n {
        let s = fs.indptr[u] as usize;
        let e = fs.indptr[u + 1] as usize;
        for &eid in &fs.indices[s..e] {
            inv_lists[eid as usize].push(u as u32);
        }
    }

    let tau = spec.threshold_tau;
    let dir = spec.direction;
    let top_k = spec.top_k;

    // Chunk anchor nodes per Rayon task so `seen_epoch` & `counts` scratch buffers allocate once per chunk!
    let chunk_sz = 256_usize;
    let num_chunks = n.div_ceil(chunk_sz);
    let chunk_outputs: Vec<RowSliceChunk> = (0..num_chunks)
        .into_par_iter()
        .map(|cid| {
            let start = cid * chunk_sz;
            let end = (start + chunk_sz).min(n);
            let mut seen_epoch = vec![0_u32; n];
            let mut counts = vec![0_u32; n];
            let mut touched = Vec::with_capacity(256);
            let mut local_rows = Vec::with_capacity(end - start);
            let mut epoch = 1_u32;

            for u in start..end {
                touched.clear();
                let s = fs.indptr[u] as usize;
                let e = fs.indptr[u + 1] as usize;
                for &eid in &fs.indices[s..e] {
                    for &v_u32 in &inv_lists[eid as usize] {
                        let v = v_u32 as usize;
                        if v == u {
                            continue;
                        }
                        if seen_epoch[v] != epoch {
                            seen_epoch[v] = epoch;
                            counts[v] = 1;
                            touched.push(v_u32);
                        } else {
                            counts[v] += 1;
                        }
                    }
                }
                let cands = touched
                    .iter()
                    .copied()
                    .filter(|&v_u32| counts[v_u32 as usize] >= min_shared);
                local_rows.push(eval_candidates_for_row(
                    u,
                    cands,
                    top_k,
                    tau,
                    dir,
                    nodes,
                    where_prog,
                    weight_prog,
                ));
                epoch = epoch.wrapping_add(1).max(1);
                if epoch == 1 {
                    seen_epoch.fill(0);
                }
            }
            (start, local_rows)
        })
        .collect();

    let mut rows = vec![Vec::new(); n];
    for (start, part) in chunk_outputs {
        for (off, r) in part.into_iter().enumerate() {
            rows[start + off] = r;
        }
    }
    assemble_rows_to_csr(n, rows, top_k)
}

fn build_simhash_lsh_cpu(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    num_tables: usize,
    bits_per_table: usize,
    seed: u64,
    where_prog: Option<&CompiledExpr>,
    weight_prog: &CompiledExpr,
) -> Result<CsrGraph> {
    let (dim, vec_slice): (usize, &[f32]) = if let Some(ref nv) = nodes.norm_vectors {
        (nv.dim, nv.normalized_data.as_slice())
    } else if let Some((d, ref raw)) = nodes.raw_vectors {
        (d, raw.as_slice())
    } else {
        return Err(Error::InvalidArgument(
            "SimHashLsh blocking requires dense vectors attached to NodeFeatureTable".into(),
        ));
    };

    let n = nodes.num_nodes;
    let total_planes = num_tables * bits_per_table;
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut planes = Vec::with_capacity(total_planes * dim);
    for _ in 0..(total_planes * dim) {
        // SplitMix64 uniform [-1.0, 1.0]:
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = ((z >> 40) as f32) / ((1_u32 << 24) as f32);
        planes.push(unit * 2.0 - 1.0);
    }

    let planes_ref = planes.as_slice();
    let num_buckets_per_table = 1_usize << bits_per_table;
    let node_codes: Vec<u32> = (0..n)
        .into_par_iter()
        .flat_map_iter(|u| {
            let row = &vec_slice[(u * dim)..((u + 1) * dim)];
            (0..num_tables).map(move |t| {
                let mut code = 0_u32;
                for b in 0..bits_per_table {
                    let p_idx = (t * bits_per_table + b) * dim;
                    let plane = &planes_ref[p_idx..(p_idx + dim)];
                    let mut dot = 0.0_f32;
                    for (&x, &w) in row.iter().zip(plane.iter()) {
                        dot += x * w;
                    }
                    if dot >= 0.0 {
                        code |= 1_u32 << b;
                    }
                }
                code
            })
        })
        .collect();

    let mut tables: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); num_buckets_per_table]; num_tables];
    for u in 0..n {
        for t in 0..num_tables {
            let code = node_codes[u * num_tables + t] as usize;
            tables[t][code].push(u as u32);
        }
    }

    let tau = spec.threshold_tau;
    let dir = spec.direction;
    let top_k = spec.top_k;
    let chunk_sz = 256_usize;
    let num_chunks = n.div_ceil(chunk_sz);

    let chunk_outputs: Vec<RowSliceChunk> = (0..num_chunks)
        .into_par_iter()
        .map(|cid| {
            let start = cid * chunk_sz;
            let end = (start + chunk_sz).min(n);
            let mut seen_epoch = vec![0_u32; n];
            let mut cands_buf = Vec::with_capacity(256);
            let mut local_rows = Vec::with_capacity(end - start);
            let mut epoch = 1_u32;

            for u in start..end {
                cands_buf.clear();
                for t in 0..num_tables {
                    let code = node_codes[u * num_tables + t] as usize;
                    for &v_u32 in &tables[t][code] {
                        let v = v_u32 as usize;
                        if v != u && seen_epoch[v] != epoch {
                            seen_epoch[v] = epoch;
                            cands_buf.push(v_u32);
                        }
                    }
                }
                local_rows.push(eval_candidates_for_row(
                    u,
                    cands_buf.iter().copied(),
                    top_k,
                    tau,
                    dir,
                    nodes,
                    where_prog,
                    weight_prog,
                ));
                epoch = epoch.wrapping_add(1).max(1);
                if epoch == 1 {
                    seen_epoch.fill(0);
                }
            }
            (start, local_rows)
        })
        .collect();

    let mut rows = vec![Vec::new(); n];
    for (start, part) in chunk_outputs {
        for (off, r) in part.into_iter().enumerate() {
            rows[start + off] = r;
        }
    }
    assemble_rows_to_csr(n, rows, top_k)
}

#[allow(clippy::too_many_arguments)]
fn eval_candidates_for_row<I: Iterator<Item = u32>>(
    u: usize,
    cands: I,
    top_k: usize,
    tau: f32,
    dir: EdgeDirectionMode,
    nodes: &NodeFeatureTable,
    where_prog: Option<&CompiledExpr>,
    weight_prog: &CompiledExpr,
) -> Vec<(u32, f32)> {
    if top_k > 0 {
        let mut heap = vec![NeighborCandidate::default(); top_k];
        let mut len = 0_u32;
        let u_u32 = u as u32;
        for v_u32 in cands {
            let v = v_u32 as usize;
            if v == u {
                continue;
            }
            if let Some(w) = eval_pair_directed(u, v, dir, nodes, where_prog, weight_prog)
                && w.is_finite()
                && w >= tau
            {
                update_row_topk_heap_inplace(top_k, &mut heap, &mut len, u_u32, v_u32, w, tau);
            }
        }
        let kept = len as usize;
        let mut out: Vec<(u32, f32)> = heap[..kept]
            .iter()
            .map(|c| (c.dst_node_id, c.weight))
            .collect();
        out.sort_unstable_by_key(|&(dst, _)| dst);
        out
    } else {
        let mut out = Vec::new();
        for v_u32 in cands {
            let v = v_u32 as usize;
            if v == u {
                continue;
            }
            if let Some(w) = eval_pair_directed(u, v, dir, nodes, where_prog, weight_prog)
                && w.is_finite()
                && w >= tau
            {
                out.push((v_u32, w));
            }
        }
        out
    }
}

/// Evaluate `edge_attrs` on surviving edges of `csr` and store the resulting Arrow `RecordBatch`.
pub fn attach_computed_edge_attrs(
    csr: &mut CsrGraph,
    nodes: Option<&NodeFeatureTable>,
    old_edges: Option<&EdgeFeatureTable>,
    attr_progs: &[(String, CompiledExpr)],
) -> Result<()> {
    if attr_progs.is_empty() {
        return Ok(());
    }
    let m = csr.num_edges();
    let mut edge_srcs = vec![0_u32; m];
    for u in 0..csr.num_nodes {
        let s = csr.indptr[u] as usize;
        let e = csr.indptr[u + 1] as usize;
        for slot in &mut edge_srcs[s..e] {
            *slot = u as u32;
        }
    }

    let mut fields = Vec::with_capacity(attr_progs.len());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(attr_progs.len());
    for (col_name, prog) in attr_progs {
        fields.push(Field::new(col_name, DataType::Float32, false));
        let col_vals: Vec<f32> = (0..m)
            .into_par_iter()
            .map(|e_idx| {
                let u = edge_srcs[e_idx] as usize;
                let v = csr.indices[e_idx] as usize;
                let w = csr.weights[e_idx];
                let ts = csr.timestamps_ms.as_ref().map(|t| t[e_idx]);
                let ctx = EvalContext {
                    u,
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
                prog.eval(&ctx)
            })
            .collect();
        arrays.push(Arc::new(Float32Array::from(col_vals)));
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?;
    csr.edge_properties = Some(batch);
    Ok(())
}

/// Zero-allocation multi-core Rayon pairwise Top-$K$ builder taking any native Rust closure or
/// C99 / `@numba.cfunc` machine-code function pointer (`pair_fn(u, v) -> Option<f32>`).
pub fn build_pairwise_cpu_custom<F>(
    num_nodes: usize,
    top_k: usize,
    threshold_tau: f32,
    directed: bool,
    pair_fn: F,
) -> Result<CsrGraph>
where
    F: Fn(u32, u32) -> Option<f32> + Sync,
{
    if num_nodes == 0 {
        let mut g = CsrGraph::new(0, vec![0], Vec::new(), Vec::new())?;
        g.directed = directed;
        return Ok(g);
    }

    if top_k > 0 {
        let mut ws = TopKHeapWorkspace::new(0, num_nodes, top_k)?;
        let (entries, lengths) = ws.row_slices_mut();
        entries
            .par_chunks_mut(top_k)
            .zip(lengths.par_iter_mut())
            .enumerate()
            .for_each(|(u, (row_heap, row_len))| {
                let u_u32 = u as u32;
                for v in 0..num_nodes {
                    if u == v {
                        continue;
                    }
                    let v_u32 = v as u32;
                    let score = if directed {
                        pair_fn(u_u32, v_u32)
                    } else {
                        match (pair_fn(u_u32, v_u32), pair_fn(v_u32, u_u32)) {
                            (Some(a), Some(b)) => Some(a.max(b)),
                            (Some(a), None) => Some(a),
                            (None, Some(b)) => Some(b),
                            (None, None) => None,
                        }
                    };
                    if let Some(w) = score
                        && w.is_finite()
                        && w >= threshold_tau
                    {
                        update_row_topk_heap_inplace(
                            top_k,
                            row_heap,
                            row_len,
                            u_u32,
                            v_u32,
                            w,
                            threshold_tau,
                        );
                    }
                }
            });
        let mut csr = ws.into_csr_tile()?;
        if !directed {
            csr = csr.to_undirected()?;
        } else {
            csr.directed = true;
        }
        return Ok(csr);
    }

    let rows: Vec<Vec<(u32, f32)>> = (0..num_nodes)
        .into_par_iter()
        .map(|u| {
            let u_u32 = u as u32;
            let mut row = Vec::new();
            for v in 0..num_nodes {
                if u == v {
                    continue;
                }
                let v_u32 = v as u32;
                if let Some(w) = pair_fn(u_u32, v_u32)
                    && w.is_finite()
                    && w >= threshold_tau
                {
                    row.push((v_u32, w));
                }
            }
            row
        })
        .collect();
    let mut csr = assemble_rows_to_csr(num_nodes, rows, 0)?;
    if !directed {
        csr = csr.to_undirected()?;
    } else {
        csr.directed = true;
    }
    Ok(csr)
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
    let edge_table = EdgeFeatureTable::from_arrow_and_timestamps(
        csr.num_edges(),
        csr.timestamps_ms.as_deref(),
        csr.edge_properties.as_ref(),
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
    let csc = csr.incoming_csc();
    let mut out_wsums = vec![0.0_f32; n];
    for u in 0..n {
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
                    in_degrees: &csc.in_degrees,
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
        attach_computed_edge_attrs(&mut refined, nodes, None, &attr_progs)?;
    }
    Ok(refined)
}
