//! Worker-local $1/P$-partitioned shard execution kernels for extended distributed operators:
//! - `hits` (forward CSR Hub step paired with Pull CSC Authority step)
//! - `sssp` (non-negative weight check + active-frontier sparse edge relaxation)
//! - `k_core` (Montresor-De Pellegrini-Miorandi distributed $h$-index coreness convergence)
//! - `lpa` (synchronous weighted Label Propagation + distributed Modularity $Q$ reduction)
//! - `implicit_ppr` (2-step bipartite `Node -> Feature -> Node` scatter/gather without $O(N^2)$ projection)

pub(crate) mod bipartite;
pub(crate) mod neighbors;
pub(crate) mod paths;
pub(crate) mod propagate;
pub(crate) mod rank;
pub(crate) mod topk;
pub(crate) mod triangles;
pub(crate) mod wcc;

use ahash::AHashMap;
use rayon::prelude::*;
use tg_backend::{EdgeKernelSpec, Engine, KernelExpr, NodeFeatureTable, PropagateSpec};
use tg_core::{Error, Result};

use crate::partitioner::GraphPartitionShard;
use crate::protocol::CsrTileWire;
use crate::wire::{
    CoarsenedShardPart, DecodedLeidenMoveReq, LeidenLevelShard, LeidenQualityPart,
    ShardVertexNeighborhood,
};

mod symmetric;
pub(crate) use symmetric::LocalSymShard;

pub(crate) fn validate_nonneg_weights(shard: &GraphPartitionShard) -> Result<()> {
    for &w in &shard.out_weights {
        if w < 0.0 || !w.is_finite() {
            return Err(Error::InvalidArgument(
                "SSSP requires finite non-negative edge weights".into(),
            ));
        }
    }
    Ok(())
}

// ============================================================================
pub(crate) fn expr_uses_extra_edge_meta(expr: &KernelExpr) -> bool {
    match expr {
        KernelExpr::EdgeAttr { .. } | KernelExpr::EdgeTimestamp => true,
        KernelExpr::Let { value, body, .. } => {
            expr_uses_extra_edge_meta(value) || expr_uses_extra_edge_meta(body)
        }
        KernelExpr::Unary { arg, .. } => expr_uses_extra_edge_meta(arg),
        KernelExpr::Binary { lhs, rhs, .. } => {
            expr_uses_extra_edge_meta(lhs) || expr_uses_extra_edge_meta(rhs)
        }
        KernelExpr::Clamp { val, lo, hi } => {
            expr_uses_extra_edge_meta(val)
                || expr_uses_extra_edge_meta(lo)
                || expr_uses_extra_edge_meta(hi)
        }
        KernelExpr::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_uses_extra_edge_meta(cond)
                || expr_uses_extra_edge_meta(then_expr)
                || expr_uses_extra_edge_meta(else_expr)
        }
        _ => false,
    }
}

pub(crate) fn validate_distributed_propagate_spec(
    backend_name: &str,
    spec: &PropagateSpec,
) -> Result<()> {
    let uses_extra = spec
        .active_expr
        .as_ref()
        .is_some_and(expr_uses_extra_edge_meta)
        || expr_uses_extra_edge_meta(&spec.message_expr)
        || expr_uses_extra_edge_meta(&spec.update_expr);
    if uses_extra {
        return Err(Error::BackendUnsupported {
            backend: backend_name.to_string(),
            algorithm: "propagate".to_string(),
            reason: "distributed partitioned shards carry topological edge weights only; fold extra Arrow edge columns or timestamps via map_edges_kernel first, or run on Engine::Cpu / Engine::Gpu".into(),
        });
    }
    Ok(())
}

/// Evaluate a `1/P` anchor vertex slice `[anchor_start .. anchor_start + anchor_count)` of [`EdgeKernelSpec`]
/// on a worker using `local_engine` (GPU WGSL pipeline cache or multi-core CPU Rayon).
pub(crate) fn execute_build_custom_kernel_tile(
    local_engine: &Engine,
    anchor_start: usize,
    anchor_count: usize,
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
) -> Result<CsrTileWire> {
    let end = anchor_start
        .checked_add(anchor_count)
        .ok_or_else(|| Error::InvalidArgument("worker anchor interval overflow".into()))?;
    let csr = tg_runtime::build_rule_rows(local_engine, nodes, spec, anchor_start..end)?;
    Ok(CsrTileWire {
        num_nodes: csr.num_nodes,
        indptr: csr.indptr,
        indices: csr.indices,
        weights: csr.weights,
    })
}

pub(crate) use propagate::{LocalPropagateJob, propagate_shared};

// ============================================================================
// 9. CROSS-SHARD FRONTIER NEIGHBORHOOD LOOKUP (`OP_SHARD_NEIGHBORS`)
// ============================================================================

pub(crate) fn execute_shard_neighbors(
    shard: &GraphPartitionShard,
    include_incoming: bool,
    frontier: &[u32],
) -> Vec<ShardVertexNeighborhood> {
    let start = shard.start_node;
    let m = shard.num_local_nodes;
    let end = start + m;
    let mut rows = Vec::with_capacity(frontier.len());

    for &gid in frontier {
        let u = gid as usize;
        if u < start || u >= end {
            continue;
        }
        let local_u = u - start;
        let os = shard.out_indptr[local_u] as usize;
        let oe = shard.out_indptr[local_u + 1] as usize;
        let mut out_edges = Vec::with_capacity(oe - os);
        for pos in os..oe {
            out_edges.push((shard.out_indices[pos], shard.out_weights[pos]));
        }

        let is = shard.in_indptr[local_u] as usize;
        let ie = shard.in_indptr[local_u + 1] as usize;
        let total_deg = ((oe - os) + (ie - is)) as u32;

        let mut in_edges = Vec::new();
        if include_incoming && ie > is {
            in_edges.reserve(ie - is);
            for pos in is..ie {
                let mapped = shard.in_local_or_mirror_srcs[pos] as usize;
                let src_gid = if mapped < m {
                    (start + mapped) as u32
                } else {
                    shard.mirror_gids[mapped - m]
                };
                in_edges.push((src_gid, shard.in_raw_weights[pos]));
            }
        }

        rows.push(ShardVertexNeighborhood {
            vid: gid,
            total_deg,
            out_edges,
            in_edges,
        });
    }
    rows
}

// ============================================================================
// 10. MULTI-LEVEL COARSENING DISTRIBUTED LEIDEN (`OP_LEIDEN_*`)
// ============================================================================

impl LeidenLevelShard {
    pub(crate) fn from_local_sym(sym: &LocalSymShard) -> Self {
        Self {
            start_node: sym.start_node,
            num_local_nodes: sym.num_local_nodes,
            mod_indptr: sym.mod_indptr.clone(),
            mod_indices: sym.mod_indices.clone(),
            mod_weights: sym.mod_weights.clone(),
            mod_self_loops: sym.mod_self_loops.clone(),
            mod_node_strengths: sym.mod_node_strengths.clone(),
            node_sizes: vec![1.0_f64; sym.num_local_nodes],
            local_total_weight: sym.mod_local_total_weight,
        }
    }
}

pub(crate) fn execute_leiden_move_shard(
    lsh: &LeidenLevelShard,
    req: &DecodedLeidenMoveReq,
) -> (Vec<u32>, u64) {
    let n = req.labels.len();
    let m = lsh.num_local_nodes;
    let start = lsh.start_node;
    let cmod = req.color_mod.max(1);
    let mut labels = req.labels.clone();
    let mut comm_mass = req.comm_mass.clone();

    let mut acc_weight = vec![0.0_f64; n];
    let mut acc_stamp = vec![0_u32; n];
    let mut touched = Vec::<u32>::with_capacity(64);
    let mut epoch = 0_u32;
    let mut moved = 0_u64;

    for local_u in 0..m {
        let u = start + local_u;
        let color = ((u as u32).wrapping_mul(2_654_435_761)) >> 28;
        if cmod > 1 && (color % cmod) != req.color_bucket {
            continue;
        }
        let s = lsh.mod_indptr[local_u];
        let e = lsh.mod_indptr[local_u + 1];
        if s == e {
            continue;
        }

        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            acc_stamp.fill(0);
            epoch = 1;
        }
        touched.clear();

        let old_c = labels[u];
        let mu = if req.is_cpm {
            lsh.node_sizes[local_u]
        } else {
            lsh.mod_node_strengths[local_u]
        };

        acc_stamp[old_c as usize] = epoch;
        acc_weight[old_c as usize] = 0.0;
        touched.push(old_c);

        for pos in s..e {
            let v = lsh.mod_indices[pos] as usize;
            let cv = labels[v];
            let cv_idx = cv as usize;
            if acc_stamp[cv_idx] != epoch {
                acc_stamp[cv_idx] = epoch;
                acc_weight[cv_idx] = lsh.mod_weights[pos];
                touched.push(cv);
            } else {
                acc_weight[cv_idx] += lsh.mod_weights[pos];
            }
        }

        comm_mass[old_c as usize] -= mu;
        let base_gain =
            acc_weight[old_c as usize] - req.penalty_scale * mu * comm_mass[old_c as usize];

        let mut best_c = old_c;
        let mut best_delta = 0.0_f64;

        for &cand_c in &touched {
            if cand_c == old_c {
                continue;
            }
            let gain =
                acc_weight[cand_c as usize] - req.penalty_scale * mu * comm_mass[cand_c as usize];
            let delta = gain - base_gain;
            if delta > best_delta + 1e-12
                || ((delta - best_delta).abs() <= 1e-12 && cand_c < best_c)
            {
                best_delta = delta;
                best_c = cand_c;
            }
        }

        labels[u] = best_c;
        comm_mass[best_c as usize] += mu;
        if best_c != old_c {
            moved += 1;
        }
    }

    (labels[start..(start + m)].to_vec(), moved)
}

pub(crate) fn execute_leiden_intra_wcc_shard(
    lsh: &LeidenLevelShard,
    comm_labels: &[u32],
    comp_labels: &[u32],
) -> Vec<(u32, u32)> {
    let mut proposals = Vec::new();
    for local_u in 0..lsh.num_local_nodes {
        let u = lsh.start_node + local_u;
        let cu = comm_labels[u];
        let lu = comp_labels[u];
        let s = lsh.mod_indptr[local_u];
        let e = lsh.mod_indptr[local_u + 1];
        for &v_u32 in &lsh.mod_indices[s..e] {
            let v = v_u32 as usize;
            if comm_labels[v] != cu {
                continue;
            }
            let lv = comp_labels[v];
            if lu < lv {
                proposals.push((v_u32, lu));
            } else if lv < lu {
                proposals.push((u as u32, lv));
            }
        }
    }
    proposals
}

pub(crate) fn execute_leiden_coarsen_shard(
    lsh: &LeidenLevelShard,
    num_comm: usize,
    labels: &[u32],
) -> CoarsenedShardPart {
    let mut self_loops = vec![0.0_f64; num_comm];
    let mut super_sizes = vec![0.0_f64; num_comm];
    let mut edge_agg: AHashMap<(u32, u32), f64> = AHashMap::new();

    for local_u in 0..lsh.num_local_nodes {
        let u = lsh.start_node + local_u;
        let cu = labels[u];
        let cu_idx = cu as usize;
        self_loops[cu_idx] += lsh.mod_self_loops[local_u];
        super_sizes[cu_idx] += lsh.node_sizes[local_u];

        let s = lsh.mod_indptr[local_u];
        let e = lsh.mod_indptr[local_u + 1];
        for pos in s..e {
            let cv = labels[lsh.mod_indices[pos] as usize];
            let w = lsh.mod_weights[pos];
            if cu == cv {
                self_loops[cu_idx] += w;
            } else {
                *edge_agg.entry((cu, cv)).or_insert(0.0) += w;
            }
        }
    }

    let mut super_edges: Vec<(u32, u32, f64)> =
        edge_agg.into_iter().map(|((u, v), w)| (u, v, w)).collect();
    super_edges.sort_unstable_by_key(|&(u, v, _)| (u, v));
    (self_loops, super_sizes, super_edges)
}

pub(crate) fn execute_leiden_quality_shard(
    lsh: &LeidenLevelShard,
    num_comm: usize,
    labels: &[u32],
) -> LeidenQualityPart {
    let mut internal_w = vec![0.0_f64; num_comm];
    let mut tot_strength = vec![0.0_f64; num_comm];
    let mut tot_size = vec![0.0_f64; num_comm];

    for local_u in 0..lsh.num_local_nodes {
        let u = lsh.start_node + local_u;
        let cu = labels[u] as usize;
        tot_strength[cu] += lsh.mod_node_strengths[local_u];
        tot_size[cu] += lsh.node_sizes[local_u];
        internal_w[cu] += lsh.mod_self_loops[local_u];

        let s = lsh.mod_indptr[local_u];
        let e = lsh.mod_indptr[local_u + 1];
        for pos in s..e {
            let cv = labels[lsh.mod_indices[pos] as usize] as usize;
            if cu == cv {
                internal_w[cu] += lsh.mod_weights[pos];
            }
        }
    }
    (internal_w, tot_strength, tot_size, lsh.local_total_weight)
}

pub(crate) fn build_coarsened_leiden_shards(
    num_comm: usize,
    world_size: usize,
    parts: Vec<CoarsenedShardPart>,
) -> Vec<LeidenLevelShard> {
    let mut self_loops = vec![0.0_f64; num_comm];
    let mut super_sizes = vec![0.0_f64; num_comm];
    let mut super_adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); num_comm];

    for (sl, sz, edges) in parts {
        for c in 0..num_comm {
            self_loops[c] += sl[c];
            super_sizes[c] += sz[c];
        }
        for (cu, cv, w) in edges {
            super_adj[cu as usize].push((cv, w));
        }
    }

    super_adj.par_iter_mut().for_each(|adj| {
        adj.sort_unstable_by_key(|&(nbr, _)| nbr);
        let mut write = 0_usize;
        for read in 0..adj.len() {
            if write > 0 && adj[write - 1].0 == adj[read].0 {
                adj[write - 1].1 += adj[read].1;
            } else {
                adj[write] = adj[read];
                write += 1;
            }
        }
        adj.truncate(write);
    });

    let chunk = if num_comm == 0 {
        1
    } else {
        num_comm.div_ceil(world_size.max(1)).max(1)
    };
    let mut shards = Vec::with_capacity(world_size);
    for rank in 0..world_size {
        let start = (rank * chunk).min(num_comm);
        let end = ((rank + 1) * chunk).min(num_comm);
        let m = end - start;
        let nnz: usize = super_adj[start..end].iter().map(Vec::len).sum();
        let mut mod_indptr = Vec::with_capacity(m + 1);
        mod_indptr.push(0_usize);
        let mut mod_indices = Vec::with_capacity(nnz);
        let mut mod_weights = Vec::with_capacity(nnz);
        let mut mod_node_strengths = Vec::with_capacity(m);
        let mut local_total_weight = 0.0_f64;

        for c in start..end {
            let mut st = self_loops[c];
            for &(nbr, w) in &super_adj[c] {
                mod_indices.push(nbr);
                mod_weights.push(w);
                st += w;
            }
            mod_indptr.push(mod_indices.len());
            mod_node_strengths.push(st);
            local_total_weight += st;
        }

        shards.push(LeidenLevelShard {
            start_node: start,
            num_local_nodes: m,
            mod_indptr,
            mod_indices,
            mod_weights,
            mod_self_loops: self_loops[start..end].to_vec(),
            mod_node_strengths,
            node_sizes: super_sizes[start..end].to_vec(),
            local_total_weight,
        });
    }
    shards
}
