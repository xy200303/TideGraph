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

mod leiden;
pub(crate) use leiden::{
    build_coarsened_leiden_shards, execute_leiden_coarsen_shard, execute_leiden_intra_wcc_shard,
    execute_leiden_move_shard, execute_leiden_quality_shard,
};
use tg_backend::{EdgeKernelSpec, Engine, KernelExpr, NodeFeatureTable, PropagateSpec};
use tg_core::{Error, Result};

use crate::partitioner::GraphPartitionShard;
use crate::protocol::CsrTileWire;
use crate::wire::ShardVertexNeighborhood;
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
) -> Result<Vec<ShardVertexNeighborhood>> {
    use tg_core::workspace::staging;
    let start = shard.start_node;
    let m = shard.num_local_nodes;
    let end = start + m;
    let mut rows = staging::column(frontier.len())?;

    for &gid in frontier {
        let u = gid as usize;
        if u < start || u >= end {
            continue;
        }
        let local_u = u - start;
        let os = shard.out_indptr[local_u] as usize;
        let oe = shard.out_indptr[local_u + 1] as usize;
        let mut out_edges = staging::column(oe - os)?;
        for pos in os..oe {
            out_edges.push((shard.out_indices[pos], shard.out_weights[pos]));
        }

        let is = shard.in_indptr[local_u] as usize;
        let ie = shard.in_indptr[local_u + 1] as usize;
        let total_deg = ((oe - os) + (ie - is)) as u32;

        let mut in_edges = staging::column(if include_incoming { ie - is } else { 0 })?;
        if include_incoming && ie > is {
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
    Ok(rows)
}
