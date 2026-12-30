//! Maximum-weight general-graph matching entry point (`compute_max_weight_matching_cpu`).

use super::blossom::{BlossomSolver, NONE};
use crate::projection::SimpleUndirCsr;
use tg_backend::MatchingResult;
use tg_core::{CsrGraph, Result};

/// Edmonds Blossom maximum-weight general-graph matching (`max_cardinality == false` maximizes
/// total weight; `max_cardinality == true` maximizes weight among maximum-cardinality matchings).
pub fn compute_max_weight_matching_cpu(
    graph: &CsrGraph,
    max_cardinality: bool,
) -> Result<MatchingResult> {
    let sym = SimpleUndirCsr::from_csr(graph, true)?;
    let n = sym.num_nodes;
    let ws = graph.workspace();
    if n <= 1 {
        return Ok(MatchingResult {
            total_weight: 0.0,
            pairs: Default::default(),
        });
    }

    // Extract canonical undirected edges (`u < v`) and compact non-isolated vertices to `0..n_act`:
    let mut raw_edges = ws.with_capacity(sym.indices.len() / 2)?;
    let mut active_map = ws.alloc_filled(n, NONE)?;
    let mut orig_ids = ws.with_capacity(n)?;

    for u in 0..n {
        let u_u32 = u as u32;
        let (nbrs, wts) = sym.row(u);
        for (&v_u32, &w) in nbrs.iter().zip(wts.iter()) {
            if u_u32 < v_u32 && (max_cardinality || w > 0.0) {
                if active_map[u] == NONE {
                    active_map[u] = orig_ids.len();
                    orig_ids.push(u_u32)?;
                }
                let v = v_u32 as usize;
                if active_map[v] == NONE {
                    active_map[v] = orig_ids.len();
                    orig_ids.push(v_u32)?;
                }
                raw_edges.push((u_u32, v_u32, w))?;
            }
        }
    }

    if raw_edges.is_empty() {
        return Ok(MatchingResult {
            total_weight: 0.0,
            pairs: Default::default(),
        });
    }

    let solver_edges = ws.collect(
        raw_edges
            .iter()
            .map(|&(u, v, w)| (active_map[u as usize], active_map[v as usize], w as f64)),
    )?;

    let solver = BlossomSolver::new(&ws, orig_ids.len(), &solver_edges, max_cardinality)?;
    let mate = solver.solve()?;

    let mut pairs = ws.with_capacity(orig_ids.len() / 2)?;
    let mut total_weight = 0.0_f64;
    for (act_u, &mp) in mate.iter().enumerate() {
        if mp != NONE {
            let edge_idx = mp >> 1;
            let (ou, ov, ow) = raw_edges[edge_idx];
            let my_orig = orig_ids[act_u];
            let other_orig = if my_orig == ou { ov } else { ou };
            if my_orig < other_orig && (max_cardinality || ow > 0.0) {
                pairs.push((my_orig, other_orig, ow))?;
                total_weight += ow as f64;
            }
        }
    }
    pairs.sort_unstable_by_key(|&(u, v, _)| (u, v));

    Ok(MatchingResult {
        total_weight,
        pairs: pairs.into_column(),
    })
}
