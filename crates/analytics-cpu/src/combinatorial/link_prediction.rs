//! Parallel two-pointer topological link prediction (`compute_link_prediction_cpu_rayon`).

use crate::projection::SimpleUndirCsr;
use rayon::prelude::*;
use std::cmp::Ordering;
use tg_backend::LinkPredictionMetric;
use tg_core::{CsrGraph, Error, Result};

// ============================================================================
// 7. PARALLEL SORTED-CSR PAIRWISE LINK PREDICTION (`link_prediction`)
// ============================================================================

/// Evaluate neighborhood link-prediction scores (`CommonNeighbors`, `Jaccard`, `AdamicAdar`,
/// `ResourceAllocation`) across `pairs` in parallel over sorted simple undirected CSR rows.
pub fn compute_link_prediction_cpu_rayon(
    graph: &CsrGraph,
    pairs: &[(u32, u32)],
    metric: LinkPredictionMetric,
) -> Result<tg_core::ResultBuffer<f32>> {
    let n = graph.num_nodes;
    for &(u, v) in pairs {
        if (u as usize) >= n || (v as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "link_prediction pair ({}, {}) exceeds num_nodes {}",
                u, v, n
            )));
        }
    }
    if pairs.is_empty() {
        return Ok(Default::default());
    }

    let sym = SimpleUndirCsr::from_csr(graph, false)?;
    let ws = graph.workspace();
    let node_factor = match metric {
        LinkPredictionMetric::AdamicAdar => ws.collect((0..n).map(|w| {
            let d = sym.degree(w);
            if d > 1 { 1.0 / (d as f64).ln() } else { 0.0 }
        }))?,
        LinkPredictionMetric::ResourceAllocation => ws.collect((0..n).map(|w| {
            let d = sym.degree(w);
            if d > 0 { 1.0 / (d as f64) } else { 0.0 }
        }))?,
        LinkPredictionMetric::CommonNeighbors | LinkPredictionMetric::Jaccard => ws.buffer()?,
    };

    let mut scores = ws.alloc_filled(pairs.len(), 0f32)?;
    scores
        .par_iter_mut()
        .zip(pairs.par_iter())
        .for_each(|(out, &(u_u32, v_u32))| {
            let row_u = sym.neighbors(u_u32 as usize);
            let row_v = sym.neighbors(v_u32 as usize);
            if row_u.is_empty() || row_v.is_empty() {
                return;
            }
            let (mut i, mut j) = (0_usize, 0_usize);
            let mut common_cnt = 0_usize;
            let mut weighted_sum = 0.0_f64;

            while i < row_u.len() && j < row_v.len() {
                match row_u[i].cmp(&row_v[j]) {
                    Ordering::Equal => {
                        let w = row_u[i] as usize;
                        common_cnt += 1;
                        if !node_factor.is_empty() {
                            weighted_sum += node_factor[w];
                        }
                        i += 1;
                        j += 1;
                    }
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                }
            }

            *out = match metric {
                LinkPredictionMetric::CommonNeighbors => common_cnt as f32,
                LinkPredictionMetric::Jaccard => {
                    let union = row_u.len() + row_v.len() - common_cnt;
                    if union > 0 {
                        (common_cnt as f64 / union as f64) as f32
                    } else {
                        0.0
                    }
                }
                LinkPredictionMetric::AdamicAdar | LinkPredictionMetric::ResourceAllocation => {
                    weighted_sum as f32
                }
            }
        });

    scores.into_result()
}
