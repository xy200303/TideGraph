//! Parallel pull from an in-memory incoming index.
use rayon::prelude::*;
use tg_backend::{PageRankParams, PageRankResult};
use tg_core::{CsrGraph, Error, Result, WorkspaceLease};

pub(super) fn pagerank_pull_cpu_rayon(
    graph: &CsrGraph,
    PageRankParams {
        alpha,
        max_iters,
        tol_l1,
    }: PageRankParams,
    seeds: Option<&[u32]>,
) -> Result<PageRankResult> {
    if graph.weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err(Error::InvalidArgument(
            "PageRank requires finite non-negative weights".into(),
        ));
    }
    let n = graph.num_nodes;
    let edges = graph.num_edges();
    let per_node = size_of::<f64>() + (2 + usize::from(seeds.is_some())) * size_of::<f32>();
    let bytes = n
        .checked_mul(per_node)
        .and_then(|v| v.checked_add(edges.checked_mul(size_of::<f32>())?))
        .ok_or_else(|| Error::InvalidArgument("rank workspace overflow".into()))?;
    let (csc, grant) = graph.incoming_csc_with_workspace(bytes)?;
    let mut group = WorkspaceLease::from(grant);
    let mut scores = [group.filled(n, 0f32)?, group.filled(n, 0f32)?];
    let mut out_weight_sums = group.filled(n, 0f64)?;
    let mut normalized = group.filled(edges, 0f32)?;
    let mut restart = seeds.map(|_| group.filled(n, 0f32)).transpose()?;
    let teleport_vec = seeds.zip(restart.as_deref_mut()).map(|(seeds, weights)| {
        for &sid in seeds {
            out_weight_sums[sid as usize] += 1.0;
        }
        for (value, &count) in weights.iter_mut().zip(out_weight_sums.iter()) {
            *value = (count / seeds.len() as f64) as f32;
        }
        scores[0].copy_from_slice(weights);
        &*weights
    });
    out_weight_sums
        .par_iter_mut()
        .enumerate()
        .for_each(|(u, sum)| {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            *sum = graph.weights[s..e].iter().copied().map(f64::from).sum();
        });
    normalized
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, normalized)| {
            let denom = out_weight_sums[csc.srcs[i] as usize];
            if denom > 0.0 {
                *normalized = (f64::from(graph.weights[csc.edge_ids[i]]) / denom) as f32;
            }
        });
    let inv_n = 1.0 / n as f32;
    if teleport_vec.is_none() {
        scores[0].fill(inv_n);
    }
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters {
        let [cur_pr, next_pr] = &mut scores;
        let dangling_sum: f64 = cur_pr
            .par_iter()
            .zip(out_weight_sums.par_iter())
            .map(|(&pr, &w_sum)| if w_sum <= 0.0 { pr as f64 } else { 0.0 })
            .sum();

        let alpha_f64 = alpha as f64;
        let restart_mass = (1.0 - alpha_f64) + alpha_f64 * dangling_sum;

        let res_f64: f64 = next_pr
            .par_iter_mut()
            .enumerate()
            .map(|(v, dst_slot)| {
                let s = csc.indptr[v];
                let e = csc.indptr[v + 1];
                let mut incoming = 0.0_f64;
                for pos in s..e {
                    incoming += (cur_pr[csc.srcs[pos] as usize] as f64) * (normalized[pos] as f64);
                }
                let base_t = match &teleport_vec {
                    Some(tv) => restart_mass * (tv[v] as f64),
                    None => restart_mass * (inv_n as f64),
                };
                let val = (base_t + alpha_f64 * incoming) as f32;
                let diff = ((val as f64) - (cur_pr[v] as f64)).abs();
                *dst_slot = val;
                diff
            })
            .sum();
        residual = res_f64 as f32;

        scores.swap(0, 1);
        iterations = iter + 1;
        if residual <= tol_l1 {
            break;
        }
    }

    let [current, _] = scores;
    Ok(PageRankResult {
        scores: current.into_result()?,
        iterations,
        residual_l1: residual,
    })
}
