//! Resident `BipartiteFeatureSet` projection-free Personalized PageRank kernel.

use rayon::prelude::*;
use tg_backend::{EntityAllReduceHook, ImplicitPprResult, ImplicitPprStats};
use tg_core::{BipartiteFeatureSet, Result, Workspace};

use super::{empty_node_result, init_seed_and_node_state, validate_params_and_seeds};

/// Compute Personalized PageRank directly over [`BipartiteFeatureSet`] without materializing
/// node-node edges, managing dynamic node and entity state through [`Workspace`].
pub fn compute_implicit_ppr(
    bipartite: &BipartiteFeatureSet,
    ws: &Workspace,
    seed_nodes: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    all_reduce_hook: Option<EntityAllReduceHook<'_>>,
) -> Result<ImplicitPprResult> {
    Ok(compute_implicit_ppr_with_stats(
        bipartite,
        ws,
        seed_nodes,
        alpha,
        max_iters,
        tol_l1,
        all_reduce_hook,
    )?
    .0)
}

/// Compute resident [`BipartiteFeatureSet`] Personalized PageRank and report workspace diagnostics.
pub fn compute_implicit_ppr_with_stats(
    bipartite: &BipartiteFeatureSet,
    ws: &Workspace,
    seed_nodes: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    mut all_reduce_hook: Option<EntityAllReduceHook<'_>>,
) -> Result<(ImplicitPprResult, ImplicitPprStats)> {
    validate_params_and_seeds(ws, bipartite.num_nodes, seed_nodes, alpha)?;
    if bipartite.num_nodes == 0 {
        return empty_node_result(ws, bipartite.num_entities);
    }

    let num_entities = bipartite.num_entities;
    let nnz = bipartite.indices.len();

    let (seed_vec, mut cur_x, mut next_x) =
        init_seed_and_node_state(ws, bipartite.num_nodes, seed_nodes)?;

    // Build `inv_entity_df` from a short-lived `u32` counter buffer and drop `entity_df`
    // before allocating `entity_z` so peak overlap never exceeds `12*N + 8*M` bytes.
    let mut entity_df = ws.alloc_filled::<u32>(num_entities, 0)?;
    {
        let df_slice = entity_df.as_mut_slice();
        for &eid in &bipartite.indices {
            df_slice[eid as usize] += 1;
        }
    }
    let df_growths = entity_df.growth_count();
    let mut inv_entity_df = ws.with_capacity::<f32>(num_entities)?;
    inv_entity_df.resize(num_entities, 0.0)?;
    for (out, &df) in inv_entity_df
        .as_mut_slice()
        .iter_mut()
        .zip(entity_df.as_slice().iter())
    {
        *out = if df > 0 { 1.0 / (df as f32) } else { 0.0 };
    }
    drop(entity_df);

    let mut entity_z = ws.alloc_filled::<f32>(num_entities, 0.0)?;

    // Pre-allocate one reusable `z_scaled` buffer only when average feature reuse >= 2
    // (`2 * M <= nnz`) and spare headroom permits without evicting caches; otherwise fuse
    // `z * inv_df` directly in gather, saving `4 * M` bytes and `M` dirty cache writes/round.
    let mut z_scaled = if num_entities > 0 && num_entities.saturating_mul(2) <= nnz {
        ws.try_alloc_spare::<f32>(num_entities, 0.0)?
    } else {
        None
    };
    let reused_z_scaled = z_scaled.is_some();

    let initial_growths = seed_vec.growth_count()
        + cur_x.growth_count()
        + next_x.growth_count()
        + df_growths
        + inv_entity_df.growth_count()
        + entity_z.growth_count()
        + z_scaled.as_ref().map_or(0, |b| b.growth_count());

    let sparse_local_clear = all_reduce_hook.is_none() && nnz.saturating_mul(4) < num_entities;
    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        ws.check_cancelled()?;
        if iter > 0 {
            let z_mut = entity_z.as_mut_slice();
            if sparse_local_clear {
                for &eid in &bipartite.indices {
                    z_mut[eid as usize] = 0.0;
                }
            } else {
                z_mut.fill(0.0);
            }
        }

        let mut dangling_mass = 0.0_f32;
        {
            let z_mut = entity_z.as_mut_slice();
            let cur_slice = cur_x.as_slice();
            let sums = &bipartite.node_weight_sums;
            let indptr = &bipartite.indptr;
            let indices = &bipartite.indices;
            let idf = &bipartite.idf_weights;
            for (u, &xu) in cur_slice.iter().enumerate() {
                if xu == 0.0 {
                    continue;
                }
                let du = sums[u];
                if du <= 0.0 {
                    dangling_mass += xu;
                    continue;
                }
                let scaled = xu / du;
                let s = indptr[u] as usize;
                let e = indptr[u + 1] as usize;
                for &eid in &indices[s..e] {
                    let e_idx = eid as usize;
                    z_mut[e_idx] += scaled * idf[e_idx];
                }
            }
        }

        if let Some(hook) = all_reduce_hook.as_deref_mut() {
            hook(entity_z.as_mut_slice())?;
            ws.check_cancelled()?;
        }

        let restart_base = 1.0 - alpha;
        let dangling_share = alpha * dangling_mass;
        let teleport_scale = restart_base + dangling_share;
        let seed_slice = seed_vec.as_slice();
        let cur_slice = cur_x.as_slice();
        let z_slice = entity_z.as_slice();
        let inv_slice = inv_entity_df.as_slice();
        let indptr = &bipartite.indptr;
        let indices = &bipartite.indices;

        residual = if let Some(ref mut zs_buf) = z_scaled {
            let zs_mut = zs_buf.as_mut_slice();
            for ((out_z, &z), &inv_df) in
                zs_mut.iter_mut().zip(z_slice.iter()).zip(inv_slice.iter())
            {
                *out_z = z * inv_df;
            }
            let zs_ref: &[f32] = zs_mut;
            next_x
                .as_mut_slice()
                .par_iter_mut()
                .enumerate()
                .map(|(u, out_val)| {
                    let s = indptr[u] as usize;
                    let e = indptr[u + 1] as usize;
                    let mut walk_sum = 0.0_f32;
                    for &eid in &indices[s..e] {
                        walk_sum += zs_ref[eid as usize];
                    }
                    let updated = teleport_scale * seed_slice[u] + alpha * walk_sum;
                    let diff = (updated - cur_slice[u]).abs();
                    *out_val = updated;
                    diff
                })
                .sum()
        } else {
            next_x
                .as_mut_slice()
                .par_iter_mut()
                .enumerate()
                .map(|(u, out_val)| {
                    let s = indptr[u] as usize;
                    let e = indptr[u + 1] as usize;
                    let mut walk_sum = 0.0_f32;
                    for &eid in &indices[s..e] {
                        let e_idx = eid as usize;
                        walk_sum += z_slice[e_idx] * inv_slice[e_idx];
                    }
                    let updated = teleport_scale * seed_slice[u] + alpha * walk_sum;
                    let diff = (updated - cur_slice[u]).abs();
                    *out_val = updated;
                    diff
                })
                .sum()
        };

        std::mem::swap(&mut cur_x, &mut next_x);
        executed_iters = iter + 1;
        if residual <= tol_l1 {
            break;
        }
    }

    let final_growths = seed_vec.growth_count()
        + cur_x.growth_count()
        + next_x.growth_count()
        + df_growths
        + inv_entity_df.growth_count()
        + entity_z.growth_count()
        + z_scaled.as_ref().map_or(0, |b| b.growth_count());

    drop(z_scaled);
    drop(inv_entity_df);
    drop(next_x);
    drop(seed_vec);

    ws.check_cancelled()?;
    Ok((
        ImplicitPprResult {
            node_scores: cur_x.into_result()?,
            entity_scores: entity_z.into_result()?,
            iterations: executed_iters,
            residual_l1: residual,
        },
        ImplicitPprStats {
            capacity_growths: final_growths,
            steady_state_growths: final_growths.saturating_sub(initial_growths),
            reused_z_scaled,
            shard_window_bytes: 0,
            double_buffered_shards: false,
        },
    ))
}
