//! Out-of-core `DiskFeatureCatalog` shard-streamed projection-free Personalized PageRank kernel.

use std::sync::mpsc;
use std::thread;

use rayon::prelude::*;
use tg_backend::{EntityAllReduceHook, ImplicitPprResult, ImplicitPprStats};
use tg_core::{DiskFeatureCatalog, EntityTileShard, Result, Workspace};

use super::{empty_node_result, init_seed_and_node_state, validate_params_and_seeds};

fn stream_feature_shards<F>(
    catalog: &DiskFeatureCatalog,
    ws: &Workspace,
    double_buffered: bool,
    mut f: F,
) -> Result<()>
where
    F: FnMut(EntityTileShard) -> Result<()>,
{
    if !double_buffered || catalog.num_tiles <= 1 {
        for t_idx in 0..catalog.num_tiles {
            ws.check_cancelled()?;
            let shard = catalog.load_shard(t_idx)?;
            f(shard)?;
        }
        return Ok(());
    }

    let cat = catalog.clone();
    let cancel = ws.cancellation().clone();
    let num_tiles = cat.num_tiles;
    // Rendezvous channel bounds live in-flight tiles strictly to <= 2 (1 in consumer + 1 in IO).
    let (tx, rx) = mpsc::sync_channel::<Result<EntityTileShard>>(0);
    let producer = thread::spawn(move || {
        for t_idx in 0..num_tiles {
            if let Err(err) = cancel.check() {
                let _ = tx.send(Err(err));
                break;
            }
            let shard_res = cat.load_shard(t_idx);
            if tx.send(shard_res).is_err() {
                break;
            }
        }
    });

    let mut run_res = Ok(());
    for item in rx {
        if let Err(err) = ws.check_cancelled() {
            run_res = Err(err);
            break;
        }
        match item {
            Ok(shard) => {
                if let Err(e) = f(shard) {
                    run_res = Err(e);
                    break;
                }
            }
            Err(e) => {
                run_res = Err(e);
                break;
            }
        }
    }
    let _ = producer.join();
    run_res
}

/// Out-of-core projection-free Personalized PageRank streaming shards from [`DiskFeatureCatalog`]
/// without materializing either the full feature matrix or $O(N^2)$ edges.
pub fn compute_implicit_ppr_disk_sharded(
    catalog: &DiskFeatureCatalog,
    ws: &Workspace,
    seed_nodes: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    all_reduce_hook: Option<EntityAllReduceHook<'_>>,
) -> Result<ImplicitPprResult> {
    Ok(compute_implicit_ppr_disk_sharded_with_stats(
        catalog,
        ws,
        seed_nodes,
        alpha,
        max_iters,
        tol_l1,
        all_reduce_hook,
    )?
    .0)
}

/// Compute out-of-core [`DiskFeatureCatalog`] Personalized PageRank and report workspace diagnostics.
pub fn compute_implicit_ppr_disk_sharded_with_stats(
    catalog: &DiskFeatureCatalog,
    ws: &Workspace,
    seed_nodes: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    mut all_reduce_hook: Option<EntityAllReduceHook<'_>>,
) -> Result<(ImplicitPprResult, ImplicitPprStats)> {
    validate_params_and_seeds(ws, catalog.num_nodes, seed_nodes, alpha)?;
    if catalog.num_nodes == 0 {
        return empty_node_result(ws, catalog.num_entities);
    }

    let num_entities = catalog.num_entities;
    let nnz = catalog.total_incidences();

    let (seed_vec, mut cur_x, mut next_x) =
        init_seed_and_node_state(ws, catalog.num_nodes, seed_nodes)?;

    // Hold `entity_df` (`4*M` B) plus a zero-heap reservation for the future `entity_z` slot (`4*M` B)
    // before admitting shard decode windows so optional spare prefetch cannot steal `entity_z`'s slot.
    let mut entity_df = ws.alloc_filled::<u32>(num_entities, 0)?;
    let entity_z_slot = ws.lease_bytes(num_entities.saturating_mul(size_of::<f32>()))?;

    let single_tile_ipc = catalog.tile_read_bound(catalog.tile_nodes)?;
    let seq_window_bytes = single_tile_ipc.saturating_mul(2);
    let seq_lease = ws.lease_bytes(seq_window_bytes)?;
    let ping_pong_extra = if catalog.num_tiles > 1 && single_tile_ipc > 0 {
        ws.try_lease_spare_bytes(single_tile_ipc)?
    } else {
        None
    };
    let double_buffered_shards = ping_pong_extra.is_some();
    let shard_window_bytes =
        seq_lease.reserved_bytes() + ping_pong_extra.as_ref().map_or(0, |l| l.reserved_bytes());
    let lease_growths = usize::from(seq_window_bytes > 0) + usize::from(ping_pong_extra.is_some());

    stream_feature_shards(catalog, ws, double_buffered_shards, |shard| {
        let df_slice = entity_df.as_mut_slice();
        for &eid in &shard.indices {
            df_slice[eid as usize] += 1;
        }
        Ok(())
    })?;

    let df_growths = entity_df.growth_count();
    drop(entity_z_slot);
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
        + z_scaled.as_ref().map_or(0, |b| b.growth_count())
        + lease_growths;

    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        ws.check_cancelled()?;
        if iter > 0 {
            entity_z.as_mut_slice().fill(0.0);
        }
        let mut dangling_mass = 0.0_f32;

        // Half-step 1: Node -> Feature scatter streamed shard by shard
        {
            let cur_slice = cur_x.as_slice();
            let idf = catalog.idf_weights.as_slice();
            let z_mut = entity_z.as_mut_slice();
            stream_feature_shards(catalog, ws, double_buffered_shards, |shard| {
                let base_u = shard.start_node_id as usize;
                for local_u in 0..shard.num_nodes {
                    let u = base_u + local_u;
                    let xu = cur_slice[u];
                    if xu == 0.0 {
                        continue;
                    }
                    let du = shard.node_weight_sums[local_u];
                    if du <= 0.0 {
                        dangling_mass += xu;
                        continue;
                    }
                    let scaled = xu / du;
                    let s = shard.indptr[local_u] as usize;
                    let e = shard.indptr[local_u + 1] as usize;
                    for &eid in &shard.indices[s..e] {
                        let e_idx = eid as usize;
                        z_mut[e_idx] += scaled * idf[e_idx];
                    }
                }
                Ok(())
            })?;
        }

        if let Some(hook) = all_reduce_hook.as_deref_mut() {
            hook(entity_z.as_mut_slice())?;
            ws.check_cancelled()?;
        }

        let z_slice = entity_z.as_slice();
        let inv_slice = inv_entity_df.as_slice();
        if let Some(ref mut zs_buf) = z_scaled {
            for ((out_z, &z), &inv_df) in zs_buf
                .as_mut_slice()
                .iter_mut()
                .zip(z_slice.iter())
                .zip(inv_slice.iter())
            {
                *out_z = z * inv_df;
            }
        }

        let restart_base = 1.0 - alpha;
        let dangling_share = alpha * dangling_mass;
        let teleport_scale = restart_base + dangling_share;
        let mut iter_res = 0.0_f32;

        // Half-step 2: Feature -> Node gather streamed shard by shard
        {
            let cur_full = cur_x.as_slice();
            let seed_full = seed_vec.as_slice();
            let next_full = next_x.as_mut_slice();
            let zs_opt = z_scaled.as_deref();
            stream_feature_shards(catalog, ws, double_buffered_shards, |shard| {
                let base_u = shard.start_node_id as usize;
                let end_u = base_u + shard.num_nodes;
                let cur_slice = &cur_full[base_u..end_u];
                let seed_slice = &seed_full[base_u..end_u];
                let next_slice = &mut next_full[base_u..end_u];

                let shard_diff: f32 = if let Some(zs_ref) = zs_opt {
                    next_slice
                        .par_iter_mut()
                        .enumerate()
                        .map(|(local_u, out_val)| {
                            let s = shard.indptr[local_u] as usize;
                            let e = shard.indptr[local_u + 1] as usize;
                            let mut walk_sum = 0.0_f32;
                            for &eid in &shard.indices[s..e] {
                                walk_sum += zs_ref[eid as usize];
                            }
                            let updated = teleport_scale * seed_slice[local_u] + alpha * walk_sum;
                            let diff = (updated - cur_slice[local_u]).abs();
                            *out_val = updated;
                            diff
                        })
                        .sum()
                } else {
                    next_slice
                        .par_iter_mut()
                        .enumerate()
                        .map(|(local_u, out_val)| {
                            let s = shard.indptr[local_u] as usize;
                            let e = shard.indptr[local_u + 1] as usize;
                            let mut walk_sum = 0.0_f32;
                            for &eid in &shard.indices[s..e] {
                                let e_idx = eid as usize;
                                walk_sum += z_slice[e_idx] * inv_slice[e_idx];
                            }
                            let updated = teleport_scale * seed_slice[local_u] + alpha * walk_sum;
                            let diff = (updated - cur_slice[local_u]).abs();
                            *out_val = updated;
                            diff
                        })
                        .sum()
                };
                iter_res += shard_diff;
                Ok(())
            })?;
        }

        residual = iter_res;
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
        + z_scaled.as_ref().map_or(0, |b| b.growth_count())
        + lease_growths;

    drop(ping_pong_extra);
    drop(seq_lease);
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
            shard_window_bytes,
            double_buffered_shards,
        },
    ))
}
