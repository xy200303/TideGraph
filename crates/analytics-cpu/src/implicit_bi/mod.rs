//! Projection-free bipartite Personalized PageRank (`Node -> Feature -> Node`) over
//! [`tg_core::BipartiteFeatureSet`] and [`tg_core::DiskFeatureCatalog`].

mod disk;
mod resident;
#[cfg(test)]
mod tests;

pub use disk::{compute_implicit_ppr_disk_sharded, compute_implicit_ppr_disk_sharded_with_stats};
pub use resident::{compute_implicit_ppr, compute_implicit_ppr_with_stats};
pub use tg_backend::{EntityAllReduceHook, ImplicitPprResult, ImplicitPprStats};

use tg_core::{Error, Result, Workspace, WorkspaceBuffer};

pub(super) fn validate_params_and_seeds(
    ws: &Workspace,
    num_nodes: usize,
    seed_nodes: &[u32],
    alpha: f32,
) -> Result<()> {
    ws.check_cancelled()?;
    if !(0.0..1.0).contains(&alpha) {
        return Err(Error::InvalidArgument(format!(
            "damping factor alpha {} must lie in [0.0, 1.0)",
            alpha
        )));
    }
    if seed_nodes.is_empty() {
        return Err(Error::InvalidArgument("seed_nodes cannot be empty".into()));
    }
    if num_nodes > 0 {
        for &sid in seed_nodes {
            let idx = sid as usize;
            if idx >= num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "seed node {} exceeds num_nodes {}",
                    sid, num_nodes
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn empty_node_result(
    ws: &Workspace,
    num_entities: usize,
) -> Result<(ImplicitPprResult, ImplicitPprStats)> {
    let entity_buf = ws.alloc_filled::<f32>(num_entities, 0.0)?;
    let growths = ws.capacity_growths();
    Ok((
        ImplicitPprResult {
            node_scores: Default::default(),
            entity_scores: entity_buf.into_result()?,
            iterations: 0,
            residual_l1: 0.0,
        },
        ImplicitPprStats {
            capacity_growths: growths,
            steady_state_growths: 0,
            reused_z_scaled: false,
            shard_window_bytes: 0,
            double_buffered_shards: false,
        },
    ))
}

pub(super) fn init_seed_and_node_state(
    ws: &Workspace,
    num_nodes: usize,
    seed_nodes: &[u32],
) -> Result<(
    WorkspaceBuffer<f32>,
    WorkspaceBuffer<f32>,
    WorkspaceBuffer<f32>,
)> {
    let bytes = num_nodes
        .checked_mul(3 * size_of::<f32>())
        .ok_or_else(|| Error::InvalidArgument("node workspace size overflow".into()))?;
    let mut node_state = ws.lease_bytes(bytes)?;
    let mut seed_vec = node_state.filled::<f32>(num_nodes, 0.0)?;
    let seed_slice = seed_vec.as_mut_slice();
    let mut valid_seeds = 0_usize;
    for &sid in seed_nodes {
        let idx = sid as usize;
        if seed_slice[idx] == 0.0 {
            valid_seeds += 1;
        }
        seed_slice[idx] += 1.0;
    }
    let total_seed_mass: f32 = seed_slice.iter().sum();
    if valid_seeds == 0 || total_seed_mass <= 0.0 {
        return Err(Error::InvalidArgument("no valid seed mass".into()));
    }
    for val in seed_slice.iter_mut() {
        *val /= total_seed_mass;
    }

    let mut cur_x = node_state.filled::<f32>(num_nodes, 0.0)?;
    cur_x.as_mut_slice().copy_from_slice(seed_vec.as_slice());
    let next_x = node_state.filled::<f32>(num_nodes, 0.0)?;
    Ok((seed_vec, cur_x, next_x))
}
