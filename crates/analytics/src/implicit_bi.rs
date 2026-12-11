//! Projection-free (zero-materialization) bipartite Personalized PageRank.
//!
//! Executes two-step Markov random walks `Node -> Feature -> Node` directly over [`BipartiteFeatureSet`]
//! in $O(|E_{\text{bipartite}}|)$ per iteration without building the $O(N^2)$ projected similarity graph.

use rayon::prelude::*;
use tg_core::{BipartiteFeatureSet, Error, Result};

/// Output of projection-free bipartite Personalized PageRank (`compute_implicit_ppr`).
#[derive(Debug, Clone)]
pub struct ImplicitPprResult {
    /// Stationary relevance scores for all left-side nodes (`length == num_nodes`).
    pub node_scores: Vec<f32>,
    /// Stationary relevance scores for all right-side features (`length == num_entities`).
    pub entity_scores: Vec<f32>,
    /// Number of power iterations executed until convergence.
    pub iterations: u32,
    /// Final $L_1$ residual norm between consecutive node score vectors.
    pub residual_l1: f32,
}

/// Optional callback hook allowing distributed runtimes to `AllReduce` the compact `entity_scores`
/// vector across cluster nodes each iteration.
pub type EntityAllReduceHook<'a> = &'a mut dyn FnMut(&mut [f32]) -> Result<()>;

/// Compute Personalized PageRank directly over [`BipartiteFeatureSet`] without materializing node-node edges.
pub fn compute_implicit_ppr(
    bipartite: &BipartiteFeatureSet,
    seed_nodes: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    mut all_reduce_hook: Option<EntityAllReduceHook<'_>>,
) -> Result<ImplicitPprResult> {
    if !(0.0..1.0).contains(&alpha) {
        return Err(Error::InvalidArgument(format!(
            "damping factor alpha {} must lie in [0.0, 1.0)",
            alpha
        )));
    }
    if seed_nodes.is_empty() {
        return Err(Error::InvalidArgument("seed_nodes cannot be empty".into()));
    }
    if bipartite.num_nodes == 0 {
        return Ok(ImplicitPprResult {
            node_scores: Vec::new(),
            entity_scores: vec![0.0; bipartite.num_entities],
            iterations: 0,
            residual_l1: 0.0,
        });
    }

    let num_nodes = bipartite.num_nodes;
    let num_entities = bipartite.num_entities;

    let mut seed_vec = vec![0.0_f32; num_nodes];
    let mut valid_seeds = 0_usize;
    for &sid in seed_nodes {
        let idx = sid as usize;
        if idx >= num_nodes {
            return Err(Error::InvalidArgument(format!(
                "seed node {} exceeds num_nodes {}",
                sid, num_nodes
            )));
        }
        if seed_vec[idx] == 0.0 {
            valid_seeds += 1;
        }
        seed_vec[idx] += 1.0;
    }
    let total_seed_mass: f32 = seed_vec.iter().sum();
    if valid_seeds == 0 || total_seed_mass <= 0.0 {
        return Err(Error::InvalidArgument("no valid seed mass".into()));
    }
    for val in &mut seed_vec {
        *val /= total_seed_mass;
    }

    let mut entity_df = vec![0_u32; num_entities];
    for &eid in &bipartite.indices {
        entity_df[eid as usize] += 1;
    }
    let inv_entity_df: Vec<f32> = entity_df
        .iter()
        .map(|&df| if df > 0 { 1.0 / (df as f32) } else { 0.0 })
        .collect();

    let mut cur_x = seed_vec.clone();
    let mut next_x = vec![0.0_f32; num_nodes];
    let mut entity_z = vec![0.0_f32; num_entities];

    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        entity_z.fill(0.0);
        let mut dangling_mass = 0.0_f32;

        for (u, &xu) in cur_x.iter().enumerate() {
            if xu == 0.0 {
                continue;
            }
            let du = bipartite.node_weight_sums[u];
            if du <= 0.0 {
                dangling_mass += xu;
                continue;
            }
            let scaled = xu / du;
            let s = bipartite.indptr[u] as usize;
            let e = bipartite.indptr[u + 1] as usize;
            for &eid in &bipartite.indices[s..e] {
                let e_idx = eid as usize;
                entity_z[e_idx] += scaled * bipartite.idf_weights[e_idx];
            }
        }

        if let Some(hook) = all_reduce_hook.as_deref_mut() {
            hook(&mut entity_z)?;
        }

        let z_scaled: Vec<f32> = entity_z
            .iter()
            .zip(inv_entity_df.iter())
            .map(|(&z, &inv_df)| z * inv_df)
            .collect();

        let restart_base = 1.0 - alpha;
        let dangling_share = alpha * dangling_mass;

        residual = next_x
            .par_iter_mut()
            .enumerate()
            .map(|(u, out_val)| {
                let s = bipartite.indptr[u] as usize;
                let e = bipartite.indptr[u + 1] as usize;
                let mut walk_sum = 0.0_f32;
                for &eid in &bipartite.indices[s..e] {
                    walk_sum += z_scaled[eid as usize];
                }
                let updated = (restart_base + dangling_share) * seed_vec[u] + alpha * walk_sum;
                let diff = (updated - cur_x[u]).abs();
                *out_val = updated;
                diff
            })
            .sum();

        std::mem::swap(&mut cur_x, &mut next_x);
        executed_iters = iter + 1;
        if residual <= tol_l1 {
            break;
        }
    }

    Ok(ImplicitPprResult {
        node_scores: cur_x,
        entity_scores: entity_z,
        iterations: executed_iters,
        residual_l1: residual,
    })
}
