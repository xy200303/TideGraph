//! Projection-free (zero-materialization) bipartite Personalized PageRank & gene-target scoring.
//!
//! Executes two-step Markov random walks `Patent -> Entity -> Patent` directly over `BipartiteEntitySets`
//! in $O(|E_{\text{bipartite}}|)$ per iteration without building the $O(N^2)$ projected similarity graph.

use rayon::prelude::*;
use tidegraph_core::{BipartiteEntitySets, Result, TideGraphError};

/// Output of projection-free bipartite Personalized PageRank (`compute_implicit_ppr`).
#[derive(Debug, Clone)]
pub struct ImplicitPprResult {
    /// Stationary relevance scores for all left-side nodes (e.g. patents, length `num_nodes`).
    pub node_scores: Vec<f32>,
    /// Stationary relevance scores for all right-side entities (e.g. genes/targets, length `num_entities`).
    pub entity_scores: Vec<f32>,
    /// Number of power iterations executed until convergence.
    pub iterations: u32,
    /// Final $L_1$ residual norm between consecutive node score vectors.
    pub residual_l1: f32,
}

/// Optional callback hook allowing distributed runtimes to `AllReduce` the compact `entity_scores`
/// vector (`length = num_entities`, typically a few hundred KB) across cluster nodes each iteration.
pub type EntityAllReduceHook<'a> = &'a mut dyn FnMut(&mut [f32]) -> Result<()>;

/// Compute Personalized PageRank (Random Walk with Restart) directly over [`BipartiteEntitySets`]
/// without materializing patent-patent edges.
pub fn compute_implicit_ppr(
    bipartite: &BipartiteEntitySets,
    seed_nodes: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    mut all_reduce_hook: Option<EntityAllReduceHook<'_>>,
) -> Result<ImplicitPprResult> {
    if !(0.0..1.0).contains(&alpha) {
        return Err(TideGraphError::InvalidArgument(format!(
            "damping factor alpha {} must lie in [0.0, 1.0)",
            alpha
        )));
    }
    if seed_nodes.is_empty() {
        return Err(TideGraphError::InvalidArgument(
            "seed_nodes cannot be empty".into(),
        ));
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

    // Build normalized restart vector `s` over seed nodes.
    let mut seed_vec = vec![0.0_f32; num_nodes];
    let mut valid_seeds = 0_usize;
    for &sid in seed_nodes {
        let idx = sid as usize;
        if idx >= num_nodes {
            return Err(TideGraphError::InvalidArgument(format!(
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
        return Err(TideGraphError::InvalidArgument("no valid seed mass".into()));
    }
    for val in &mut seed_vec {
        *val /= total_seed_mass;
    }

    // Precompute entity document frequencies df(e) for step 2 normalization.
    let mut entity_df = vec![0_u32; num_entities];
    for &eid in &bipartite.indices {
        entity_df[eid as usize] += 1;
    }
    let inv_entity_df: Vec<f32> = entity_df
        .iter()
        .map(|&df| if df > 0 { 1.0 / (df as f32) } else { 0.0 })
        .collect();

    // Pre-allocate work buffers outside iteration loop (zero dynamic allocation per iteration).
    let mut cur_x = seed_vec.clone();
    let mut next_x = vec![0.0_f32; num_nodes];
    let mut entity_z = vec![0.0_f32; num_entities];

    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        entity_z.fill(0.0);
        let mut dangling_mass = 0.0_f32;

        // Step 1: z = A_w^T * (D_U^{-1} * cur_x)  (aggregate patent scores onto gene/target entities)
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

        // Optional distributed synchronization of the compact entity vector (`~200 KB` for 50k genes).
        if let Some(hook) = all_reduce_hook.as_deref_mut() {
            hook(&mut entity_z)?;
        }

        // Pre-scale z_hat[e] = z[e] / df(e) for lock-free parallel pull into patents.
        let z_scaled: Vec<f32> = entity_z
            .iter()
            .zip(inv_entity_df.iter())
            .map(|(&z, &inv_df)| z * inv_df)
            .collect();

        let restart_base = 1.0 - alpha;
        let dangling_share = alpha * dangling_mass;

        // Step 2: next_x = (1 - alpha) * seed + alpha * (A * z_scaled + dangling_mass * seed)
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
