//! Exact weighted/unweighted Jaccard Top-K kernels using PPJoin rarity prefix filtering.

use rayon::prelude::*;
use roaring::RoaringBitmap;
use tidegraph_core::{EntityTileShard, Result, TideGraphError};

use crate::topk_heap::{update_row_topk_heap_inplace, TopKHeapWorkspace};

/// Compute the lossless weighted prefix length `p` (`0..=row.len()`) for a rarity-sorted row.
///
/// By Bayardo's All-Pairs prefix filter theorem, if two sets $A$ and $B$ satisfy $J_w(A, B) \ge \tau$,
/// their rarest shared entity MUST appear inside both $A[0..p_A]$ and $B[0..p_B]$, where $p_X$ is the
/// smallest prefix length whose remaining tail weight sum is strictly less than $\tau \cdot W_X$.
#[inline]
pub fn compute_prefix_len(
    row: &[u32],
    total_weight: f32,
    idf_weights: &[f32],
    threshold_tau: f32,
) -> usize {
    if row.is_empty() || total_weight <= 0.0 {
        return 0;
    }
    if threshold_tau <= 0.0 {
        return row.len();
    }
    // Conservative epsilon prevents floating-point rounding from ever dropping a boundary match:
    // If J_w(A, B) >= tau, then overlap I >= tau * max(W_A, W_B), so any dropped tail must have weight < tau * W_X.
    let max_droppable_tail = (threshold_tau * total_weight) - 1e-5_f32 * total_weight;
    if max_droppable_tail <= 0.0 {
        return row.len();
    }

    let mut dropped_tail_w = 0.0_f32;
    let mut prefix_len = row.len();
    while prefix_len > 1 {
        let tail_eid = row[prefix_len - 1] as usize;
        let next_sum = dropped_tail_w + idf_weights[tail_eid];
        if next_sum <= max_droppable_tail {
            dropped_tail_w = next_sum;
            prefix_len -= 1;
        } else {
            break;
        }
    }
    prefix_len
}

/// Compute exact weighted intersection sum $\sum_{e \in A \cap B} w_e$ over two strictly sorted slices
/// with suffix upper-bound early termination (`min_required_overlap`).
#[inline]
pub fn sorted_weighted_intersection(
    row_a: &[u32],
    rem_weight_a: f32,
    row_b: &[u32],
    rem_weight_b: f32,
    idf_weights: &[f32],
    min_required_overlap: f32,
) -> f32 {
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut overlap = 0.0_f32;
    let mut rem_a = rem_weight_a;
    let mut rem_b = rem_weight_b;

    while i < row_a.len() && j < row_b.len() {
        // Positional upper-bound filter: even if every remaining element matched, could we reach threshold?
        let max_possible = overlap + rem_a.min(rem_b) + 1e-5;
        if max_possible < min_required_overlap {
            return 0.0;
        }

        let ea = row_a[i];
        let eb = row_b[j];
        if ea == eb {
            let w = idf_weights[ea as usize];
            overlap += w;
            rem_a -= w;
            rem_b -= w;
            i += 1;
            j += 1;
        } else if ea < eb {
            rem_a -= idf_weights[ea as usize];
            i += 1;
        } else {
            rem_b -= idf_weights[eb as usize];
            j += 1;
        }
    }
    overlap
}

/// Flat CSR inverted index over the rarity prefixes of an `incoming_shard` (zero nested `Vec<Vec<_>>`).
struct FlatPrefixInvertedIndex {
    indptr: Vec<usize>,
    postings: Vec<u32>,
}

impl FlatPrefixInvertedIndex {
    fn build(incoming: &EntityTileShard, idf_weights: &[f32], threshold_tau: f32) -> Self {
        let num_entities = incoming.num_entities;
        let mut counts = vec![0_usize; num_entities];

        for row_idx in 0..incoming.num_nodes {
            let row = incoming.row_entities(row_idx);
            let p_len = compute_prefix_len(
                row,
                incoming.node_weight_sums[row_idx],
                idf_weights,
                threshold_tau,
            );
            for &eid in &row[..p_len] {
                counts[eid as usize] += 1;
            }
        }

        let mut indptr = Vec::with_capacity(num_entities + 1);
        indptr.push(0_usize);
        let mut total = 0_usize;
        for &c in &counts {
            total += c;
            indptr.push(total);
        }

        let mut write_cursor = indptr[..num_entities].to_vec();
        let mut postings = vec![0_u32; total];

        for row_idx in 0..incoming.num_nodes {
            let row = incoming.row_entities(row_idx);
            let p_len = compute_prefix_len(
                row,
                incoming.node_weight_sums[row_idx],
                idf_weights,
                threshold_tau,
            );
            for &eid in &row[..p_len] {
                let slot = write_cursor[eid as usize];
                postings[slot] = row_idx as u32;
                write_cursor[eid as usize] = slot + 1;
            }
        }

        Self { indptr, postings }
    }

    #[inline]
    fn entity_postings(&self, entity_id: u32) -> &[u32] {
        let e = entity_id as usize;
        &self.postings[self.indptr[e]..self.indptr[e + 1]]
    }
}

/// Thread-local reusable scratch buffers so the $O(N)$ node loop performs zero heap allocations.
struct WorkerScratch {
    seen_epoch: Vec<u32>,
    candidates: Vec<u32>,
    epoch: u32,
}

impl WorkerScratch {
    fn new(num_incoming_nodes: usize) -> Self {
        Self {
            seen_epoch: vec![0_u32; num_incoming_nodes],
            candidates: Vec::with_capacity(256),
            epoch: 0,
        }
    }

    #[inline]
    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.epoch = 1;
        }
        self.candidates.clear();
        self.epoch
    }
}

/// Exact weighted/unweighted Jaccard Top-K tile kernel using flat CSR prefix filtering
/// and epoch-stamped scratch buffers (`*_cpu_simd`).
pub fn jaccard_topk_cpu_simd_inplace(
    anchor_shard: &EntityTileShard,
    incoming_shard: &EntityTileShard,
    idf_weights: &[f32],
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    validate_tile_inputs(
        anchor_shard,
        incoming_shard,
        idf_weights,
        threshold_tau,
        workspace,
    )?;
    if anchor_shard.num_nodes == 0 || incoming_shard.num_nodes == 0 {
        return Ok(());
    }

    let inv_index = FlatPrefixInvertedIndex::build(incoming_shard, idf_weights, threshold_tau);
    let top_k = workspace.top_k;
    let anchor_start_id = anchor_shard.start_node_id;
    let incoming_start_id = incoming_shard.start_node_id;
    let num_incoming = incoming_shard.num_nodes;

    let (entries, lengths) = workspace.row_slices_mut();

    entries
        .par_chunks_mut(top_k)
        .zip(lengths.par_iter_mut())
        .enumerate()
        .for_each_init(
            || WorkerScratch::new(num_incoming),
            |scratch, (local_a, (row_heap, row_len))| {
                let row_a = anchor_shard.row_entities(local_a);
                let w_a = anchor_shard.node_weight_sums[local_a];
                if row_a.is_empty() || w_a <= 0.0 {
                    return;
                }

                let p_len_a = compute_prefix_len(row_a, w_a, idf_weights, threshold_tau);
                let epoch = scratch.next_epoch();

                for &eid in &row_a[..p_len_a] {
                    for &cand_local_b in inv_index.entity_postings(eid) {
                        let b_idx = cand_local_b as usize;
                        if scratch.seen_epoch[b_idx] != epoch {
                            scratch.seen_epoch[b_idx] = epoch;
                            scratch.candidates.push(cand_local_b);
                        }
                    }
                }

                let global_src_id = anchor_start_id + (local_a as u32);
                let min_w_b = threshold_tau * w_a - 1e-5;
                let max_w_b = if threshold_tau > 1e-6 {
                    w_a / threshold_tau + 1e-5
                } else {
                    f32::MAX
                };

                for &cand_local_b in &scratch.candidates {
                    let local_b = cand_local_b as usize;
                    let global_dst_id = incoming_start_id + cand_local_b;
                    if global_dst_id == global_src_id {
                        continue;
                    }

                    let w_b = incoming_shard.node_weight_sums[local_b];
                    // Length filter: prune without touching entity arrays if weight ratio cannot reach tau.
                    if w_b < min_w_b || w_b > max_w_b {
                        continue;
                    }

                    // Dynamic tightening: if row's Top-K heap is already full, raise effective tau to root weight!
                    let effective_tau = if (*row_len as usize) == top_k {
                        threshold_tau.max(row_heap[0].weight)
                    } else {
                        threshold_tau
                    };
                    let min_req_overlap =
                        (effective_tau / (1.0 + effective_tau)) * (w_a + w_b) - 1e-6;

                    let row_b = incoming_shard.row_entities(local_b);
                    let inter_w = sorted_weighted_intersection(
                        row_a,
                        w_a,
                        row_b,
                        w_b,
                        idf_weights,
                        min_req_overlap,
                    );
                    if inter_w <= 0.0 {
                        continue;
                    }

                    let denom = (w_a + w_b - inter_w).max(1e-12);
                    let sim = (inter_w / denom).min(1.0);
                    if sim >= threshold_tau {
                        update_row_topk_heap_inplace(
                            top_k,
                            row_heap,
                            row_len,
                            global_src_id,
                            global_dst_id,
                            sim,
                            threshold_tau,
                        );
                    }
                }
            },
        );

    Ok(())
}

/// Exact weighted/unweighted Jaccard Top-K tile kernel backed by `RoaringBitmap` compressed postings (`*_cpu_roaring`).
pub fn jaccard_topk_cpu_roaring_inplace(
    anchor_shard: &EntityTileShard,
    incoming_shard: &EntityTileShard,
    idf_weights: &[f32],
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    validate_tile_inputs(
        anchor_shard,
        incoming_shard,
        idf_weights,
        threshold_tau,
        workspace,
    )?;
    if anchor_shard.num_nodes == 0 || incoming_shard.num_nodes == 0 {
        return Ok(());
    }

    let mut postings: Vec<RoaringBitmap> = (0..incoming_shard.num_entities)
        .map(|_| RoaringBitmap::new())
        .collect();
    for local_b in 0..incoming_shard.num_nodes {
        let row_b = incoming_shard.row_entities(local_b);
        let p_len = compute_prefix_len(
            row_b,
            incoming_shard.node_weight_sums[local_b],
            idf_weights,
            threshold_tau,
        );
        for &eid in &row_b[..p_len] {
            postings[eid as usize].insert(local_b as u32);
        }
    }

    let top_k = workspace.top_k;
    let anchor_start_id = anchor_shard.start_node_id;
    let incoming_start_id = incoming_shard.start_node_id;
    let (entries, lengths) = workspace.row_slices_mut();

    entries
        .par_chunks_mut(top_k)
        .zip(lengths.par_iter_mut())
        .enumerate()
        .for_each_init(
            RoaringBitmap::new,
            |cand_bitmap, (local_a, (row_heap, row_len))| {
                cand_bitmap.clear();
                let row_a = anchor_shard.row_entities(local_a);
                let w_a = anchor_shard.node_weight_sums[local_a];
                if row_a.is_empty() || w_a <= 0.0 {
                    return;
                }

                let p_len_a = compute_prefix_len(row_a, w_a, idf_weights, threshold_tau);
                for &eid in &row_a[..p_len_a] {
                    *cand_bitmap |= &postings[eid as usize];
                }

                let global_src_id = anchor_start_id + (local_a as u32);
                let min_w_b = threshold_tau * w_a - 1e-5;
                let max_w_b = if threshold_tau > 1e-6 {
                    w_a / threshold_tau + 1e-5
                } else {
                    f32::MAX
                };

                for cand_local_b in cand_bitmap.iter() {
                    let local_b = cand_local_b as usize;
                    let global_dst_id = incoming_start_id + cand_local_b;
                    if global_dst_id == global_src_id {
                        continue;
                    }
                    let w_b = incoming_shard.node_weight_sums[local_b];
                    if w_b < min_w_b || w_b > max_w_b {
                        continue;
                    }
                    let effective_tau = if (*row_len as usize) == top_k {
                        threshold_tau.max(row_heap[0].weight)
                    } else {
                        threshold_tau
                    };
                    let min_req_overlap =
                        (effective_tau / (1.0 + effective_tau)) * (w_a + w_b) - 1e-6;
                    let row_b = incoming_shard.row_entities(local_b);
                    let inter_w = sorted_weighted_intersection(
                        row_a,
                        w_a,
                        row_b,
                        w_b,
                        idf_weights,
                        min_req_overlap,
                    );
                    if inter_w <= 0.0 {
                        continue;
                    }
                    let denom = (w_a + w_b - inter_w).max(1e-12);
                    let sim = (inter_w / denom).min(1.0);
                    if sim >= threshold_tau {
                        update_row_topk_heap_inplace(
                            top_k,
                            row_heap,
                            row_len,
                            global_src_id,
                            global_dst_id,
                            sim,
                            threshold_tau,
                        );
                    }
                }
            },
        );

    Ok(())
}

fn validate_tile_inputs(
    anchor_shard: &EntityTileShard,
    incoming_shard: &EntityTileShard,
    idf_weights: &[f32],
    threshold_tau: f32,
    workspace: &TopKHeapWorkspace,
) -> Result<()> {
    if !(0.0..=1.0).contains(&threshold_tau) {
        return Err(TideGraphError::InvalidArgument(format!(
            "threshold_tau {} must lie in [0.0, 1.0]",
            threshold_tau
        )));
    }
    if anchor_shard.num_entities != idf_weights.len()
        || incoming_shard.num_entities != idf_weights.len()
    {
        return Err(TideGraphError::InvalidArgument(
            "shard num_entities does not match idf_weights length".into(),
        ));
    }
    if workspace.num_anchor_nodes != anchor_shard.num_nodes {
        return Err(TideGraphError::InvalidArgument(
            "workspace num_anchor_nodes does not match anchor_shard.num_nodes".into(),
        ));
    }
    Ok(())
}
