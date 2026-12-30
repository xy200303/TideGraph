//! Exact weighted/unweighted Jaccard Top-K kernels using PPJoin rarity prefix filtering.

use rayon::prelude::*;
use roaring::RoaringBitmap;
use tg_core::{EntityTileShard, Error, Result};

use tg_backend::build::{BufferLease, BufferPeak};
use tg_backend::{TopKHeapWorkspace, update_row_topk_heap_inplace};

/// Compute the lossless weighted prefix length `p` (`0..=row.len()`) for a rarity-sorted row.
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

/// Compute exact weighted intersection sum over two strictly sorted slices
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

struct FlatPrefixInvertedIndex {
    indptr: tg_core::WorkspaceBuffer<usize>,
    postings: tg_core::WorkspaceBuffer<u32>,
}

impl FlatPrefixInvertedIndex {
    fn build(incoming: &EntityTileShard, idf_weights: &[f32], threshold_tau: f32) -> Result<Self> {
        let ws = tg_core::Workspace::local();
        let num_entities = incoming.num_entities;
        let mut indptr = ws.alloc_filled(num_entities + 1, 0usize)?;

        for row_idx in 0..incoming.num_nodes {
            let row = incoming.row_entities(row_idx);
            let p_len = compute_prefix_len(
                row,
                incoming.node_weight_sums[row_idx],
                idf_weights,
                threshold_tau,
            );
            for &eid in &row[..p_len] {
                indptr[eid as usize + 1] += 1;
            }
        }

        for i in 0..num_entities {
            indptr[i + 1] += indptr[i];
        }
        let mut postings = ws.alloc_filled(indptr[num_entities], 0u32)?;

        for row_idx in 0..incoming.num_nodes {
            let row = incoming.row_entities(row_idx);
            let p_len = compute_prefix_len(
                row,
                incoming.node_weight_sums[row_idx],
                idf_weights,
                threshold_tau,
            );
            for &eid in &row[..p_len] {
                let slot = &mut indptr[eid as usize];
                postings[*slot] = row_idx as u32;
                *slot += 1;
            }
        }

        // Each start cursor now points to its row end, including empty rows.
        // Shift those ends back into CSR position without a second cursor array.
        indptr.copy_within(..num_entities, 1);
        indptr[0] = 0;
        Ok(Self { indptr, postings })
    }

    #[inline]
    fn entity_postings(&self, entity_id: u32) -> &[u32] {
        let e = entity_id as usize;
        &self.postings[self.indptr[e]..self.indptr[e + 1]]
    }
}

struct WorkerScratch<'a> {
    seen_epoch: tg_core::WorkspaceBuffer<u32>,
    candidates: tg_core::WorkspaceBuffer<u32>,
    epoch: u32,
    _live: BufferLease<'a>,
}

impl<'a> WorkerScratch<'a> {
    fn new(num_incoming_nodes: usize, active: &'a BufferPeak) -> Result<Self> {
        let ws = tg_core::Workspace::local();
        let seen_epoch = ws.alloc_filled(num_incoming_nodes, 0u32)?;
        // An epoch admits each destination at most once, even for a hot feature.
        let candidates = ws.with_capacity(num_incoming_nodes)?;
        let bytes = (seen_epoch.capacity() + candidates.capacity()) * size_of::<u32>();
        Ok(Self {
            seen_epoch,
            candidates,
            epoch: 0,
            _live: active.hold(bytes),
        })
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

/// Exact weighted/unweighted Jaccard Top-K tile kernel using flat CSR prefix filtering (`*_cpu_simd`).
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

    let inv_index = FlatPrefixInvertedIndex::build(incoming_shard, idf_weights, threshold_tau)?;
    let top_k = workspace.top_k;
    let anchor_start_id = anchor_shard.start_node_id;
    let incoming_start_id = incoming_shard.start_node_id;
    let num_incoming = incoming_shard.num_nodes;
    let active = BufferPeak::default();
    let (entries, lengths) = workspace.row_slices_mut();

    entries
        .par_chunks_mut(top_k)
        .zip(lengths.par_iter_mut())
        .enumerate()
        .with_min_len(32)
        .try_for_each_init(
            || None,
            |slot, (local_a, (row_heap, row_len))| -> Result<()> {
                let row_a = anchor_shard.row_entities(local_a);
                let w_a = anchor_shard.node_weight_sums[local_a];
                if row_a.is_empty() || w_a <= 0.0 {
                    return Ok(());
                }

                let p_len_a = compute_prefix_len(row_a, w_a, idf_weights, threshold_tau);
                let scratch = match slot {
                    Some(scratch) => scratch,
                    None => slot.insert(WorkerScratch::new(num_incoming, &active)?),
                };
                let epoch = scratch.next_epoch();

                for &eid in &row_a[..p_len_a] {
                    for &cand_local_b in inv_index.entity_postings(eid) {
                        let b_idx = cand_local_b as usize;
                        if scratch.seen_epoch[b_idx] != epoch {
                            scratch.seen_epoch[b_idx] = epoch;
                            scratch.candidates.push(cand_local_b)?;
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
                Ok(())
            },
        )?;
    workspace.record_kernel_scratch(
        inv_index.indptr.capacity() * size_of::<usize>()
            + inv_index.postings.capacity() * size_of::<u32>()
            + active.peak_bytes(),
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

    let mut postings = tg_core::Workspace::local()
        .collect((0..incoming_shard.num_entities).map(|_| RoaringBitmap::new()))?;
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
        return Err(Error::InvalidArgument(format!(
            "threshold_tau {} must lie in [0.0, 1.0]",
            threshold_tau
        )));
    }
    if anchor_shard.num_entities != idf_weights.len()
        || incoming_shard.num_entities != idf_weights.len()
    {
        return Err(Error::InvalidArgument(
            "shard num_entities does not match idf_weights length".into(),
        ));
    }
    if workspace.num_anchor_nodes != anchor_shard.num_nodes {
        return Err(Error::InvalidArgument(
            "workspace num_anchor_nodes does not match anchor_shard.num_nodes".into(),
        ));
    }
    Ok(())
}
