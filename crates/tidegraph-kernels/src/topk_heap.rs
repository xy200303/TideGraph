//! Pre-allocated flat Top-K binary min-heap buffer with zero per-node heap allocations.

use std::cmp::Ordering;

use rayon::prelude::*;
use tidegraph_core::{CsrSimGraph, Result, TideGraphError};

/// Candidate neighbor edge retained inside a node's fixed-capacity Top-K min-heap.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NeighborCandidate {
    /// Global destination node ID.
    pub dst_node_id: u32,
    /// Jaccard similarity score in `[threshold_tau, 1.0]`.
    pub weight: f32,
}

/// Deterministic total order: higher similarity is better; ties prefer smaller `dst_node_id`.
///
/// In our min-heap, the "worst" kept element sits at the root (`index 0`) so we can evict it in $O(\log K)$
/// or reject weaker incoming candidates in $O(1)$.
#[inline]
pub fn is_better_candidate(a: NeighborCandidate, b: NeighborCandidate) -> bool {
    match a.weight.total_cmp(&b.weight) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => a.dst_node_id < b.dst_node_id,
    }
}

/// Update a single row's fixed-capacity min-heap slice in-place without allocating memory.
#[inline]
pub fn update_row_topk_heap_inplace(
    heap_cap: usize,
    row_heap: &mut [NeighborCandidate],
    row_len: &mut u32,
    global_src_id: u32,
    dst_node_id: u32,
    weight: f32,
    threshold_tau: f32,
) {
    if heap_cap == 0 || dst_node_id == global_src_id || weight < threshold_tau {
        return;
    }

    let cur_len = *row_len as usize;
    // Guard against duplicate candidate insertion across overlapping shards.
    for existing in &row_heap[..cur_len] {
        if existing.dst_node_id == dst_node_id {
            return;
        }
    }

    let candidate = NeighborCandidate {
        dst_node_id,
        weight,
    };

    if cur_len < heap_cap {
        row_heap[cur_len] = candidate;
        let new_len = cur_len + 1;
        *row_len = new_len as u32;
        sift_up_min(row_heap, new_len - 1);
    } else if is_better_candidate(candidate, row_heap[0]) {
        row_heap[0] = candidate;
        sift_down_min(row_heap, 0, heap_cap);
    }
}

#[inline]
fn sift_up_min(heap: &mut [NeighborCandidate], mut idx: usize) {
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        // Min-heap invariant: parent must NOT be strictly better than child (worst sits at root).
        if is_better_candidate(heap[parent], heap[idx]) {
            heap.swap(parent, idx);
            idx = parent;
        } else {
            break;
        }
    }
}

#[inline]
fn sift_down_min(heap: &mut [NeighborCandidate], mut idx: usize, len: usize) {
    loop {
        let left = (idx << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut worst_child = left;
        if right < len && is_better_candidate(heap[left], heap[right]) {
            worst_child = right;
        }
        if is_better_candidate(heap[idx], heap[worst_child]) {
            heap.swap(idx, worst_child);
            idx = worst_child;
        } else {
            break;
        }
    }
}

/// Contiguous pre-allocated Top-K min-heap workspace for an anchor tile of `num_anchor_nodes` nodes.
#[derive(Debug, Clone)]
pub struct TopKHeapWorkspace {
    /// Global node ID of local row 0.
    pub start_node_id: u32,
    /// Number of anchor nodes managed by this workspace.
    pub num_anchor_nodes: usize,
    /// Maximum neighbors kept per node (`K`).
    pub top_k: usize,
    /// Flat `[num_anchor_nodes * top_k]` backing array.
    pub entries: Vec<NeighborCandidate>,
    /// Current heap occupancy (`0..=top_k`) for each local row.
    pub lengths: Vec<u32>,
}

impl TopKHeapWorkspace {
    /// Pre-allocate contiguous Top-K heap slots for `num_anchor_nodes` rows.
    pub fn new(start_node_id: u32, num_anchor_nodes: usize, top_k: usize) -> Result<Self> {
        if top_k == 0 {
            return Err(TideGraphError::InvalidArgument("top_k must be >= 1".into()));
        }
        let total_slots = num_anchor_nodes.checked_mul(top_k).ok_or_else(|| {
            TideGraphError::InvalidArgument("num_anchor_nodes * top_k overflowed usize".into())
        })?;
        Ok(Self {
            start_node_id,
            num_anchor_nodes,
            top_k,
            entries: vec![NeighborCandidate::default(); total_slots],
            lengths: vec![0_u32; num_anchor_nodes],
        })
    }

    /// Borrow mutable `(row_heap, &mut row_len)` slices across all anchor rows for Rayon parallel updates.
    pub fn row_slices_mut(&mut self) -> (&mut [NeighborCandidate], &mut [u32]) {
        (&mut self.entries, &mut self.lengths)
    }

    /// Consume the workspace, sorting each row's retained neighbors by descending weight
    /// and packing them into a compact [`CsrSimGraph`] tile.
    pub fn into_csr_tile(mut self) -> Result<CsrSimGraph> {
        let top_k = self.top_k;
        let lengths = &self.lengths;

        // Parallel per-row sort (descending similarity, ascending dst_node_id on tie).
        self.entries
            .par_chunks_mut(top_k)
            .enumerate()
            .for_each(|(row_idx, slot)| {
                let len = lengths[row_idx] as usize;
                slot[..len].sort_unstable_by(|a, b| {
                    if is_better_candidate(*a, *b) {
                        Ordering::Less
                    } else if is_better_candidate(*b, *a) {
                        Ordering::Greater
                    } else {
                        Ordering::Equal
                    }
                });
            });

        let total_edges: usize = self.lengths.iter().map(|&l| l as usize).sum();
        let mut indptr = Vec::with_capacity(self.num_anchor_nodes + 1);
        let mut indices = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        indptr.push(0_i64);

        let mut offset = 0_i64;
        for row_idx in 0..self.num_anchor_nodes {
            let len = self.lengths[row_idx] as usize;
            offset += len as i64;
            indptr.push(offset);
            let base = row_idx * top_k;
            for cand in &self.entries[base..(base + len)] {
                indices.push(cand.dst_node_id);
                weights.push(cand.weight);
            }
        }

        CsrSimGraph::new(self.num_anchor_nodes, indptr, indices, weights)
    }
}
