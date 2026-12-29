//! Pre-allocated flat Top-K binary min-heap buffer with zero per-node heap allocations.

use std::cmp::Ordering;

use rayon::prelude::*;
use tg_core::{CsrGraph, Error, Result};

/// Candidate neighbor edge retained inside a node's fixed-capacity Top-K min-heap.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NeighborCandidate {
    /// Global destination node ID.
    pub dst_node_id: u32,
    /// Finite score at or above `threshold_tau`. A custom rule may exceed 1.0.
    pub weight: f32,
}

/// Deterministic total order: higher similarity is better; ties prefer smaller `dst_node_id`.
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
    let candidate = NeighborCandidate {
        dst_node_id,
        weight,
    };
    // A full heap's root is its worst retained score and tie ID. If a
    // candidate cannot improve that root, it cannot improve a duplicate either.
    if cur_len == heap_cap && !is_better_candidate(candidate, row_heap[0]) {
        return;
    }
    // A repeated destination can improve an earlier score, even if the
    // two candidates arrived in different batches. Repair only its subtree.
    for index in 0..cur_len {
        let existing = row_heap[index];
        if existing.dst_node_id == dst_node_id {
            if weight.total_cmp(&existing.weight).is_gt() {
                row_heap[index].weight = weight;
                sift_down_min(row_heap, index, cur_len);
            }
            return;
        }
    }

    if cur_len < heap_cap {
        row_heap[cur_len] = candidate;
        let new_len = cur_len + 1;
        *row_len = new_len as u32;
        sift_up_min(row_heap, new_len - 1);
    } else {
        row_heap[0] = candidate;
        sift_down_min(row_heap, 0, heap_cap);
    }
}

#[inline]
fn sift_up_min(heap: &mut [NeighborCandidate], mut idx: usize) {
    while idx > 0 {
        let parent = (idx - 1) >> 1;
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
    /// None if the active kernel does not report private scratch capacity.
    kernel_peak_bytes: Option<usize>,
}

fn capacity<T>(len: usize) -> Result<Vec<T>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(len)
        .map_err(|err| Error::Runtime(err.to_string()))?;
    Ok(rows)
}

impl TopKHeapWorkspace {
    /// Pre-allocate contiguous Top-K heap slots for `num_anchor_nodes` rows.
    pub fn new(start_node_id: u32, num_anchor_nodes: usize, top_k: usize) -> Result<Self> {
        if top_k == 0 || top_k > u32::MAX as usize {
            return Err(Error::InvalidArgument(
                "top_k must fit a positive u32".into(),
            ));
        }
        let total_slots = num_anchor_nodes.checked_mul(top_k).ok_or_else(|| {
            Error::InvalidArgument("num_anchor_nodes * top_k overflowed usize".into())
        })?;
        let mut entries = capacity(total_slots)?;
        entries.resize(total_slots, NeighborCandidate::default());
        let mut lengths = capacity(num_anchor_nodes)?;
        lengths.resize(num_anchor_nodes, 0);
        Ok(Self {
            start_node_id,
            num_anchor_nodes,
            top_k,
            entries,
            lengths,
            kernel_peak_bytes: None,
        })
    }

    /// Start a new contiguous row range, retaining both backing allocations.
    /// Occupancy controls visibility. Old scores outside each live heap are ignored.
    pub fn reset(&mut self, start_node_id: u32, num_anchor_nodes: usize) -> Result<()> {
        let slots = num_anchor_nodes
            .checked_mul(self.top_k)
            .filter(|&len| {
                len <= self.entries.capacity() && num_anchor_nodes <= self.lengths.capacity()
            })
            .ok_or_else(|| Error::InvalidArgument("Top-K row range exceeds workspace".into()))?;
        self.start_node_id = start_node_id;
        self.num_anchor_nodes = num_anchor_nodes;
        self.entries.resize(slots, NeighborCandidate::default());
        self.lengths.resize(num_anchor_nodes, 0);
        self.lengths.fill(0);
        self.kernel_peak_bytes = None;
        Ok(())
    }

    /// Active backing allocations, including spare slots on a partial tile.
    pub fn capacity_bytes(&self) -> usize {
        self.entries.capacity() * size_of::<NeighborCandidate>()
            + self.lengths.capacity() * size_of::<u32>()
    }

    pub fn record_kernel_scratch(&mut self, bytes: usize) {
        self.kernel_peak_bytes = Some(bytes.max(self.kernel_peak_bytes.unwrap_or(0)));
    }

    pub fn kernel_peak_bytes(&self) -> Option<usize> {
        self.kernel_peak_bytes
    }

    /// Borrow mutable `(row_heap, &mut row_len)` slices across all anchor rows for Rayon parallel updates.
    pub fn row_slices_mut(&mut self) -> (&mut [NeighborCandidate], &mut [u32]) {
        (&mut self.entries, &mut self.lengths)
    }

    /// Consume the workspace, sorting each row's retained Top-K neighbors by ascending `dst_node_id`
    /// so every produced [`CsrGraph`] supports $O(\log d_u)$ binary search and two-pointer triangle intersection.
    pub fn into_csr_tile(mut self) -> Result<CsrGraph> {
        self.finish_tile()
    }

    /// Finish a block, preserving heap capacity. Call reset before adding more candidates.
    pub fn finish_tile(&mut self) -> Result<CsrGraph> {
        let top_k = self.top_k;
        let lengths = &self.lengths;

        self.entries
            .par_chunks_mut(top_k)
            .enumerate()
            .for_each(|(row_idx, slot)| {
                let len = lengths[row_idx] as usize;
                slot[..len].sort_unstable_by_key(|cand| cand.dst_node_id);
            });

        let total_edges: usize = self.lengths.iter().map(|&l| l as usize).sum();
        let mut indptr = capacity(self.num_anchor_nodes + 1)?;
        let mut indices = capacity(total_edges)?;
        let mut weights = capacity(total_edges)?;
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

        CsrGraph::new_tile(self.num_anchor_nodes, indptr, indices, weights)
    }
}
