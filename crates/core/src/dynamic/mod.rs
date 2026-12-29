//! Mutable edge/node-type delta overlay (`DeltaOverlay`) over an immutable [`crate::CsrGraph`].

use crate::snapshot::EdgeIdentity;
use ahash::{AHashMap, AHashSet};

mod arrow;
mod merge;
mod overlay;

/// Full typed temporal provenance edge tuple `(src, dst, weight, timestamp_ms, edge_type, edge_seq_id)`.
pub type FullDeltaEdge = (u32, u32, f32, Option<i64>, u16, i64);

pub(super) type DeltaEdgePayload = (f32, Option<i64>, u16, i64);

/// Lightweight incremental mutation buffer (`upserts` + `tombstones`) layered over an immutable
/// base [`crate::CsrGraph`].
///
/// - Single-edge / small-batch insertions and deletions run in $O(1)$ per edge without rebuilding
///   the base CSR.
/// - Point and neighborhood queries (`has_edge`, `edge_weight`, `neighbors`, `out_degree`) merge
///   the base CSR row with the vertex's delta entries in $O(\log d_{\text{base}} + d_{\text{delta}})$.
/// - Compaction ([`DeltaOverlay::compact_with_base`]) performs a linear two-pointer sorted merge
///   across `0..effective_num_nodes` in $O(N + |E_{\text{base}}| + |E_{\text{delta}}| \log d_{\text{delta}})$
///   without re-sorting the base CSR.
#[derive(Debug, Clone, Default)]
pub struct DeltaOverlay {
    /// Per-source map of `dst -> (weight, optional_timestamp_ms, edge_type, edge_seq_id)`.
    pub(super) upserts: AHashMap<u32, AHashMap<u32, DeltaEdgePayload>>,
    /// Per-source set of deleted `dst` endpoints.
    pub(super) tombstones: AHashMap<u32, AHashSet<u32>>,
    /// Occurrences in the pinned base. Pair-wide operations take precedence.
    pub(super) removed: AHashSet<EdgeIdentity>,
    /// Keep the untouched-row fast path even after a selective deletion.
    pub(super) removed_sources: roaring::RoaringBitmap,
    /// Per-vertex compact 16-bit type overrides (`node_id -> node_type`).
    pub(super) node_types: AHashMap<u32, u16>,
    /// High-water vertex count (`max_id + 1`) seen across inserted endpoints.
    pub(super) min_num_nodes: usize,
    /// Total pending edge entries across `upserts` and `tombstones`.
    pub(super) pending_entries: usize,
    /// Whether any inserted edge carried an explicit timestamp.
    pub(super) has_timestamps: bool,
    /// Whether any inserted edge carried a non-zero `edge_type`.
    pub(super) has_edge_types: bool,
    /// Whether any inserted edge carried a non-zero `edge_seq_id`.
    pub(super) has_edge_seq_ids: bool,
}
