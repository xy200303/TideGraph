//! Immutable MVCC `GraphSnapshot` view, row merge scratch, and compaction report.

use super::*;

/// Report returned by [`GraphSnapshot::compact_with_hole_reclaim`].
#[derive(Debug)]
pub struct CompactionReport {
    pub compacted_csr: CsrGraph,
    /// Present when internal `u32` vertex IDs were re-indexed to eliminate dead holes.
    /// `reindexed_old_ids[new_id]` gives the old `u32` vertex ID.
    pub reindexed_old_ids: Option<Vec<u32>>,
}

/// Reusable thread-local scratch buffers for zero-allocation multi-vertex [`GraphSnapshot`] traversal.
#[derive(Debug, Default)]
pub struct SnapshotRowScratch {
    pub(super) seen_or_deleted: AHashSet<u32>,
    pub(super) removed: AHashSet<(u32, i64)>,
    pub(super) merged: Vec<rows::RowEdge>,
}

impl SnapshotRowScratch {
    /// Allocate an empty reusable [`SnapshotRowScratch`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Wait-free immutable MVCC graph snapshot (`L0 base CSR + L1 MicroDeltaSegment stack`).
#[derive(Debug, Clone)]
pub struct GraphSnapshot {
    revision: u64,
    pub(super) counts: EdgeCounts,
    pub base: Arc<CsrGraph>,
    pub segments: Arc<Vec<Arc<MicroDeltaSegment>>>,
    pub applied_seq: i64,
    pub effective_num_nodes: usize,
    pub node_names_override: Option<Arc<Vec<String>>>,
    override_name_to_id: Arc<OnceLock<AHashMap<String, u32>>>,
}

fn next_revision() -> u64 {
    use std::sync::atomic::AtomicU64;
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl GraphSnapshot {
    /// O(1) identity for one process. Compaction, remounts and wakes each
    /// invalidate it, even when the external sequence watermark is unchanged.
    pub fn local_revision(&self) -> u64 {
        self.revision
    }

    /// Wrap a base [`CsrGraph`] at initial sequence watermark `applied_seq`.
    pub fn from_base(base: Arc<CsrGraph>, applied_seq: i64) -> Self {
        let n = base.num_nodes;
        Self {
            revision: next_revision(),
            counts: base.edge_counts(),
            base,
            segments: Arc::new(Vec::new()),
            applied_seq,
            effective_num_nodes: n,
            node_names_override: None,
            override_name_to_id: Arc::new(OnceLock::new()),
        }
    }

    /// Total buffered micro-segment entries across `segments`.
    pub fn pending_delta_entries(&self) -> usize {
        self.segments.iter().map(|s| s.entry_count()).sum()
    }

    /// Estimate total heap bytes occupied by this snapshot (`base` CSR + L1 micro-segments + name overrides).
    pub fn estimated_heap_bytes(&self) -> usize {
        let mut total = self.base.estimated_heap_bytes();
        for seg in self.segments.iter() {
            total += seg.estimated_heap_bytes();
        }
        if let Some(ref ov) = self.node_names_override {
            total += ov.capacity() * std::mem::size_of::<String>();
            for s in ov.iter() {
                total += s.capacity();
            }
        }
        total
    }

    /// True when any timestamp column is present on `base` or any micro-segment.
    pub fn has_timestamps(&self) -> bool {
        self.base.timestamps_ms.is_some() || self.segments.iter().any(|s| s.timestamps_ms.is_some())
    }

    /// True when any edge type column is present on `base` or any micro-segment.
    pub fn has_edge_types(&self) -> bool {
        self.base.edge_types.is_some()
            || self
                .segments
                .iter()
                .any(|s| s.edge_types.iter().any(|&t| t != 0))
    }

    /// True when any provenance `edge_seq_id` is present on `base` or any micro-segment.
    pub fn has_edge_seq_ids(&self) -> bool {
        self.base.edge_seq_ids.is_some()
            || self
                .segments
                .iter()
                .any(|s| s.edge_seq_ids.iter().any(|&sq| sq != 0))
    }

    /// Resolve external vertex key/UUID for `node_id` if available.
    pub fn node_name(&self, node_id: usize) -> Option<&str> {
        if let Some(ref ov) = self.node_names_override
            && let Some(s) = ov.get(node_id)
        {
            return Some(s.as_str());
        }
        self.base
            .node_names
            .as_ref()
            .and_then(|v| v.get(node_id))
            .map(String::as_str)
    }

    /// Resolve an external string/UUID vertex key to its dense `u32` ID in $O(1)$ (building the
    /// reverse hash map lazily at most once per snapshot version).
    pub fn lookup_node_id(&self, key: &str) -> Option<u32> {
        if let Some(ref ov) = self.node_names_override {
            let map = self.override_name_to_id.get_or_init(|| {
                let mut m = AHashMap::with_capacity(ov.len());
                for (idx, name) in ov.iter().enumerate() {
                    m.entry(name.clone()).or_insert(idx as u32);
                }
                m
            });
            return map.get(key).copied();
        }
        self.base.lookup_node_id(key)
    }

    /// Resolve compact 16-bit `node_type` for `node_id` (newest segment override wins).
    #[inline]
    pub fn node_type(&self, node_id: usize) -> u16 {
        let uid = node_id as u32;
        for seg in self.segments.iter().rev() {
            if let Some(nt) = seg.lookup_node_type(uid) {
                return nt;
            }
        }
        self.base.node_type(node_id)
    }

    /// Append a sealed [`MicroDeltaSegment`] without copying `base` or prior segments.
    pub fn with_appended_segment(
        &self,
        seg: Arc<MicroDeltaSegment>,
        names_override: Option<Arc<Vec<String>>>,
    ) -> Result<Self> {
        if seg.seq_id <= self.applied_seq {
            return Err(Error::InvalidArgument(
                "delta sequence must advance the parent watermark".into(),
            ));
        }
        let counts = self.counts_after(&seg)?;
        let mut next_segs = (*self.segments).clone();
        let next_seq = seg.seq_id;
        let next_n = self
            .effective_num_nodes
            .max(seg.min_num_nodes)
            .max(names_override.as_ref().map_or(0, |v| v.len()));
        let (next_names, next_cache) = match names_override {
            Some(ov) => (Some(ov), Arc::new(OnceLock::new())),
            None => (
                self.node_names_override.clone(),
                Arc::clone(&self.override_name_to_id),
            ),
        };
        next_segs.push(seg);
        Ok(Self {
            revision: next_revision(),
            counts,
            base: Arc::clone(&self.base),
            segments: Arc::new(next_segs),
            applied_seq: next_seq,
            effective_num_nodes: next_n,
            node_names_override: next_names,
            override_name_to_id: next_cache,
        })
    }

    /// Approximate total degree (out + in) of `node_id` in $O(1)$ for hub penalty estimation.
    #[inline]
    pub fn approx_total_degree(&self, node_id: usize) -> Result<u32> {
        if node_id < self.base.num_nodes {
            let out_d = self.base.degrees[node_id];
            let in_d = if self.base.directed {
                self.base.incoming_csc()?.in_degrees[node_id]
            } else {
                0
            };
            Ok(out_d.saturating_add(in_d))
        } else {
            Ok(1)
        }
    }
}
