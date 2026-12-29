//! Tiered Micro-CSR lock-free MVCC graph snapshots (`ArcSwap`), Read-Your-Writes
//! `min_required_seq` watermark synchronization, automatic `u32` vertex hole compaction,
//! and multi-tenant idle space hibernation (`mmap` instant wakeup).
//!
//! Design:
//! - **L0 Base (`Arc<CsrGraph>`)**: Immutable 64B-aligned CSR holding bulk edges, optional
//!   `node_types`, `edge_types`, `edge_seq_ids`, and `timestamps_ms`. Never copied on delta writes.
//! - **L1 Micro-Segments (`Arc<Vec<Arc<MicroDeltaSegment>>>`)**: Each `apply_delta` batch seals its
//!   mutations into a tiny, immutable, destination-sorted [`MicroDeltaSegment`] (indexing both
//!   outgoing and incoming spans) and appends an `Arc` pointer to the segment list before swapping
//!   [`ArcSwap<GraphSnapshot>`]. Previous segments and `base` incur **zero byte copies**, and
//!   concurrent readers execute wait-free (`ArcSwap::load_full()`).
//! - **Background / Threshold Compaction & Hole Reclamation**: When `segments.len()` or total
//!   buffered delta edges reach threshold (or on explicit `compact`), `base + segments` merge into
//!   a fresh `Arc<CsrGraph>` without blocking active readers. When deleted vertices leave `> 50%`
//!   isolated internal `u32` holes, surviving vertices are optionally compacted back to `0..N_alive-1`
//!   and the space's `redb` dictionary is rewritten atomically.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use ahash::{AHashMap, AHashSet};
use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};

use crate::EdgeCounts;
use crate::catalog::DiskGraphCatalog;

mod commit;
mod compact;
pub use commit::DeltaKeys;
mod counts;
#[cfg(test)]
mod edits_tests;
mod identity;
pub(crate) mod rows;
mod segment;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use crate::meta_store::{LocalMetaStore, StoredSpaceManifest};
use crate::storage::{export_graph_ipc, import_graph_ipc_mmap};
pub use identity::EdgeIdentity;
mod removal_batch;
pub use removal_batch::RemovalBatch;
pub use segment::{DeltaEdgeRecord, MicroDeltaSegment};

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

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
    seen_or_deleted: AHashSet<u32>,
    removed: AHashSet<(u32, i64)>,
    merged: Vec<rows::RowEdge>,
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
    counts: EdgeCounts,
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

/// Lock-free MVCC space handle wrapping [`ArcSwap<GraphSnapshot>`] with serialized delta appends,
/// Read-Your-Writes watermark catch-up, and automatic tiered segment compaction.
pub struct SnapshotSpace {
    space_id: String,
    current: ArcSwap<GraphSnapshot>,
    retired: Mutex<bool>,
    publication: Arc<Mutex<()>>,
    detached: AtomicBool,
    restored_from: Option<PathBuf>,
    last_access_ms: AtomicI64,
    max_segments: usize,
    max_delta_entries: usize,
}

impl SnapshotSpace {
    /// Create a new [`SnapshotSpace`] rooted at `initial`.
    pub fn new(space_id: impl Into<String>, initial: GraphSnapshot) -> Self {
        Self {
            space_id: space_id.into(),
            current: ArcSwap::from_pointee(initial),
            retired: Mutex::new(false),
            publication: Arc::new(Mutex::new(())),
            detached: AtomicBool::new(false),
            restored_from: None,
            last_access_ms: AtomicI64::new(now_unix_ms()),
            max_segments: 16,
            max_delta_entries: 100_000,
        }
    }

    /// Space identifier (`kg_spaces.id`).
    #[inline]
    pub fn space_id(&self) -> &str {
        &self.space_id
    }

    /// Configure auto-compaction thresholds (`max_segments`, `max_delta_entries`).
    pub fn with_thresholds(mut self, max_segments: usize, max_delta_entries: usize) -> Self {
        self.max_segments = max_segments.max(1);
        self.max_delta_entries = max_delta_entries.max(1);
        self
    }

    /// Wait-free $O(1)$ load of the latest immutable [`GraphSnapshot`].
    #[inline]
    pub fn load(&self) -> Arc<GraphSnapshot> {
        self.last_access_ms.store(now_unix_ms(), Ordering::Relaxed);
        self.current.load_full()
    }

    /// Latest contiguous sequence ID (`applied_seq`) reflected in this space.
    #[inline]
    pub fn applied_seq(&self) -> i64 {
        self.current.load().applied_seq
    }

    /// Last access timestamp in Unix epoch milliseconds (used for idle LRU hibernation).
    #[inline]
    pub fn last_access_unix_ms(&self) -> i64 {
        self.last_access_ms.load(Ordering::Relaxed)
    }

    /// Enforce **Read-Your-Writes** consistency: if `min_required_seq > applied_seq`, invokes
    /// `catch_up` under the space's single-flight write mutex and verifies the resulting watermark.
    pub fn ensure_min_seq<F>(
        &self,
        min_required_seq: i64,
        catch_up: F,
    ) -> Result<Arc<GraphSnapshot>>
    where
        F: FnOnce(&Self, i64) -> Result<()>,
    {
        let fast = self.load();
        if min_required_seq <= fast.applied_seq {
            return Ok(fast);
        }
        catch_up(self, min_required_seq)?;
        let after = self.load();
        if after.applied_seq < min_required_seq {
            return Err(Error::Runtime(format!(
                "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                self.space_id, after.applied_seq, min_required_seq
            )));
        }
        Ok(after)
    }

    fn managed(mut self, manager: &SpaceManager) -> Self {
        self.publication = Arc::clone(&manager.publication);
        self
    }

    // Replacement must not wait for a writer while holding publication.
    // A writer may prepare off-lock, then check its mount under this same gate.
    fn check_attached(&self) -> Result<()> {
        if self.detached.load(Ordering::Acquire) {
            return Err(Error::InvalidArgument(
                "space has been replaced or unmounted".into(),
            ));
        }
        Ok(())
    }

    fn begin_install(&self) -> Result<std::sync::MutexGuard<'_, ()>> {
        let guard = self
            .publication
            .lock()
            .map_err(|_| Error::Internal("space publication lock poisoned".into()))?;
        self.check_attached()?;
        Ok(guard)
    }

    fn begin_edit(&self) -> Result<std::sync::MutexGuard<'_, bool>> {
        let guard = self
            .retired
            .lock()
            .map_err(|_| Error::Internal("SnapshotSpace writer lock poisoned".into()))?;
        self.check_attached()?;
        if *guard {
            return Err(Error::InvalidArgument(
                "space has hibernated, reacquire its current handle".into(),
            ));
        }
        Ok(guard)
    }

    /// Seal and atomically publish an incremental delta batch as a new [`MicroDeltaSegment`]
    /// (auto-compacting if `max_segments` or `max_delta_entries` is exceeded).
    pub fn apply_delta(
        &self,
        seq_id: i64,
        upserts: &[DeltaEdgeRecord],
        removals: &[(u32, u32)],
        node_types: &[(u32, u16)],
        names_override: Option<Arc<Vec<String>>>,
    ) -> Result<Arc<GraphSnapshot>> {
        let _guard = self.begin_edit()?;
        let cur = self.current.load_full();
        let seg = Arc::new(MicroDeltaSegment::build(
            seq_id,
            upserts,
            removals,
            node_types,
            cur.base.directed,
        )?);
        self.publish_segment(&cur, seg, names_override)
    }

    // Caller holds begin_edit() through validation, optional compaction and publication.
    fn publish_segment(
        &self,
        cur: &GraphSnapshot,
        seg: Arc<MicroDeltaSegment>,
        names_override: Option<Arc<Vec<String>>>,
    ) -> Result<Arc<GraphSnapshot>> {
        let next = self.prepare_segment(cur, seg, names_override, false)?;
        let _publication = self.begin_install()?;
        Ok(self.install(next))
    }

    fn prepare_segment(
        &self,
        cur: &GraphSnapshot,
        seg: Arc<MicroDeltaSegment>,
        names_override: Option<Arc<Vec<String>>>,
        compact: bool,
    ) -> Result<Arc<GraphSnapshot>> {
        let next = cur.with_appended_segment(seg, names_override)?;
        let final_snap = if compact
            || next.segments.len() >= self.max_segments
            || next.pending_delta_entries() >= self.max_delta_entries
        {
            let merged_csr = next.materialize_csr()?;
            Arc::new(GraphSnapshot::from_base(
                Arc::new(merged_csr),
                next.applied_seq,
            ))
        } else {
            Arc::new(next)
        };

        Ok(final_snap)
    }

    fn install(&self, next: Arc<GraphSnapshot>) -> Arc<GraphSnapshot> {
        self.current.store(Arc::clone(&next));
        self.last_access_ms.store(now_unix_ms(), Ordering::Relaxed);
        next
    }

    /// Compact all pending [`MicroDeltaSegment`]s into a fresh base [`CsrGraph`], optionally
    /// reclaiming internal `u32` holes and exporting to Arrow IPC (`ipc_out`).
    pub fn compact(
        &self,
        reclaim_holes: bool,
        hole_ratio_threshold: f32,
        min_nodes_for_reindex: usize,
        meta_store: Option<&LocalMetaStore>,
        ipc_out: Option<&Path>,
    ) -> Result<(Arc<GraphSnapshot>, bool)> {
        let _guard = self.begin_edit()?;
        let cur = self.current.load_full();
        let (base, did_reindex) = if reclaim_holes {
            let report =
                cur.compact_with_hole_reclaim(hole_ratio_threshold, min_nodes_for_reindex)?;
            (
                Arc::new(report.compacted_csr),
                report.reindexed_old_ids.is_some(),
            )
        } else {
            (cur.materialize_csr_arc()?, false)
        };
        // Publish data before the recovery pointer. Reject unrepresentable
        // paths instead of persisting a lossy path to a different file.
        let path = ipc_out
            .map(|p| {
                p.to_str()
                    .ok_or_else(|| Error::InvalidArgument("snapshot path must be UTF-8".into()))
            })
            .transpose()?;
        if let Some(p) = ipc_out {
            export_graph_ipc(&base, p)?;
        }
        let _publication = self.begin_install()?;
        if let Some(store) = meta_store {
            if did_reindex {
                store.publish_dictionary(
                    &self.space_id,
                    Some((cur.applied_seq, path)),
                    |insert| {
                        for name in base.node_names.as_deref().unwrap_or_default() {
                            insert(name)?;
                        }
                        Ok(())
                    },
                )?;
            } else {
                store.set_watermark(&self.space_id, cur.applied_seq, path)?;
            }
        }
        let fresh = Arc::new(GraphSnapshot::from_base(base, cur.applied_seq));
        self.current.store(Arc::clone(&fresh));
        Ok((fresh, did_reindex))
    }
}

/// Summary status of a multi-tenant graph space managed by [`SpaceManager`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedSpaceInfo {
    pub space_id: String,
    pub num_nodes: usize,
    /// Visible adjacency entries at applied_seq. Buffered edits are counted separately.
    pub num_edges: usize,
    pub logical_num_edges: usize,
    pub num_self_loops: usize,
    pub pending_segments: usize,
    pub pending_delta_entries: usize,
    pub applied_seq: i64,
    pub directed: bool,
    pub hibernated: bool,
    pub has_pg_sync: bool,
    #[serde(default)]
    pub disk_scanned: bool,
    #[serde(default)]
    pub resident_bytes: usize,
}

mod hibernate;

#[derive(Clone)]
struct SpacePgSyncConfig {
    pub dsn: String,
    /// SQL template accepting `{last_seq}` placeholder (or standard `SELECT seq_id, src, dst, weight...`).
    pub delta_query_template: String,
}

enum SpaceResidency {
    Resident(Arc<SnapshotSpace>),
    Hibernated {
        ipc_prefix: PathBuf,
        applied_seq: i64,
        num_nodes: usize,
        counts: EdgeCounts,
        directed: bool,
    },
    DiskScanned {
        catalog: Arc<DiskGraphCatalog>,
        applied_seq: i64,
    },
}

struct ManagedSpaceEntry {
    residency: SpaceResidency,
    pg_sync: Option<SpacePgSyncConfig>,
    pipeline_lock: Arc<Mutex<()>>,
}

/// Multi-tenant graph space manager with `ArcSwap` lock-free reads, Read-Your-Writes PG delta
/// catch-up, single-flight per-space pipeline locks, byte-budgeted LRU `mmap` hibernation,
/// and automatic restart manifest recovery from `redb`.
pub struct SpaceManager {
    spaces: RwLock<BTreeMap<String, ManagedSpaceEntry>>,
    // Serialize the redb commit with its in-memory swap. Readers do not
    // take this lock while a mount streams a dictionary into redb.
    publication: Arc<Mutex<()>>,
    cache_dir: PathBuf,
    meta_store: Option<LocalMetaStore>,
    max_resident_spaces: usize,
    max_resident_bytes: Option<usize>,
    idle_ttl_ms: i64,
}

impl SpaceManager {
    /// Construct a [`SpaceManager`] storing hibernated Arrow IPC snapshots under `cache_dir`.
    pub fn new(
        cache_dir: PathBuf,
        meta_store: Option<LocalMetaStore>,
        max_resident_spaces: usize,
        idle_ttl_ms: i64,
    ) -> Self {
        Self::with_memory_budget(
            cache_dir,
            meta_store,
            max_resident_spaces,
            None,
            idle_ttl_ms,
        )
    }

    /// Construct a [`SpaceManager`] with an optional hard resident heap byte budget (`max_resident_bytes`)
    /// and automatically recover any previously hibernated spaces recorded in `meta_store`.
    pub fn with_memory_budget(
        cache_dir: PathBuf,
        meta_store: Option<LocalMetaStore>,
        max_resident_spaces: usize,
        max_resident_bytes: Option<usize>,
        idle_ttl_ms: i64,
    ) -> Self {
        let mut recovered = BTreeMap::new();
        if let Some(ref store) = meta_store
            && let Ok(manifests) = store.list_space_manifests()
        {
            for m in manifests {
                let prefix = PathBuf::from(&m.ipc_prefix);
                // Read just the immutable IPC index. A mismatched manifest
                // cannot supply counts for a different snapshot.
                if Self::owns_snapshot(&cache_dir, &m.space_id, &prefix)
                    && prefix.with_extension("edges.arrow").exists()
                    && let Ok(index) = crate::ipc::IpcGraph::open(&prefix)
                    && index.directed == m.directed
                    && index.counts.entries == m.num_edges
                    && index.num_nodes() == m.num_nodes
                {
                    recovered.insert(
                        m.space_id,
                        ManagedSpaceEntry {
                            residency: SpaceResidency::Hibernated {
                                ipc_prefix: prefix,
                                applied_seq: m.applied_seq,
                                num_nodes: m.num_nodes,
                                counts: index.counts,
                                directed: m.directed,
                            },
                            pg_sync: None,
                            pipeline_lock: Arc::new(Mutex::new(())),
                        },
                    );
                }
            }
        }
        Self {
            spaces: RwLock::new(recovered),
            publication: Arc::new(Mutex::new(())),
            cache_dir,
            meta_store,
            max_resident_spaces: max_resident_spaces.max(1),
            max_resident_bytes: max_resident_bytes.filter(|&b| b > 0),
            idle_ttl_ms: idle_ttl_ms.max(1_000),
        }
    }

    /// Configured cache directory root for hibernated Arrow IPC space files.
    #[inline]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Configured maximum resident byte budget, if any.
    #[inline]
    pub fn max_resident_bytes(&self) -> Option<usize> {
        self.max_resident_bytes
    }

    /// Total estimated heap memory currently occupied by all resident graph spaces in bytes.
    pub fn resident_memory_bytes(&self) -> usize {
        let Ok(guard) = self.spaces.read() else {
            return 0;
        };
        guard
            .values()
            .map(|e| match e.residency {
                SpaceResidency::Resident(ref sp) => sp.load().estimated_heap_bytes(),
                SpaceResidency::Hibernated { .. } | SpaceResidency::DiskScanned { .. } => 0,
            })
            .sum()
    }

    /// Borrow the optional embedded `redb` [`LocalMetaStore`].
    #[inline]
    pub fn meta_store(&self) -> Option<&LocalMetaStore> {
        self.meta_store.as_ref()
    }

    fn detach(entry: Option<&ManagedSpaceEntry>) {
        if let Some(SpaceResidency::Resident(space)) = entry.map(|e| &e.residency) {
            space.detached.store(true, Ordering::Release);
        }
    }

    fn begin_publication(&self) -> Result<std::sync::MutexGuard<'_, ()>> {
        self.publication
            .lock()
            .map_err(|_| Error::Internal("space publication lock poisoned".into()))
    }

    /// Publish a resident graph with its sequence and optional upstream query.
    pub fn mount_space(
        &self,
        space_id: &str,
        base_csr: CsrGraph,
        applied_seq: i64,
        pg_dsn: Option<String>,
        pg_delta_query_template: Option<String>,
    ) -> Result<ManagedSpaceInfo> {
        let sid = space_id.trim();
        if sid.is_empty() {
            return Err(Error::InvalidArgument("space_id must not be empty".into()));
        }

        let publication = self.begin_publication()?;
        // Two graphs of equal size may have unrelated ID maps. A fresh
        // numeric mount cannot inherit external labels from the old snapshot.
        if let Some(store) = &self.meta_store {
            store.publish_dictionary(sid, Some((applied_seq, None)), |insert| {
                for name in base_csr.node_names.as_deref().unwrap_or_default() {
                    insert(name)?;
                }
                Ok(())
            })?;
        }

        let snap = GraphSnapshot::from_base(Arc::new(base_csr), applied_seq);
        let space = Arc::new(SnapshotSpace::new(sid, snap).managed(self));
        let pg_sync = match (pg_dsn, pg_delta_query_template) {
            (Some(dsn), Some(tpl)) if !dsn.trim().is_empty() && !tpl.trim().is_empty() => {
                Some(SpacePgSyncConfig {
                    dsn,
                    delta_query_template: tpl,
                })
            }
            _ => None,
        };

        let info = Self::info_from_resident(sid, &space, pg_sync.is_some());
        let previous = {
            let mut guard = self
                .spaces
                .write()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard.insert(
                sid.to_string(),
                ManagedSpaceEntry {
                    residency: SpaceResidency::Resident(space),
                    pg_sync,
                    pipeline_lock: Arc::new(Mutex::new(())),
                },
            )
        };
        Self::detach(previous.as_ref());
        drop(publication);
        if let Some(previous) = previous {
            self.retire_snapshot(sid, &previous);
        }
        let _ = self.enforce_resident_cap(Some(sid));
        Ok(info)
    }

    /// Mount a named read-only [`DiskGraphCatalog`] without copying its adjacency arrays.
    pub fn mount_disk_catalog(
        &self,
        space_id: &str,
        catalog: Arc<DiskGraphCatalog>,
        applied_seq: i64,
    ) -> Result<ManagedSpaceInfo> {
        let sid = space_id.trim();
        if sid.is_empty() {
            return Err(Error::InvalidArgument("space_id must not be empty".into()));
        }
        let publication = self.begin_publication()?;
        if let Some(ref store) = self.meta_store {
            store.publish_dictionary(sid, Some((applied_seq, None)), |insert| {
                catalog.visit_node_names(insert)
            })?;
        }
        let info = ManagedSpaceInfo {
            space_id: sid.to_string(),
            num_nodes: catalog.num_nodes,
            num_edges: catalog.num_edges,
            logical_num_edges: catalog.edge_counts().logical,
            num_self_loops: catalog.edge_counts().self_loops,
            pending_segments: 0,
            pending_delta_entries: 0,
            applied_seq,
            directed: catalog.directed,
            hibernated: false,
            has_pg_sync: false,
            disk_scanned: true,
            resident_bytes: 0,
        };
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let previous = guard.insert(
            sid.to_string(),
            ManagedSpaceEntry {
                residency: SpaceResidency::DiskScanned {
                    catalog,
                    applied_seq,
                },
                pg_sync: None,
                pipeline_lock: Arc::new(Mutex::new(())),
            },
        );
        drop(guard);
        Self::detach(previous.as_ref());
        drop(publication);
        if let Some(previous) = previous {
            self.retire_snapshot(sid, &previous);
        }
        Ok(info)
    }

    /// If `space_id` is mounted as an out-of-core `< 1 MB` [`DiskGraphCatalog`], return `(catalog, applied_seq)`.
    pub fn get_disk_catalog(&self, space_id: &str) -> Result<Option<(Arc<DiskGraphCatalog>, i64)>> {
        let sid = space_id.trim();
        let guard = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        Ok(guard.get(sid).and_then(|e| match e.residency {
            SpaceResidency::DiskScanned {
                ref catalog,
                applied_seq,
            } => Some((Arc::clone(catalog), applied_seq)),
            _ => None,
        }))
    }

    /// Unmount and drop `space_id` (removing any hibernated Arrow IPC cache files and persisted manifest).
    pub fn unmount_space(&self, space_id: &str) -> Result<bool> {
        let sid = space_id.trim();
        let publication = self.begin_publication()?;
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        if let Some(store) = &self.meta_store {
            store.delete_space_manifest(sid)?;
        }
        let removed_entry = guard.remove(sid);
        let existed = removed_entry.is_some();
        drop(guard);
        Self::detach(removed_entry.as_ref());
        drop(publication);
        if let Some(entry) = removed_entry {
            self.retire_snapshot(sid, &entry);
        }
        Ok(existed)
    }

    /// Acquire the single-flight pipeline lock for `space_id` (returns `None` if another heavy
    /// pipeline is already running on `space_id`, preventing duplicate concurrent PG rebuilds).
    pub fn try_acquire_pipeline_lock(&self, space_id: &str) -> Result<Arc<Mutex<()>>> {
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        if let Some(entry) = guard.get(space_id.trim()) {
            return Ok(Arc::clone(&entry.pipeline_lock));
        }
        let empty = CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), true)?;
        let space = Arc::new(
            SnapshotSpace::new(
                space_id.trim(),
                GraphSnapshot::from_base(Arc::new(empty), 0),
            )
            .managed(self),
        );
        let lock = Arc::new(Mutex::new(()));
        guard.insert(
            space_id.trim().to_string(),
            ManagedSpaceEntry {
                residency: SpaceResidency::Resident(space),
                pg_sync: None,
                pipeline_lock: Arc::clone(&lock),
            },
        );
        Ok(lock)
    }

    /// Get the resident [`SnapshotSpace`] for `space_id`, transparently waking it via Arrow IPC
    /// `mmap` in milliseconds if it was hibernated.
    pub fn get_or_wake_space(&self, space_id: &str) -> Result<Arc<SnapshotSpace>> {
        let sid = space_id.trim();
        {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            let entry = guard
                .get(sid)
                .ok_or_else(|| Error::InvalidArgument(format!("space '{}' is not mounted", sid)))?;
            if let SpaceResidency::Resident(ref sp) = entry.residency {
                return Ok(Arc::clone(sp));
            }
            if matches!(entry.residency, SpaceResidency::DiskScanned { .. }) {
                return Err(Error::InvalidArgument(format!(
                    "space '{}' is mounted in read-only out-of-core scan_* mode",
                    sid
                )));
            }
        }

        // Wake hibernated space under write lock via Arrow IPC `mmap`:
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let entry = guard
            .get_mut(sid)
            .ok_or_else(|| Error::InvalidArgument(format!("space '{}' is not mounted", sid)))?;
        match entry.residency {
            SpaceResidency::Resident(ref sp) => Ok(Arc::clone(sp)),
            SpaceResidency::DiskScanned { .. } => Err(Error::InvalidArgument(format!(
                "space '{}' is mounted in read-only out-of-core scan_* mode",
                sid
            ))),
            SpaceResidency::Hibernated {
                ref ipc_prefix,
                applied_seq,
                ..
            } => {
                let csr = import_graph_ipc_mmap(ipc_prefix)?;
                let mut space =
                    SnapshotSpace::new(sid, GraphSnapshot::from_base(Arc::new(csr), applied_seq))
                        .managed(self);
                space.restored_from = Some(ipc_prefix.clone());
                let sp = Arc::new(space);
                entry.residency = SpaceResidency::Resident(Arc::clone(&sp));
                Ok(sp)
            }
        }
    }

    /// Obtain a Read-Your-Writes consistent [`GraphSnapshot`] (`applied_seq >= min_required_seq`),
    /// automatically pulling missing `seq_id > applied_seq` rows from PostgreSQL when configured.
    pub fn load_snapshot_at_least(
        &self,
        space_id: &str,
        min_required_seq: i64,
    ) -> Result<Arc<GraphSnapshot>> {
        let space = self.get_or_wake_space(space_id)?;
        let fast = space.load();
        if min_required_seq <= 0 || fast.applied_seq >= min_required_seq {
            return Ok(fast);
        }

        let pg_cfg = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard.get(space_id.trim()).and_then(|e| e.pg_sync.clone())
        };

        space.ensure_min_seq(min_required_seq, |sp, _target| {
            let Some(cfg) = pg_cfg else {
                return Ok(());
            };
            self.pull_and_apply_pg_delta(sp, &cfg)
        })
    }

    /// Explicitly trigger incremental PostgreSQL delta catch-up (`seq_id > applied_seq`) on `space_id`.
    pub fn sync_space_from_pg(
        &self,
        space_id: &str,
        override_dsn: Option<&str>,
        override_query: Option<&str>,
    ) -> Result<ManagedSpaceInfo> {
        let space = self.get_or_wake_space(space_id)?;
        let cfg = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            let stored = guard.get(space_id.trim()).and_then(|e| e.pg_sync.clone());
            match (override_dsn, override_query, stored) {
                (Some(d), Some(q), _) if !d.is_empty() && !q.is_empty() => SpacePgSyncConfig {
                    dsn: d.to_string(),
                    delta_query_template: q.to_string(),
                },
                (None, Some(q), Some(st)) if !q.is_empty() => SpacePgSyncConfig {
                    dsn: st.dsn,
                    delta_query_template: q.to_string(),
                },
                (_, _, Some(st)) => st,
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "space '{}' has no PostgreSQL delta sync DSN/query configured",
                        space_id
                    )));
                }
            }
        };
        self.pull_and_apply_pg_delta(&space, &cfg)?;
        self.space_info(space_id)
    }

    fn pull_and_apply_pg_delta(
        &self,
        space: &SnapshotSpace,
        cfg: &SpacePgSyncConfig,
    ) -> Result<()> {
        let parent = space.load();
        let cur_seq = parent.applied_seq;
        let sql = cfg
            .delta_query_template
            .replace("{last_seq}", &cur_seq.to_string());
        let rows = crate::pg::pull_pg_delta_rows(&cfg.dsn, &sql)?;
        if rows.is_empty() {
            return Ok(());
        }
        self.commit_external_rows(space, &parent, &rows)
    }

    /// Intern external string/UUID vertex keys for `rows` and apply them atomically to `space_id`.
    pub fn apply_external_delta_rows(
        &self,
        space_id: &str,
        rows: &[crate::pg::PgDeltaRow],
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let space = self.get_or_wake_space(space_id)?;
        self.commit_external_rows(&space, &space.load(), rows)
    }

    fn info_from_resident(
        space_id: &str,
        space: &SnapshotSpace,
        has_pg_sync: bool,
    ) -> ManagedSpaceInfo {
        Self::info_from_snapshot(space_id, &space.current.load(), has_pg_sync)
    }

    fn info_from_snapshot(
        space_id: &str,
        snap: &GraphSnapshot,
        has_pg_sync: bool,
    ) -> ManagedSpaceInfo {
        ManagedSpaceInfo {
            space_id: space_id.to_string(),
            num_nodes: snap.effective_num_nodes,
            num_edges: snap.counts.entries,
            logical_num_edges: snap.counts.logical,
            num_self_loops: snap.counts.self_loops,
            pending_segments: snap.segments.len(),
            pending_delta_entries: snap.pending_delta_entries(),
            applied_seq: snap.applied_seq,
            directed: snap.base.directed,
            hibernated: false,
            has_pg_sync,
            disk_scanned: false,
            resident_bytes: snap.estimated_heap_bytes(),
        }
    }

    /// Batch-resolve dense `u32` vertex IDs back to external `UUID`/string keys for `space_id` in
    /// $O(K)$ (resident in-memory names) or $O(K \log N)$ (`redb` dictionary without waking disk).
    /// Unmapped or out-of-bounds IDs resolve to `""`, preserving 1:1 positional alignment with `ids`.
    pub fn resolve_space_nodes(&self, space_id: &str, ids: &[u32]) -> Result<Vec<String>> {
        let sid = space_id.trim();
        if sid.is_empty() {
            return Err(Error::InvalidArgument("space_id must not be empty".into()));
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        // A resident generation owns all of its names. Filling gaps from
        // another dictionary can leak labels from a later live head.
        let resolve = |snap: &GraphSnapshot| {
            ids.iter()
                .map(|&id| snap.node_name(id as usize).unwrap_or_default().to_owned())
                .collect()
        };
        let publication = self.begin_publication()?;
        let spaces = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let Some(entry) = spaces.get(sid) else {
            // InternSpaceNodes also supports standalone metadata dictionaries.
            return self
                .meta_store
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument(format!("space '{sid}' is not mounted")))?
                .resolve_space_nodes(sid, ids);
        };
        let dictionary = |store: &LocalMetaStore, n: usize| -> Result<Vec<String>> {
            let mut names = store.resolve_space_nodes(sid, ids)?;
            for (&id, name) in ids.iter().zip(&mut names) {
                if id as usize >= n {
                    name.clear();
                }
            }
            Ok(names)
        };
        match &entry.residency {
            SpaceResidency::Resident(sp) => {
                let snap = sp.load();
                drop(spaces);
                drop(publication);
                Ok(resolve(&snap))
            }
            SpaceResidency::DiskScanned { catalog, .. } => {
                if let Some(store) = &self.meta_store {
                    return dictionary(store, catalog.num_nodes);
                }
                let catalog = Arc::clone(catalog);
                drop(spaces);
                drop(publication);
                let names = catalog.load_node_names()?;
                Ok(ids
                    .iter()
                    .map(|&id| {
                        names
                            .as_ref()
                            .and_then(|ns| ns.get(id as usize))
                            .cloned()
                            .unwrap_or_default()
                    })
                    .collect())
            }
            SpaceResidency::Hibernated {
                ipc_prefix,
                applied_seq,
                num_nodes,
                ..
            } => {
                if let Some(store) = &self.meta_store
                    && let Some(wm) = store.get_watermark(sid)?
                    && wm.last_seq_id == *applied_seq
                    && wm.snapshot_path.as_deref().map(Path::new) == Some(ipc_prefix.as_path())
                {
                    return dictionary(store, *num_nodes);
                }
                // A later live head may have appended keys beyond this checkpoint.
                drop(spaces);
                drop(publication);
                Ok(resolve(&self.get_or_wake_space(sid)?.load()))
            }
        }
    }

    /// Return metadata for a single `space_id`.
    pub fn space_info(&self, space_id: &str) -> Result<ManagedSpaceInfo> {
        let sid = space_id.trim();
        let guard = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let entry = guard
            .get(sid)
            .ok_or_else(|| Error::InvalidArgument(format!("space '{}' is not mounted", sid)))?;
        Ok(Self::describe_space(sid, entry))
    }

    fn describe_space(sid: &str, entry: &ManagedSpaceEntry) -> ManagedSpaceInfo {
        let has_pg = entry.pg_sync.is_some();
        let (num_nodes, counts, applied_seq, directed, hibernated) = match entry.residency {
            SpaceResidency::Resident(ref sp) => return Self::info_from_resident(sid, sp, has_pg),
            SpaceResidency::Hibernated {
                applied_seq,
                num_nodes,
                counts,
                directed,
                ..
            } => (num_nodes, counts, applied_seq, directed, true),
            SpaceResidency::DiskScanned {
                ref catalog,
                applied_seq,
            } => (
                catalog.num_nodes,
                catalog.edge_counts(),
                applied_seq,
                catalog.directed,
                false,
            ),
        };
        ManagedSpaceInfo {
            space_id: sid.to_string(),
            num_nodes,
            num_edges: counts.entries,
            logical_num_edges: counts.logical,
            num_self_loops: counts.self_loops,
            pending_segments: 0,
            pending_delta_entries: 0,
            applied_seq,
            directed,
            hibernated,
            has_pg_sync: has_pg,
            disk_scanned: !hibernated,
            resident_bytes: 0,
        }
    }

    /// List all mounted and hibernated graph spaces.
    pub fn list_spaces(&self) -> Result<Vec<ManagedSpaceInfo>> {
        let guard = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        Ok(guard
            .iter()
            .map(|(sid, entry)| Self::describe_space(sid, entry))
            .collect())
    }

    /// Hibernate spaces idle longer than `self.idle_ttl_ms` onto local Arrow IPC files, freeing RAM.
    pub fn evict_idle_spaces(&self) -> Result<usize> {
        let cutoff = now_unix_ms() - self.idle_ttl_ms;
        let candidates: Vec<String> = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard
                .iter()
                .filter_map(|(sid, entry)| match entry.residency {
                    SpaceResidency::Resident(ref sp) if sp.last_access_unix_ms() <= cutoff => {
                        Some(sid.clone())
                    }
                    _ => None,
                })
                .collect()
        };
        let mut count = 0;
        for sid in candidates {
            if self.hibernate_space(&sid)? {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Enforce both `max_resident_spaces` count limit and `max_resident_bytes` memory budget
    /// by hibernating the least-recently-accessed resident spaces onto `mmap`-ready Arrow IPC files.
    pub fn enforce_memory_budget(&self, pin_space_id: Option<&str>) -> Result<()> {
        self.enforce_resident_cap(pin_space_id)
    }

    fn enforce_resident_cap(&self, pin_space_id: Option<&str>) -> Result<()> {
        let mut resident_lru: Vec<(i64, usize, String)> = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard
                .iter()
                .filter_map(|(sid, entry)| match entry.residency {
                    SpaceResidency::Resident(ref sp) => Some((
                        sp.last_access_unix_ms(),
                        sp.load().estimated_heap_bytes(),
                        sid.clone(),
                    )),
                    SpaceResidency::Hibernated { .. } | SpaceResidency::DiskScanned { .. } => None,
                })
                .collect()
        };
        let mut cur_count = resident_lru.len();
        let mut cur_bytes: usize = resident_lru.iter().map(|&(_, b, _)| b).sum();
        let over_count = cur_count > self.max_resident_spaces;
        let over_bytes = self.max_resident_bytes.is_some_and(|cap| cur_bytes > cap);
        if !over_count && !over_bytes {
            return Ok(());
        }
        resident_lru.sort_unstable_by_key(|&(ts, _, _)| ts);
        for (_, bytes, sid) in resident_lru {
            let still_over_count = cur_count > self.max_resident_spaces;
            let still_over_bytes = self.max_resident_bytes.is_some_and(|cap| cur_bytes > cap);
            if !still_over_count && !still_over_bytes {
                break;
            }
            if pin_space_id == Some(sid.as_str()) {
                continue;
            }
            if self.hibernate_space(&sid)? {
                cur_count = cur_count.saturating_sub(1);
                cur_bytes = cur_bytes.saturating_sub(bytes);
            }
        }
        Ok(())
    }
}
