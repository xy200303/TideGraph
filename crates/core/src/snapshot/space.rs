//! Single-space lock-free MVCC snapshot container (`SnapshotSpace`).

use super::*;

/// Lock-free MVCC space handle wrapping [`ArcSwap<GraphSnapshot>`] with serialized delta appends,
/// Read-Your-Writes watermark catch-up, and automatic tiered segment compaction.
pub struct SnapshotSpace {
    space_id: String,
    pub(super) current: ArcSwap<GraphSnapshot>,
    pub(super) retired: Mutex<bool>,
    pub(super) publication: Arc<Mutex<()>>,
    pub(super) detached: AtomicBool,
    pub(super) restored_from: Option<PathBuf>,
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

    pub(super) fn managed(mut self, manager: &SpaceManager) -> Self {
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

    pub(super) fn begin_install(&self) -> Result<std::sync::MutexGuard<'_, ()>> {
        let guard = self
            .publication
            .lock()
            .map_err(|_| Error::Internal("space publication lock poisoned".into()))?;
        self.check_attached()?;
        Ok(guard)
    }

    pub(super) fn begin_edit(&self) -> Result<std::sync::MutexGuard<'_, bool>> {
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
    pub(super) fn publish_segment(
        &self,
        cur: &GraphSnapshot,
        seg: Arc<MicroDeltaSegment>,
        names_override: Option<Arc<Vec<String>>>,
    ) -> Result<Arc<GraphSnapshot>> {
        let next = self.prepare_segment(cur, seg, names_override, false)?;
        let _publication = self.begin_install()?;
        Ok(self.install(next))
    }

    pub(super) fn prepare_segment(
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

    pub(super) fn install(&self, next: Arc<GraphSnapshot>) -> Arc<GraphSnapshot> {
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
