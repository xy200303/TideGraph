//! Resolve external keys against a pinned snapshot. Only publish metadata
//! once the segment, its counts and any threshold compaction have succeeded.
use super::{
    AHashMap, Arc, DeltaEdgeRecord, Error, GraphSnapshot, MicroDeltaSegment, Result, SnapshotSpace,
    SpaceManager,
};
use crate::pg::PgDeltaRow;

/// Batch-local key assignments. No persistent dictionary changes during decoding.
pub struct DeltaKeys<'a> {
    parent: &'a GraphSnapshot,
    assigned: AHashMap<String, u32>,
    added: Vec<String>,
}

impl<'a> DeltaKeys<'a> {
    pub fn new(parent: &'a GraphSnapshot) -> Self {
        Self {
            parent,
            assigned: AHashMap::new(),
            added: Vec::new(),
        }
    }

    pub fn resolve(&mut self, key: &str) -> Result<u32> {
        if key.is_empty() {
            return Err(Error::InvalidArgument("empty external node key".into()));
        }
        if let Some(id) = self
            .parent
            .lookup_node_id(key)
            .or_else(|| self.assigned.get(key).copied())
        {
            return Ok(id);
        }
        // A numeric mount has no external dictionary. Its existing IDs are
        // reserved, including isolated vertices, before any new keys are assigned.
        if let Ok(id) = key.parse::<u32>()
            && (id as usize) < self.parent.effective_num_nodes
            && self.parent.node_name(id as usize).is_none()
            && (key == "0" || !key.starts_with(['0', '+']))
        {
            return Ok(id);
        }
        let id = u32::try_from(
            self.parent
                .effective_num_nodes
                .saturating_add(self.added.len()),
        )
        .map_err(|_| Error::InvalidArgument("dictionary exceeds u32".into()))?;
        self.added.push(key.to_owned());
        self.assigned.insert(key.to_owned(), id);
        Ok(id)
    }

    fn finish(self) -> Option<Arc<Vec<String>>> {
        if self.added.is_empty() {
            return None;
        }
        let n = self.parent.effective_num_nodes;
        let mut names = Vec::with_capacity(n + self.added.len());
        names.extend((0..n).map(|i| {
            self.parent
                .node_name(i)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| i.to_string())
        }));
        names.extend(self.added);
        Some(Arc::new(names))
    }
}

impl SpaceManager {
    /// Publish a decoded batch only against the mount and version used to
    /// resolve its IDs. Slow CSR preparation does not hold the manager lock.
    pub fn commit_delta(
        &self,
        space: &SnapshotSpace,
        parent: &Arc<GraphSnapshot>,
        segment: MicroDeltaSegment,
        keys: DeltaKeys<'_>,
        compact: bool,
        cancel: &crate::CancellationToken,
    ) -> Result<super::ManagedSpaceInfo> {
        cancel.check()?;
        let _edit = space.begin_edit()?;
        if !Arc::ptr_eq(parent, &space.current.load_full())
            || !std::ptr::eq(parent.as_ref(), keys.parent)
        {
            return Err(Error::InvalidArgument("stale parent snapshot".into()));
        }
        let names = keys.finish();
        let next = space.prepare_segment(parent, Arc::new(segment), names.clone(), compact)?;
        if !Arc::ptr_eq(&self.publication, &space.publication) {
            return Err(Error::InvalidArgument(
                "snapshot belongs to another manager".into(),
            ));
        }
        let _publication = space.begin_install()?;
        let sid = space.space_id();
        // The mount is pinned by publication. Build the reply from this
        // exact generation, never by looking up the head after unlocking.
        let has_pg_sync = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?
            .get(sid)
            .is_some_and(|entry| entry.pg_sync.is_some());
        let info = Self::info_from_snapshot(sid, &next, has_pg_sync);
        // Once durable metadata advances the in-memory install must follow.
        cancel.check()?;
        if let Some(store) = &self.meta_store {
            store.publish_delta(
                sid,
                next.applied_seq,
                parent.effective_num_nodes,
                names.as_deref().map(Vec::as_slice),
            )?;
        }
        space.install(next);
        Ok(info)
    }

    pub(super) fn commit_external_rows(
        &self,
        space: &SnapshotSpace,
        parent: &Arc<GraphSnapshot>,
        rows: &[PgDeltaRow],
    ) -> Result<()> {
        let mut keys = DeltaKeys::new(parent);
        let mut last = AHashMap::<(u32, u32), &PgDeltaRow>::with_capacity(rows.len());
        let directed = parent.base.directed;
        let mut max_seq = parent.applied_seq;
        for row in rows {
            if row.seq_id <= parent.applied_seq || (!row.is_deleted && !row.weight.is_finite()) {
                return Err(Error::InvalidArgument(
                    "stale or invalid external delta row".into(),
                ));
            }
            max_seq = max_seq.max(row.seq_id);
            let u = keys.resolve(&row.src_key)?;
            let v = keys.resolve(&row.dst_key)?;
            let pair = if directed || u <= v { (u, v) } else { (v, u) };
            let winner = last.entry(pair).or_insert(row);
            if row.seq_id == winner.seq_id && row != *winner {
                return Err(Error::InvalidArgument(
                    "conflicting rows for the same pair and sequence".into(),
                ));
            }
            if row.seq_id > winner.seq_id {
                *winner = row;
            }
        }
        let mut upserts = Vec::with_capacity(last.len());
        let mut removals = Vec::new();
        for ((src, dst), row) in last {
            if row.is_deleted {
                removals.push((src, dst));
            } else {
                upserts.push(DeltaEdgeRecord {
                    src,
                    dst,
                    weight: row.weight,
                    timestamp_ms: row.timestamp_ms,
                    edge_type: row.edge_type,
                    edge_seq_id: row.seq_id,
                });
            }
        }
        let segment = MicroDeltaSegment::build(max_seq, &upserts, &removals, &[], directed)?;
        self.commit_delta(
            space,
            parent,
            segment,
            keys,
            false,
            &crate::CancellationToken::default(),
        )?;
        Ok(())
    }
}
