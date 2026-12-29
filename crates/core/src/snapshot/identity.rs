//! A provenance number identifies an edge only within an endpoint pair.
//! Never persist a CSR position as an identity across compaction or reindexing.
use super::{Arc, Error, GraphSnapshot, MicroDeltaSegment, Result, SnapshotSpace};

/// Select one occurrence in the pinned parent. Zero means no provenance.
/// Undirected callers supply either orientation exactly once.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EdgeIdentity {
    pub src: u32,
    pub dst: u32,
    pub edge_seq_id: i64,
}

impl EdgeIdentity {
    fn reverse(self) -> Self {
        Self {
            src: self.dst,
            dst: self.src,
            ..self
        }
    }
}

impl MicroDeltaSegment {
    /// Seal an identity-only removal batch. Its targets are checked against
    /// the parent when the segment is appended or committed by a SpaceManager.
    pub fn selective_removals(seq_id: i64, ids: &[EdgeIdentity], directed: bool) -> Result<Self> {
        Self::seal_targets(seq_id, crate::EdgeTargets::rows(ids), directed)
    }

    pub(crate) fn seal_targets(
        seq_id: i64,
        ids: crate::EdgeTargets<'_>,
        directed: bool,
    ) -> Result<Self> {
        if ids.iter().len() == 0 {
            return Err(Error::InvalidArgument("edge removal batch is empty".into()));
        }
        let mut seg = Self::build(seq_id, &[], &[], &[], directed)?;
        seg.extend_removals(ids)?;
        seg.finish_removals()
    }

    pub(super) fn extend_removals(&mut self, ids: crate::EdgeTargets<'_>) -> Result<()> {
        let directed = self.directed;
        let mut insert = |id: EdgeIdentity| {
            self.removed_edges.push(id);
            self.rev_removed_edges.push(id.reverse());
            self.touched_out.insert(id.src);
            self.touched_in.insert(id.dst);
        };
        for id in ids.iter() {
            if id.edge_seq_id == 0 {
                return Err(Error::InvalidArgument("missing edge identity".into()));
            }
            insert(id);
            if !directed && id.src != id.dst {
                insert(id.reverse());
            }
        }
        Ok(())
    }

    pub(super) fn finish_removals(mut self) -> Result<Self> {
        self.removed_edges.sort_unstable();
        self.rev_removed_edges.sort_unstable();
        if self.removed_edges.windows(2).any(|p| p[0] == p[1]) {
            return Err(Error::InvalidArgument("duplicate edge removal".into()));
        }
        Ok(self)
    }

    pub(crate) fn removed_edges(&self) -> &[EdgeIdentity] {
        &self.removed_edges
    }

    pub(crate) fn max_removed_in_row(&self) -> usize {
        self.removed_edges
            .chunk_by(|a, b| a.src == b.src)
            .map(<[_]>::len)
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn removed_row(&self, u: u32, incoming: bool) -> &[EdgeIdentity] {
        let ids = if incoming {
            &self.rev_removed_edges
        } else {
            &self.removed_edges
        };
        &ids[ids.partition_point(|id| id.src < u)..ids.partition_point(|id| id.src <= u)]
    }
}

impl SnapshotSpace {
    /// Atomically remove only the requested occurrences. Re-read and resolve
    /// IDs on conflict, even after reindexing at an unchanged watermark.
    pub fn remove_edges_by_id(
        &self,
        parent: &Arc<GraphSnapshot>,
        seq_id: i64,
        ids: &[EdgeIdentity],
    ) -> Result<Arc<GraphSnapshot>> {
        let seg = MicroDeltaSegment::selective_removals(seq_id, ids, parent.base.directed)?;
        let _guard = self.begin_edit()?;
        let cur = self.current.load_full();
        if !Arc::ptr_eq(parent, &cur) {
            return Err(Error::InvalidArgument("stale parent snapshot".into()));
        }
        self.publish_segment(parent, Arc::new(seg), None)
    }
}
