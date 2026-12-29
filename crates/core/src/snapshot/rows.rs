//! Merge newest-to-oldest pair replacements and selective tombstones.
//! Sorted base rows stream directly, so editing a hub buffers only its delta.
use super::{GraphSnapshot, MicroDeltaSegment, Result, SnapshotRowScratch};

#[derive(Clone, Copy, Debug)]
pub(crate) struct RowEdge {
    neighbor: u32,
    weight: f32,
    timestamp_ms: Option<i64>,
    edge_type: u16,
    seq: i64,
    pub(crate) base_pos: usize,
}

impl RowEdge {
    pub(crate) fn replacement(
        neighbor: u32,
        weight: f32,
        timestamp_ms: Option<i64>,
        edge_type: u16,
        seq: i64,
    ) -> Self {
        Self {
            neighbor,
            weight,
            timestamp_ms,
            edge_type,
            seq,
            base_pos: usize::MAX,
        }
    }
    /// The caller supplies resolved replacements and the mask for older records.
    /// Preserve base positions so parallel edges and property rows stay aligned.
    pub(crate) fn merge(
        merged: &mut Vec<Self>,
        sorted: bool,
        base_row: impl Iterator<Item = Self>,
        hidden: impl Fn(u32, i64) -> bool,
        mut f: impl FnMut(Self),
    ) {
        if !sorted {
            for edge in base_row {
                if !hidden(edge.neighbor, edge.seq) {
                    merged.push(edge);
                }
            }
            merged.sort_unstable_by_key(|edge| (edge.neighbor, edge.base_pos));
            merged.iter().copied().for_each(f);
            return;
        }

        merged.sort_unstable_by_key(|edge| edge.neighbor);
        let mut delta = merged.iter().copied().peekable();
        for edge in base_row {
            let v = edge.neighbor;
            while let Some(edge) = delta.next_if(|edge| edge.neighbor < v) {
                f(edge);
            }
            if !hidden(v, edge.seq) {
                f(edge);
            }
        }
        delta.for_each(f);
    }

    pub(crate) fn from_base(base: &crate::CsrGraph, neighbor: u32, pos: usize) -> RowEdge {
        RowEdge {
            neighbor,
            weight: base.weights[pos],
            timestamp_ms: base.timestamps_ms.as_ref().map(|t| t[pos]),
            edge_type: base.edge_type_at(pos),
            seq: base.edge_seq_id_at(pos),
            base_pos: pos,
        }
    }

    pub(crate) fn from_chunk(chunk: &crate::CsrChunk, pos: usize) -> Self {
        Self {
            neighbor: chunk.indices[pos],
            weight: chunk.weights[pos],
            timestamp_ms: chunk.timestamps_ms.as_ref().map(|ts| ts[pos]),
            edge_type: chunk.edge_type_at(pos),
            seq: chunk.edge_seq_id_at(pos),
            base_pos: pos,
        }
    }

    fn visit(self, f: &mut impl FnMut(u32, f32, Option<i64>, u16, i64)) {
        f(
            self.neighbor,
            self.weight,
            self.timestamp_ms,
            self.edge_type,
            self.seq,
        );
    }

    pub(crate) fn values(self) -> (u32, f32, Option<i64>, u16, i64) {
        (
            self.neighbor,
            self.weight,
            self.timestamp_ms,
            self.edge_type,
            self.seq,
        )
    }
}

impl SnapshotRowScratch {
    fn collect_delta<'a>(
        &mut self,
        newest: impl Iterator<Item = &'a MicroDeltaSegment>,
        node: u32,
        incoming: bool,
    ) {
        self.seen_or_deleted.clear();
        self.removed.clear();
        self.merged.clear();
        for seg in newest {
            let touched = if incoming {
                &seg.touched_in
            } else {
                &seg.touched_out
            };
            if !touched.contains(node) {
                continue;
            }
            let span = if incoming {
                seg.incoming_range(node)
            } else {
                seg.outgoing_range(node)
            };
            if let Some((start, end)) = span {
                for slot in start..end {
                    let (pos, neighbor) = if incoming {
                        let pos = seg.in_edge_pos[slot] as usize;
                        (pos, seg.sources[pos])
                    } else {
                        (slot, seg.indices[slot])
                    };
                    let seq = seg.edge_seq_ids[pos];
                    // Deleting a replacement must not reveal its masked base edges.
                    if self.seen_or_deleted.insert(neighbor)
                        && !self.removed.contains(&(neighbor, seq))
                    {
                        self.merged.push(RowEdge {
                            neighbor,
                            weight: seg.weights[pos],
                            timestamp_ms: seg.timestamps_ms.as_ref().map(|t| t[pos]),
                            edge_type: seg.edge_types[pos],
                            seq,
                            base_pos: usize::MAX,
                        });
                    }
                }
            }
            let deleted = if incoming {
                &seg.rev_tombstones
            } else {
                &seg.tombstones
            };
            let start = deleted.partition_point(|&(u, _)| u < node);
            for &(u, v) in &deleted[start..] {
                if u != node {
                    break;
                }
                self.seen_or_deleted.insert(v);
            }
            for id in seg.removed_row(node, incoming) {
                self.removed.insert((id.dst, id.edge_seq_id));
            }
        }
    }

    /// Merge a global row from either a resident CSR or one local disk block.
    pub(crate) fn merge_outgoing<'a>(
        &mut self,
        u: u32,
        sorted: bool,
        newest: impl Iterator<Item = &'a MicroDeltaSegment>,
        base_row: impl Iterator<Item = RowEdge>,
        f: impl FnMut(RowEdge),
    ) {
        self.collect_delta(newest, u, false);
        let seen = &self.seen_or_deleted;
        let removed = &self.removed;
        RowEdge::merge(
            &mut self.merged,
            sorted,
            base_row,
            |v, seq| seen.contains(&v) || removed.contains(&(v, seq)),
            f,
        );
    }

    fn hidden(&self, neighbor: u32, seq: i64) -> bool {
        self.seen_or_deleted.contains(&neighbor) || self.removed.contains(&(neighbor, seq))
    }
}

impl GraphSnapshot {
    /// Visit outgoing occurrences in destination order, retaining the base order of ties.
    pub fn visit_outgoing_row<F>(&self, node_id: usize, f: F)
    where
        F: FnMut(u32, f32, Option<i64>, u16, i64),
    {
        self.visit_outgoing_row_with_scratch(node_id, &mut SnapshotRowScratch::new(), f);
    }

    /// Reuse the delta workspace across vertices.
    pub fn visit_outgoing_row_with_scratch<F>(
        &self,
        node_id: usize,
        scratch: &mut SnapshotRowScratch,
        mut f: F,
    ) where
        F: FnMut(u32, f32, Option<i64>, u16, i64),
    {
        self.visit_outgoing_origins(node_id, scratch, |edge| edge.visit(&mut f));
    }

    pub(super) fn visit_outgoing_origins(
        &self,
        node_id: usize,
        scratch: &mut SnapshotRowScratch,
        mut f: impl FnMut(RowEdge),
    ) {
        if node_id >= self.effective_num_nodes {
            return;
        }
        let u = node_id as u32;
        let base_row = if node_id < self.base.num_nodes {
            self.base.indptr[node_id] as usize..self.base.indptr[node_id + 1] as usize
        } else {
            0..0
        };
        if self.base.rows_sorted && !self.segments.iter().any(|seg| seg.touched_out.contains(u)) {
            for pos in base_row {
                f(RowEdge::from_base(&self.base, self.base.indices[pos], pos));
            }
            return;
        }

        scratch.merge_outgoing(
            u,
            self.base.rows_sorted,
            self.segments.iter().rev().map(AsRef::as_ref),
            base_row.map(|pos| RowEdge::from_base(&self.base, self.base.indices[pos], pos)),
            f,
        );
    }

    /// Visit incoming occurrences. Directed traversal pins the CSC before any callback.
    pub fn visit_incoming_row<F>(&self, node_id: usize, f: F) -> Result<()>
    where
        F: FnMut(u32, f32, Option<i64>, u16, i64),
    {
        self.visit_incoming_row_with_scratch(node_id, &mut SnapshotRowScratch::new(), f)
    }

    /// Reuse the same scratch for either orientation.
    pub fn visit_incoming_row_with_scratch<F>(
        &self,
        node_id: usize,
        scratch: &mut SnapshotRowScratch,
        mut f: F,
    ) -> Result<()>
    where
        F: FnMut(u32, f32, Option<i64>, u16, i64),
    {
        if node_id >= self.effective_num_nodes {
            return Ok(());
        }
        if !self.base.directed {
            self.visit_outgoing_row_with_scratch(node_id, scratch, f);
            return Ok(());
        }
        let index = (node_id < self.base.num_nodes)
            .then(|| self.base.incoming_csc())
            .transpose()?;
        let dst = node_id as u32;
        let dirty = self.segments.iter().any(|seg| seg.touched_in.contains(dst));
        if dirty {
            scratch.collect_delta(self.segments.iter().rev().map(AsRef::as_ref), dst, true);
            for &edge in &scratch.merged {
                edge.visit(&mut f);
            }
        }
        if let Some(csc) = index {
            for slot in csc.indptr[node_id]..csc.indptr[node_id + 1] {
                let pos = csc.edge_ids[slot];
                let src = csc.srcs[slot];
                if !dirty || !scratch.hidden(src, self.base.edge_seq_id_at(pos)) {
                    RowEdge::from_base(&self.base, src, pos).visit(&mut f);
                }
            }
        }
        Ok(())
    }
}
