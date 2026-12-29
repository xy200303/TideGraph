//! Visible adjacency counts belong to the same immutable version as its rows.
use super::{EdgeCounts, EdgeIdentity, Error, GraphSnapshot, MicroDeltaSegment, Result};

enum PairSource {
    Absent,
    Replacement(i64),
    Base,
}

impl GraphSnapshot {
    /// Read without scanning or compacting pending segments.
    pub fn edge_counts(&self) -> EdgeCounts {
        self.counts
    }

    // A pair replacement masks all older history, including selective removals.
    fn pair_source(
        &self,
        src: u32,
        dst: u32,
        mut removed: impl FnMut(&[EdgeIdentity]),
    ) -> PairSource {
        for prior in self.segments.iter().rev() {
            if !prior.touched_out.contains(src) {
                continue;
            }
            if let Some((start, end)) = prior.outgoing_range(src)
                && let Ok(i) = prior.indices[start..end].binary_search(&dst)
            {
                return PairSource::Replacement(prior.edge_seq_ids[start + i]);
            }
            if prior.has_tombstone(src, dst) {
                return PairSource::Absent;
            }
            let row = prior.removed_row(src, false);
            removed(
                &row[row.partition_point(|id| id.dst < dst)
                    ..row.partition_point(|id| id.dst <= dst)],
            );
        }
        PairSource::Base
    }

    fn visible_multiplicity(&self, src: u32, dst: u32) -> Result<usize> {
        let mut hidden = 0;
        let count = match self.pair_source(src, dst, |ids| hidden += ids.len()) {
            PairSource::Absent => 0,
            PairSource::Replacement(_) => 1,
            PairSource::Base => self.base.multiplicity(src, dst),
        };
        count
            .checked_sub(hidden)
            .ok_or_else(|| Error::Internal("invalid selective edge count".into()))
    }

    // Resolve a sorted batch once per affected pair. No per-edge row copies,
    // and no scan of unrelated neighbors in sorted CSR.
    fn validate_removals(&self, batch: &[EdgeIdentity]) -> Result<()> {
        use crate::Resource::Host;
        if batch.is_empty() {
            return Ok(());
        }
        // The segment owns only its resident arrays by validation time.
        // Reserve counters once for the largest pair, never per edge or row.
        let groups = || batch.chunk_by(|a, b| (a.src, a.dst) == (b.src, b.dst));
        let mut inline = [0u8; 64];
        let _quota;
        let mut heap = Vec::new();
        let bytes = if batch.len() <= inline.len() {
            batch.len()
        } else {
            groups().map(<[_]>::len).max().unwrap_or(0)
        };
        let counters: &mut [u8] = if bytes > inline.len() {
            _quota = self
                .base
                .resource_budget()
                .reserve_measured(&[(Host, bytes)], crate::Headroom::measure_host)?;
            heap.try_reserve_exact(bytes)
                .map_err(|_| Error::BudgetExceeded {
                    worker: "edge identity validation".into(),
                    resource: Host,
                    requested_bytes: bytes,
                    available_bytes: None,
                })?;
            heap.resize(bytes, 0u8);
            &mut heap
        } else {
            &mut inline
        };
        for ids in groups() {
            let EdgeIdentity { src, dst, .. } = ids[0];
            let mut already_deleted = false;
            let origin = self.pair_source(src, dst, |prior| {
                already_deleted |= ids.iter().any(|id| prior.binary_search(id).is_ok());
            });
            let matches = &mut counters[..ids.len()];
            matches.fill(0);
            let mut record = |seq| {
                if let Ok(i) = ids.binary_search_by_key(&seq, |id| id.edge_seq_id) {
                    matches[i] = matches[i].saturating_add(1);
                }
            };
            let u = src as usize;
            match origin {
                PairSource::Replacement(seq) => record(seq),
                PairSource::Base if u < self.base.num_nodes => {
                    let start = self.base.indptr[u] as usize;
                    let end = self.base.indptr[u + 1] as usize;
                    let row = &self.base.indices[start..end];
                    if self.base.rows_sorted {
                        let first = row.partition_point(|&v| v < dst);
                        let last = row.partition_point(|&v| v <= dst);
                        for pos in start + first..start + last {
                            record(self.base.edge_seq_id_at(pos));
                        }
                    } else {
                        for (i, &v) in row.iter().enumerate() {
                            if v == dst {
                                record(self.base.edge_seq_id_at(start + i));
                            }
                        }
                    }
                }
                _ => {}
            }
            if already_deleted || matches.iter().any(|&n| n != 1) {
                return Err(Error::InvalidArgument(format!(
                    "missing or ambiguous edge identity at ({src}, {dst})"
                )));
            }
        }
        Ok(())
    }

    /// Sealing coalesces each pair to exactly one upsert or tombstone and
    /// expands non-loop undirected edges. An edit masks all prior parallel
    /// entries for its pair. Untouched pairs retain their full multiplicity.
    pub(super) fn counts_after(&self, segment: &MicroDeltaSegment) -> Result<EdgeCounts> {
        if segment.directed != self.base.directed {
            return Err(Error::InvalidArgument(
                "delta direction differs from snapshot".into(),
            ));
        }
        let overflow = || Error::InvalidArgument("invalid snapshot edge count".into());
        let mut entries = self.counts.entries;
        let mut loops = self.counts.self_loops;
        self.validate_removals(&segment.removed_edges)?;
        entries = entries
            .checked_sub(segment.removed_edges.len())
            .ok_or_else(overflow)?;
        let removed_loops = segment
            .removed_edges
            .iter()
            .filter(|id| id.src == id.dst)
            .count();
        loops = loops.checked_sub(removed_loops).ok_or_else(overflow)?;
        let edits = segment
            .sources
            .iter()
            .zip(&segment.indices)
            .map(|(&src, &dst)| (src, dst, 1))
            .chain(segment.tombstones.iter().map(|&(src, dst)| (src, dst, 0)));
        for (src, dst, added) in edits {
            let removed = self.visible_multiplicity(src, dst)?;
            let adjust = |old: usize| {
                old.checked_sub(removed)
                    .and_then(|n| n.checked_add(added))
                    .ok_or_else(overflow)
            };
            entries = adjust(entries)?;
            if src == dst {
                loops = adjust(loops)?;
            }
        }
        EdgeCounts::from_expanded(self.base.directed, entries, loops)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CsrGraph, DeltaEdgeRecord, DiskGraphCatalog, ManagedSpaceInfo, SpaceManager};
    use std::sync::Arc;

    fn edit(src: u32, dst: u32) -> DeltaEdgeRecord {
        DeltaEdgeRecord {
            src,
            dst,
            weight: 1.0,
            timestamp_ms: None,
            edge_type: 0,
            edge_seq_id: 0,
        }
    }

    fn assert_info(info: ManagedSpaceInfo, counts: EdgeCounts) {
        assert_eq!(
            (info.num_edges, info.logical_num_edges, info.num_self_loops),
            (counts.entries, counts.logical, counts.self_loops)
        );
    }

    #[test]
    fn edits_replace_parallel_edges_and_counts_survive_residency_changes() -> Result<()> {
        for directed in [false, true] {
            let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
            {
                let manager = SpaceManager::new(root.clone(), None, 4, 60_000);
                let base = if directed {
                    CsrGraph::new_with_direction(
                        3,
                        vec![0, 3, 3, 3],
                        vec![0, 1, 1],
                        vec![1., 2., 3.],
                        true,
                    )?
                } else {
                    CsrGraph::new_with_direction(
                        3,
                        vec![0, 3, 5, 5],
                        vec![0, 1, 1, 0, 0],
                        vec![1., 2., 3., 2., 3.],
                        false,
                    )?
                };
                manager.mount_space("counts", base, 1, None, None)?;
                let space = manager.get_or_wake_space("counts")?;
                let original = space.load();
                let pair = if directed { 1 } else { 2 };
                let initial = EdgeCounts {
                    entries: 2 * pair + 1,
                    logical: 3,
                    self_loops: 1,
                };
                assert_eq!(original.edge_counts(), initial);
                let other = MicroDeltaSegment::build(2, &[edit(0, 1)], &[], &[], !directed)?;
                assert!(
                    original
                        .with_appended_segment(Arc::new(other), None)
                        .is_err()
                );
                let second = space.apply_delta(
                    2,
                    &[edit(0, 1), edit(0, 1), edit(2, 2)],
                    &[(0, 0), (1, 2)],
                    &[],
                    None,
                )?;
                let expected = EdgeCounts {
                    entries: pair + 1,
                    logical: 2,
                    self_loops: 1,
                };
                assert_eq!(second.edge_counts(), expected);
                assert_eq!(second.materialize_csr()?.edge_counts(), expected);
                assert_info(manager.space_info("counts")?, expected);
                let third = space.apply_delta(
                    3,
                    &[edit(0, 0), edit(2, 1), edit(1, 1)],
                    &[(0, 1), (2, 2), (1, 1)],
                    &[],
                    None,
                )?;
                let latest = EdgeCounts {
                    entries: pair + 2,
                    logical: 3,
                    self_loops: 2,
                };
                assert_eq!(third.edge_counts(), latest);
                assert_eq!(original.edge_counts(), initial);
                assert_eq!(second.edge_counts(), expected);
                let merged = third.materialize_csr()?;
                assert_eq!(merged.edge_counts(), latest);
                assert_info(manager.list_spaces()?.remove(0), latest);
                assert!(manager.hibernate_space("counts")?);
                let sleep = manager.space_info("counts")?;
                assert!(sleep.hibernated);
                assert_info(sleep, latest);
                assert_eq!(
                    manager.get_or_wake_space("counts")?.load().edge_counts(),
                    latest
                );
                let prefix = root.join("other");
                crate::export_graph_ipc(&merged, &prefix)?;
                let catalog = Arc::new(DiskGraphCatalog::scan_ipc(&prefix, 1)?);
                assert_info(manager.mount_disk_catalog("scan", catalog, 3)?, latest);
                assert_info(manager.space_info("scan")?, latest);
            }
            std::fs::remove_dir_all(root)?;
        }
        Ok(())
    }
}
