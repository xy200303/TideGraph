//! Only a decrease of the old maximum can require a scan of untouched
//! degree headers. Never build an N-element degree array to publish a batch.
use super::*;
use crate::EdgeCounts;

impl DiskGraphCatalog {
    pub(super) fn edited_stats(
        &self,
        segment: &MicroDeltaSegment,
        meta: &mut CatalogMeta,
    ) -> Result<Vec<(u32, u32)>> {
        let mut degrees = Vec::with_capacity(segment.touched_out.len() as usize);
        let mut entries = self.edge_counts().entries;
        let mut loops = self.edge_counts().self_loops;
        let mut block: Option<CsrChunk> = None;
        let mut scratch = SnapshotRowScratch::new();
        let mut matches = Vec::new();
        let mut lost_max = false;
        let mut changed_max = 0;
        for u in segment.touched_out.iter() {
            let node = u as usize;
            let ids = segment.removed_row(u, false);
            if node >= meta.num_nodes && ids.is_empty() {
                continue;
            }
            let index = node / self.chunk_nodes;
            if node < self.num_nodes && block.as_ref().is_none_or(|b| b.chunk_idx != index) {
                drop(block.take());
                block = Some(self.read_chunk(index)?);
            }
            let source = block.as_ref().filter(|_| node < self.num_nodes);
            let (start, end) = source.map_or((0, 0), |b| b.row_span_of_global(node));
            let before = end - start;
            let mut old_loops = 0;
            let mut after = 0;
            let mut new_loops = 0;
            let mut sorted = true;
            matches.clear();
            matches.resize(ids.len(), 0u8);
            if let Some(b) = source {
                sorted = b.indices[start..end].is_sorted();
                for pos in start..end {
                    let v = b.indices[pos];
                    old_loops += usize::from(v == u);
                    if !ids.is_empty()
                        && let Ok(i) = ids.binary_search_by_key(&(v, b.edge_seq_id_at(pos)), |id| {
                            (id.dst, id.edge_seq_id)
                        })
                    {
                        matches[i] = matches[i].saturating_add(1);
                    }
                }
            }
            if matches.iter().any(|&n| n != 1) {
                return Err(Error::InvalidArgument(format!(
                    "missing or ambiguous edge identity in row {u}"
                )));
            }
            let row = source
                .into_iter()
                .flat_map(|b| (start..end).map(move |i| RowEdge::from_chunk(b, i)));
            scratch.merge_outgoing(u, sorted, std::iter::once(segment), row, |edge| {
                after += 1usize;
                new_loops += usize::from(edge.values().0 == u);
            });
            entries = entries
                .checked_sub(before)
                .and_then(|x| x.checked_add(after))
                .ok_or_else(too_large)?;
            loops = loops
                .checked_sub(old_loops)
                .and_then(|x| x.checked_add(new_loops))
                .ok_or_else(too_large)?;
            let degree = u32::try_from(after).map_err(|_| too_large())?;
            lost_max |= before == self.max_degree as usize && degree < self.max_degree;
            changed_max = changed_max.max(degree);
            degrees.push((u, degree));
        }
        drop(block);
        meta.num_edges = entries;
        meta.counts = EdgeCounts::from_expanded(meta.directed, entries, loops)?;
        meta.max_degree = if lost_max && changed_max < self.max_degree {
            let mut max_degree = changed_max;
            self.visit_visible_degrees(|node, d| {
                if d > max_degree
                    && degrees
                        .binary_search_by_key(&(node as u32), |&(u, _)| u)
                        .is_err()
                {
                    max_degree = d;
                }
            })?;
            max_degree
        } else {
            changed_max.max(self.max_degree)
        };
        Ok(degrees)
    }

    pub(in crate::catalog) fn visit_visible_degrees(
        &self,
        mut visit: impl FnMut(usize, u32),
    ) -> Result<()> {
        let base = self.changes.as_ref().map_or(self, |d| d.base());
        let mut emit = |node, degree| {
            visit(
                node,
                self.changes
                    .as_ref()
                    .and_then(|d| d.degree(node))
                    .unwrap_or(degree),
            )
        };
        match &base.backing {
            CatalogBacking::ArrowIpcPrefix { graph, .. } => {
                let mut start = graph.position(0)?;
                for node in 0..base.num_nodes {
                    let end = graph.position(node + 1)?;
                    emit(
                        node,
                        u32::try_from(end.checked_sub(start).ok_or_else(too_large)?)
                            .map_err(|_| too_large())?,
                    );
                    start = end;
                }
            }
            CatalogBacking::GraphArDir { root_dir } => {
                for i in 0..base.num_chunks {
                    let path = root_dir
                        .join("edge/node_sim_node/ordered_by_source/offset")
                        .join(format!("chunk{i}.parquet"));
                    crate::artifact::check_entry(&path, false)?;
                    let indptr = Self::read_parquet_i64_col(&path)?;
                    let first = i * base.chunk_nodes;
                    super::super::validate_indptr(
                        &indptr,
                        base.chunk_nodes.min(base.num_nodes - first),
                    )?;
                    for (j, w) in indptr.windows(2).enumerate() {
                        emit(first + j, (w[1] - w[0]) as u32);
                    }
                }
            }
        }
        for node in base.num_nodes..self.num_nodes {
            emit(node, 0);
        }
        Ok(())
    }
}
