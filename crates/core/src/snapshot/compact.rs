//! Preserve occurrence-level property alignment while compacting immutable segments.
use super::{Arc, CompactionReport, CsrGraph, Error, GraphSnapshot, Result, SnapshotRowScratch};
use crate::{Headroom, Reservation, Resource, take_record_batch_rows};

impl GraphSnapshot {
    // The old CSR may still be pinned by readers. Reserve the entire new
    // layout before allocating its first column, with temporary row and
    // property buffers returned on conversion to a resident graph.
    fn reserve_compaction(&self, reclaim: bool) -> Result<Reservation> {
        let base = &self.base;
        let n = self.effective_num_nodes as u128;
        let e = self.edge_counts().entries as u128;
        let has_nt =
            base.node_types.is_some() || self.segments.iter().any(|s| !s.node_types.is_empty());
        let node_bytes = 12 + 2 * u128::from(has_nt) + 9 * u128::from(reclaim);
        let edge_bytes = 8
            + 8 * u128::from(self.has_timestamps())
            + 2 * u128::from(self.has_edge_types())
            + 8 * u128::from(self.has_edge_seq_ids());
        let mut bytes = 8 + node_bytes * n + edge_bytes * e;
        if let Some(names) = self
            .node_names_override
            .as_deref()
            .map(Vec::as_slice)
            .or(base.node_names.as_deref())
        {
            bytes += n * size_of::<String>() as u128
                + names.iter().map(|s| s.len() as u128).sum::<u128>();
            bytes += n.saturating_sub(names.len() as u128) * 10;
        }
        for (table, rows) in [(&base.node_properties, n), (&base.edge_properties, e)] {
            if let Some(batch) = table {
                // Gather order, nullable Arrow take indices and column validity.
                bytes += batch.get_array_memory_size() as u128
                    + 2 * rows * size_of::<u64>() as u128
                    + (rows.div_ceil(8) + 128) * (batch.num_columns() as u128 + 1);
            }
        }
        let degree = base.max_degree as u128;
        let edits = self.pending_delta_entries() as u128;
        let row_bytes = size_of::<super::rows::RowEdge>() as u128;
        // Vec growth plus pair and identity sets, reused between rows.
        bytes += edits * (2 * row_bytes + 64);
        if !base.rows_sorted {
            bytes += 2 * degree * row_bytes;
        }
        if !base.directed {
            // Both sides of the largest possible parallel group. A pair
            // replacement creates only one occurrence.
            bytes += 2 * degree * size_of::<(u32, Option<i64>, Option<u16>, Option<i64>)>() as u128;
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::InvalidArgument("snapshot layout exceeds address space".into()))?;
        base.resource_budget()
            .reserve_measured(&[(Resource::Host, bytes)], Headroom::measure_host)
    }

    /// Borrow `base` zero-copy when no L1 delta segments or overrides are pending; otherwise
    /// materialize `base + segments` into a fresh `Arc<CsrGraph>`.
    pub fn materialize_csr_arc(&self) -> Result<Arc<CsrGraph>> {
        if self.segments.is_empty()
            && self.effective_num_nodes == self.base.num_nodes
            && self.node_names_override.is_none()
        {
            return Ok(Arc::clone(&self.base));
        }
        Ok(Arc::new(self.materialize_csr()?))
    }

    /// Materialize `base + segments` into a single compact [`CsrGraph`] without altering vertex IDs.
    pub fn materialize_csr(&self) -> Result<CsrGraph> {
        if self.segments.is_empty() && self.effective_num_nodes == self.base.num_nodes {
            let quota = self.reserve_compaction(false)?;
            let mut cloned = (*self.base).clone();
            if let Some(ref ov) = self.node_names_override
                && ov.len() == cloned.num_nodes
            {
                cloned = cloned.with_node_names(Some((**ov).clone()))?;
            }
            return cloned.retain_import_quota(quota);
        }
        Ok(self
            .compact_with_hole_reclaim(2.0, usize::MAX)?
            .compacted_csr)
    }

    /// Compact `base + segments` into a fresh [`CsrGraph`], automatically reclaiming dead internal
    /// `u32` vertex ID holes when `hole_ratio >= hole_ratio_threshold` and `effective_num_nodes >= min_nodes_for_reindex`.
    pub fn compact_with_hole_reclaim(
        &self,
        hole_ratio_threshold: f32,
        min_nodes_for_reindex: usize,
    ) -> Result<CompactionReport> {
        let n = self.effective_num_nodes;
        let entries = self.edge_counts().entries;
        let base = &self.base;
        let reclaim = n >= min_nodes_for_reindex && hole_ratio_threshold <= 1.0;
        let quota = self.reserve_compaction(reclaim)?;
        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::with_capacity(entries);
        let mut weights = Vec::with_capacity(entries);
        let mut timestamps = self.has_timestamps().then(|| Vec::with_capacity(entries));
        let mut types = self.has_edge_types().then(|| Vec::with_capacity(entries));
        let mut seqs = self.has_edge_seq_ids().then(|| Vec::with_capacity(entries));
        let mut edge_rows = base
            .edge_properties
            .as_ref()
            .map(|_| Vec::with_capacity(entries));
        let mut active = reclaim.then(|| vec![false; n]);
        let mut scratch = SnapshotRowScratch::new();
        for u in 0..n {
            self.visit_outgoing_origins(u, &mut scratch, |edge| {
                let (v, w, ts, et, seq) = edge.values();
                if let Some(mask) = &mut active {
                    mask[u] = true;
                    mask[v as usize] = true;
                }
                indices.push(v);
                weights.push(w);
                if let Some(out) = &mut timestamps {
                    out.push(ts.unwrap_or(0));
                }
                if let Some(out) = &mut types {
                    out.push(et);
                }
                if let Some(out) = &mut seqs {
                    out.push(seq);
                }
                if let Some(rows) = &mut edge_rows {
                    rows.push(edge.base_pos);
                }
            });
            indptr.push(indices.len() as i64);
        }
        if indices.len() != entries {
            return Err(Error::Internal(
                "compaction disagrees with visible edge count".into(),
            ));
        }

        // Reclaiming isolated vertices preserves edge order. Rewrite only
        // destinations and indptr, leaving weights and property rows in place.
        let kept = active.and_then(|mask| {
            let alive = mask.iter().filter(|&&v| v).count();
            if alive == n || 1.0 - (alive as f32 / n as f32) < hole_ratio_threshold {
                return None;
            }
            let mut old_to_new = vec![u32::MAX; n];
            let mut kept = Vec::with_capacity(alive);
            for (old, live) in mask.into_iter().enumerate() {
                if live {
                    old_to_new[old] = kept.len() as u32;
                    indptr[kept.len()] = indptr[old];
                    kept.push(old as u32);
                }
            }
            indptr[alive] = entries as i64;
            indptr.truncate(alive + 1);
            for v in &mut indices {
                *v = old_to_new[*v as usize];
            }
            Some(kept)
        });
        let next_n = kept.as_ref().map_or(n, Vec::len);
        let old_id = |i: usize| kept.as_ref().map_or(i, |ids| ids[i] as usize);
        let names = (self.node_names_override.is_some() || base.node_names.is_some()).then(|| {
            (0..next_n)
                .map(old_id)
                .map(|u| {
                    self.node_name(u)
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| u.to_string())
                })
                .collect()
        });
        let node_types = (base.node_types.is_some()
            || self.segments.iter().any(|seg| !seg.node_types.is_empty()))
        .then(|| (0..next_n).map(old_id).map(|u| self.node_type(u)).collect());
        let node_properties = match &base.node_properties {
            Some(batch) if kept.is_none() && batch.num_rows() == next_n => Some(batch.clone()),
            Some(batch) => {
                let rows: Vec<_> = (0..next_n).map(old_id).collect();
                Some(take_record_batch_rows(batch, &rows)?)
            }
            None => None,
        };
        let edge_properties = base
            .edge_properties
            .as_ref()
            .zip(edge_rows)
            .map(|(batch, rows)| take_record_batch_rows(batch, &rows))
            .transpose()?;

        let csr = CsrGraph::build_validated(next_n, indptr, indices, weights, base.directed, true)?
            .with_node_names(names)?
            .with_node_types(node_types)?
            .with_edge_types(types)?
            .with_edge_seq_ids(seqs)?
            .with_timestamps_ms(timestamps)?
            .with_node_properties(node_properties)?
            .with_edge_properties(edge_properties)?;
        csr.validate_undirected()?;
        if csr.edge_counts() != self.edge_counts() {
            return Err(Error::Internal(
                "compaction changed logical edge counts".into(),
            ));
        }
        Ok(CompactionReport {
            compacted_csr: csr.retain_import_quota(quota)?,
            reindexed_old_ids: kept,
        })
    }
}
