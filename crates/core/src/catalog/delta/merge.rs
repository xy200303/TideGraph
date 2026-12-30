//! Materialize one visible CSR block. Clean rows preserve their order.
//! Reuse the decoded block when no row, shape or attribute changes.
use super::*;
use crate::catalog::materialize::reserved;

impl Changes {
    pub(in crate::catalog) fn read(
        &self,
        meta: &CatalogMeta,
        chunk_idx: usize,
        start_node: usize,
        num_nodes: usize,
    ) -> Result<CsrChunk> {
        self.read_origins(meta, chunk_idx, start_node, num_nodes, |_| {})
            .map(|(chunk, _)| chunk)
    }

    // The property gather and the topology reader must see the same merge
    // order, including parallel observations and unsorted input blocks.
    pub(super) fn read_origins(
        &self,
        meta: &CatalogMeta,
        chunk_idx: usize,
        start_node: usize,
        num_nodes: usize,
        mut origin: impl FnMut(usize),
    ) -> Result<(CsrChunk, usize)> {
        let original = if chunk_idx < self.base.num_chunks {
            Some(self.base.read_chunk(chunk_idx)?)
        } else {
            None
        };
        let base_entries = original.as_ref().map_or(0, |b| b.indices.len());
        // A block with no touched row and no newly introduced column
        // requires no per-row lookup or allocation.
        if original.as_ref().is_some_and(|b| b.num_nodes == num_nodes)
            && meta.has_edge_types == self.base.has_edge_types
            && meta.has_timestamps == self.base.has_timestamps
            && meta.has_edge_seq_ids == self.base.has_edge_seq_ids
            && !self.batches.iter().any(|b| {
                let pos = b
                    .degrees
                    .partition_point(|&(u, _)| (u as usize) < start_node);
                b.degrees
                    .get(pos)
                    .is_some_and(|&(u, _)| (u as usize) < start_node + num_nodes)
            })
        {
            (0..base_entries).for_each(origin);
            return Ok((original.ok_or_else(too_large)?, base_entries));
        }
        let mut indptr = reserved(num_nodes + 1)?;
        indptr.push(0i64);
        let mut entries = 0usize;
        for u in start_node..start_node + num_nodes {
            let degree = match self.degree(u) {
                Some(d) => d as usize,
                None => {
                    let (s, e) = original
                        .as_ref()
                        .ok_or_else(too_large)?
                        .row_span_of_global(u);
                    e - s
                }
            };
            entries = entries
                .checked_add(degree)
                .filter(|&v| v <= self.max_block_entries)
                .ok_or_else(too_large)?;
            indptr.push(i64::try_from(entries).map_err(|_| too_large())?);
        }
        let mut out = CsrChunk {
            start_node,
            chunk_idx,
            num_nodes,
            indptr,
            indices: reserved(entries)?,
            weights: reserved(entries)?,
            timestamps_ms: meta.has_timestamps.then(|| reserved(entries)).transpose()?,
            edge_types: meta.has_edge_types.then(|| reserved(entries)).transpose()?,
            edge_seq_ids: meta
                .has_edge_seq_ids
                .then(|| reserved(entries))
                .transpose()?,
        };
        let mut scratch = SnapshotRowScratch::new();
        for i in 0..num_nodes {
            let u = start_node + i;
            let src = original.as_ref().filter(|b| i < b.num_nodes);
            let (s, e) = src.map_or((0, 0), |b| b.row_span_of_global(u));
            let input = src
                .into_iter()
                .flat_map(|b| (s..e).map(move |pos| RowEdge::from_chunk(b, pos)));
            let expected = out.indptr[i + 1] as usize;
            let mut overflow = false;
            let mut push = |edge: RowEdge| {
                if out.indices.len() >= expected {
                    overflow = true;
                    return;
                }
                origin(edge.base_pos);
                let (v, w, ts, ty, id) = edge.values();
                out.indices.push(v);
                out.weights.push(w);
                if let Some(t) = &mut out.timestamps_ms {
                    t.push(ts.unwrap_or_default());
                }
                if let Some(t) = &mut out.edge_types {
                    t.push(ty);
                }
                if let Some(t) = &mut out.edge_seq_ids {
                    t.push(id);
                }
            };
            if self.degree(u).is_some() {
                let sorted = src.is_none_or(|b| b.indices[s..e].is_sorted());
                scratch.merge_outgoing(
                    u as u32,
                    sorted,
                    self.batches.iter().rev().map(|b| &b.segment),
                    input,
                    &mut push,
                );
            } else {
                input.for_each(&mut push);
            }
            if overflow || out.indices.len() != expected {
                return Err(Error::InvalidArgument(
                    "base row changed during delta merge".into(),
                ));
            }
        }
        meta.validate_chunk(&out)?;
        Ok((out, base_entries))
    }
}
