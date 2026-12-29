//! In-memory edge mutations, targeted edge-ID removals, counts, and point/row queries.

use super::{DeltaOverlay, FullDeltaEdge};
use crate::edits::GraphEdit;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use crate::snapshot::{EdgeIdentity, MicroDeltaSegment};

impl DeltaOverlay {
    /// Create an empty [`DeltaOverlay`].
    pub fn new() -> Self {
        Self::default()
    }

    /// True when no uncompacted insertions or deletions are buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pending_entries == 0 && self.min_num_nodes == 0 && self.node_types.is_empty()
    }

    /// Total number of buffered delta upsert and tombstone entries.
    #[inline]
    pub fn pending_entries(&self) -> usize {
        self.pending_entries
    }

    /// Clear all buffered mutations.
    pub fn clear(&mut self) {
        self.upserts.clear();
        self.tombstones.clear();
        self.removed.clear();
        self.removed_sources.clear();
        self.node_types.clear();
        self.min_num_nodes = 0;
        self.pending_entries = 0;
        self.has_timestamps = false;
        self.has_edge_types = false;
        self.has_edge_seq_ids = false;
    }

    /// All validation completes before changing any visible row.
    pub fn apply(&mut self, base: &CsrGraph, edit: GraphEdit<'_>) -> Result<()> {
        match edit {
            GraphEdit::Weighted(v) => self.add_edges(v, base.directed),
            GraphEdit::Temporal(v) => self.add_temporal_edges(v, base.directed),
            GraphEdit::Typed(v) => self.add_typed_edges(v, base.directed),
            GraphEdit::Full(v) => self.add_full_edges(v, base.directed),
            GraphEdit::NodeTypes(v) => self.set_node_types(v),
            GraphEdit::Remove(v) => {
                if v.iter().any(|&(src, dst)| src.max(dst) == u32::MAX) {
                    return Err(Error::InvalidArgument(
                        "delta exceeds u32 graph limits".into(),
                    ));
                }
                self.remove_edges(v, base.directed);
                Ok(())
            }
            GraphEdit::RemoveById(v) => self.remove_edges_by_id(base, v),
        }
    }

    fn remove_edges_by_id(&mut self, base: &CsrGraph, ids: crate::EdgeTargets<'_>) -> Result<()> {
        let segment = MicroDeltaSegment::seal_targets(0, ids, base.directed)?;
        let mut counts = Vec::<u8>::new();
        for row in segment.removed_edges().chunk_by(|a, b| a.src == b.src) {
            let src = row[0].src;
            let u = src as usize;
            counts.clear();
            counts.resize(row.len(), 0);
            if u < base.num_nodes {
                let start = base.indptr[u] as usize;
                let end = base.indptr[u + 1] as usize;
                for pos in start..end {
                    let id = EdgeIdentity {
                        src,
                        dst: base.indices[pos],
                        edge_seq_id: base.edge_seq_id_at(pos),
                    };
                    if let Ok(i) = row.binary_search(&id)
                        && !self.overrides_base_edge(id.src, id.dst, id.edge_seq_id)
                    {
                        counts[i] = counts[i].saturating_add(1);
                    }
                }
            }
            for (i, id) in row.iter().enumerate() {
                if let Some(edge) = self.upserts.get(&src).and_then(|m| m.get(&id.dst)) {
                    counts[i] = u8::from(edge.3 == id.edge_seq_id);
                }
            }
            if counts.iter().any(|&n| n != 1) {
                return Err(Error::InvalidArgument(format!(
                    "missing or ambiguous edge identity in row {u}"
                )));
            }
        }
        self.removed_sources |= &segment.touched_out;
        for &id in segment.removed_edges() {
            if self
                .upserts
                .get(&id.src)
                .is_some_and(|m| m.contains_key(&id.dst))
            {
                // A deleted replacement cannot reveal older parallel entries.
                self.remove_directed_one(id.src, id.dst);
            } else if self.removed.insert(id) {
                self.pending_entries += 1;
            }
        }
        Ok(())
    }

    /// Override compact 16-bit vertex type for `node_id`.
    #[inline]
    fn set_node_type(&mut self, node_id: u32, node_type: u16) {
        let req = (node_id as usize) + 1;
        if req > self.min_num_nodes {
            self.min_num_nodes = req;
        }
        self.node_types.insert(node_id, node_type);
    }

    /// Batch-override compact 16-bit vertex types `(node_id, node_type)`.
    pub fn set_node_types(&mut self, updates: &[(u32, u16)]) -> Result<()> {
        if updates.iter().any(|&(id, _)| id == u32::MAX) {
            return Err(Error::InvalidArgument(
                "node type update exceeds vertex ID capacity".into(),
            ));
        }
        for &(u, nt) in updates {
            self.set_node_type(u, nt);
        }
        Ok(())
    }

    /// Resolve compact 16-bit vertex type for `node_id` across `self` and `base`.
    #[inline]
    pub fn node_type(&self, base: &CsrGraph, node_id: usize) -> u16 {
        if let Some(&nt) = self.node_types.get(&(node_id as u32)) {
            return nt;
        }
        base.node_type(node_id)
    }

    /// Borrow all uncompacted `(src, dst, weight, ts_ms, edge_type, seq_id)` upserts.
    pub(crate) fn iter_upserts(
        &self,
    ) -> impl Iterator<Item = (u32, u32, f32, Option<i64>, u16, i64)> + '_ {
        self.upserts.iter().flat_map(|(&u, m)| {
            m.iter()
                .map(move |(&v, &(w, ts, et, seq))| (u, v, w, ts, et, seq))
        })
    }

    /// True if `(src, dst)` is deleted by tombstone or superseded by an upsert in `self`.
    #[inline]
    pub(crate) fn overrides_base_edge(&self, src: u32, dst: u32, edge_seq_id: i64) -> bool {
        self.overrides_pair(src, dst)
            || self.removed.contains(&EdgeIdentity {
                src,
                dst,
                edge_seq_id,
            })
    }

    fn overrides_pair(&self, src: u32, dst: u32) -> bool {
        self.tombstones.get(&src).is_some_and(|s| s.contains(&dst))
            || self.upserts.get(&src).is_some_and(|m| m.contains_key(&dst))
    }

    #[inline]
    fn upsert_directed_one(
        &mut self,
        src: u32,
        dst: u32,
        weight: f32,
        ts_ms: Option<i64>,
        edge_type: u16,
        seq_id: i64,
    ) {
        let req_nodes = (src.max(dst) as usize) + 1;
        if req_nodes > self.min_num_nodes {
            self.min_num_nodes = req_nodes;
        }
        if ts_ms.is_some() {
            self.has_timestamps = true;
        }
        if edge_type != 0 {
            self.has_edge_types = true;
        }
        if seq_id != 0 {
            self.has_edge_seq_ids = true;
        }
        if let Some(tset) = self.tombstones.get_mut(&src)
            && tset.remove(&dst)
        {
            self.pending_entries = self.pending_entries.saturating_sub(1);
        }
        let prev = self
            .upserts
            .entry(src)
            .or_default()
            .insert(dst, (weight, ts_ms, edge_type, seq_id));
        if prev.is_none() {
            self.pending_entries += 1;
        }
    }

    #[inline]
    fn remove_directed_one(&mut self, src: u32, dst: u32) {
        if let Some(umap) = self.upserts.get_mut(&src)
            && umap.remove(&dst).is_some()
        {
            self.pending_entries = self.pending_entries.saturating_sub(1);
        }
        if self.tombstones.entry(src).or_default().insert(dst) {
            self.pending_entries += 1;
        }
    }

    // Validate the entire batch before touching tombstones, counts or upserts.
    fn validate_edges(edges: impl Iterator<Item = (u32, u32, f32)>) -> Result<()> {
        for (src, dst, weight) in edges {
            if !weight.is_finite() || src == u32::MAX || dst == u32::MAX {
                return Err(Error::InvalidArgument(format!(
                    "invalid edge ({src}, {dst}) with weight {weight}"
                )));
            }
        }
        Ok(())
    }

    /// Insert or overwrite weighted edges `(src, dst, weight)` in $O(1)$ per edge.
    pub fn add_edges(&mut self, edges: &[(u32, u32, f32)], directed: bool) -> Result<()> {
        Self::validate_edges(edges.iter().map(|e| (e.0, e.1, e.2)))?;
        for &(u, v, w) in edges {
            self.upsert_directed_one(u, v, w, None, 0, 0);
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, None, 0, 0);
            }
        }
        Ok(())
    }

    /// Insert or overwrite typed provenance edges `(src, dst, weight, edge_type, edge_seq_id)` in $O(1)$ per edge.
    pub fn add_typed_edges(
        &mut self,
        edges: &[(u32, u32, f32, u16, i64)],
        directed: bool,
    ) -> Result<()> {
        Self::validate_edges(edges.iter().map(|e| (e.0, e.1, e.2)))?;
        for &(u, v, w, et, seq) in edges {
            self.upsert_directed_one(u, v, w, None, et, seq);
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, None, et, seq);
            }
        }
        Ok(())
    }

    /// Insert or overwrite timestamped edges `(src, dst, weight, timestamp_ms)` in $O(1)$ per edge.
    pub fn add_temporal_edges(
        &mut self,
        edges: &[(u32, u32, f32, i64)],
        directed: bool,
    ) -> Result<()> {
        Self::validate_edges(edges.iter().map(|e| (e.0, e.1, e.2)))?;
        for &(u, v, w, ts) in edges {
            self.upsert_directed_one(u, v, w, Some(ts), 0, 0);
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, Some(ts), 0, 0);
            }
        }
        Ok(())
    }

    /// Insert or overwrite full typed temporal provenance edges
    /// `(src, dst, weight, timestamp_ms, edge_type, edge_seq_id)` in $O(1)$ per edge.
    pub fn add_full_edges(&mut self, edges: &[FullDeltaEdge], directed: bool) -> Result<()> {
        Self::validate_edges(edges.iter().map(|e| (e.0, e.1, e.2)))?;
        for &(u, v, w, ts, et, seq) in edges {
            self.upsert_directed_one(u, v, w, ts, et, seq);
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, ts, et, seq);
            }
        }
        Ok(())
    }

    /// Delete edges `(src, dst)` via tombstone marking in $O(1)$ per edge.
    pub fn remove_edges(&mut self, pairs: &[(u32, u32)], directed: bool) {
        for &(u, v) in pairs {
            self.remove_directed_one(u, v);
            if !directed && u != v {
                self.remove_directed_one(v, u);
            }
        }
    }

    /// Effective vertex count combining `base` and any newly introduced vertex IDs.
    #[inline]
    pub fn effective_num_nodes(&self, base: &CsrGraph) -> usize {
        base.num_nodes.max(self.min_num_nodes)
    }

    /// Exact stored CSR edge count accounting for base edges, delta upserts, and tombstones.
    pub fn effective_num_edges(&self, base: &CsrGraph) -> usize {
        self.effective_edge_counts(base).entries
    }

    /// An upsert replaces the complete directed pair and a tombstone hides
    /// every parallel entry. Count the same records that row merging emits.
    pub fn effective_edge_counts(&self, base: &CsrGraph) -> crate::EdgeCounts {
        let mut counts = base.edge_counts();
        let mut adjust = |u: u32, v: u32, after: usize| {
            let before = base.multiplicity(u, v);
            counts.entries = counts.entries - before + after;
            if u == v {
                counts.self_loops = counts.self_loops - before + after;
            }
            if base.directed || u <= v {
                counts.logical = counts.logical - before + after;
            }
        };
        for (&u, removed) in &self.tombstones {
            for &v in removed {
                adjust(u, v, 0);
            }
        }
        for (&u, updated) in &self.upserts {
            for &v in updated.keys() {
                adjust(u, v, 1);
            }
        }
        for &EdgeIdentity { src, dst, .. } in &self.removed {
            if !self.overrides_pair(src, dst) {
                counts.entries -= 1;
                counts.self_loops -= usize::from(src == dst);
                counts.logical -= usize::from(base.directed || src <= dst);
            }
        }
        counts
    }

    /// Preserve the same occurrence for weight and timestamp, even when a
    /// separate batch introduced a timestamp column on a formerly untyped base.
    fn visible_edge(
        &self,
        base: &CsrGraph,
        src: usize,
        dst: usize,
    ) -> Result<Option<(f32, Option<i64>)>> {
        let n = self.effective_num_nodes(base);
        if src >= n || dst >= n {
            return Err(Error::InvalidArgument(format!(
                "vertex ({src}, {dst}) out of bounds for num_nodes {n}"
            )));
        }
        let (u, v) = (src as u32, dst as u32);
        let with_timestamp = |w, ts: Option<i64>| {
            (
                w,
                self.has_timestamps(base).then_some(ts.unwrap_or_default()),
            )
        };
        if let Some(&(w, ts, _, _)) = self.upserts.get(&u).and_then(|m| m.get(&v)) {
            return Ok(Some(with_timestamp(w, ts)));
        }
        if src >= base.num_nodes
            || dst >= base.num_nodes
            || self.tombstones.get(&u).is_some_and(|s| s.contains(&v))
        {
            return Ok(None);
        }
        let Some(first) = base.first_edge_pos(src, dst)? else {
            return Ok(None);
        };
        for i in first..base.indptr[src + 1] as usize {
            if base.indices[i] != v {
                if base.rows_sorted {
                    break;
                }
                continue;
            }
            if self.removed.is_empty()
                || !self.removed.contains(&EdgeIdentity {
                    src: u,
                    dst: v,
                    edge_seq_id: base.edge_seq_id_at(i),
                })
            {
                return Ok(Some(with_timestamp(
                    base.weights[i],
                    base.timestamps_ms.as_ref().map(|ts| ts[i]),
                )));
            }
        }
        Ok(None)
    }

    pub fn edge_weight(&self, base: &CsrGraph, src: usize, dst: usize) -> Result<Option<f32>> {
        Ok(self.visible_edge(base, src, dst)?.map(|e| e.0))
    }

    pub fn has_timestamps(&self, base: &CsrGraph) -> bool {
        base.timestamps_ms.is_some() || self.has_timestamps
    }

    pub fn edge_timestamp_ms(
        &self,
        base: &CsrGraph,
        src: usize,
        dst: usize,
    ) -> Result<Option<i64>> {
        Ok(self.visible_edge(base, src, dst)?.and_then(|e| e.1))
    }

    /// Return merged, destination-sorted `(neighbors, weights)` for `node_id` without compacting `base`.
    pub fn neighbors(&self, base: &CsrGraph, node_id: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let n = self.effective_num_nodes(base);
        if node_id >= n {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, n
            )));
        }
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut scratch = Vec::new();
        self.visit_merged_row_typed_with_scratch(
            base,
            node_id,
            &mut scratch,
            |v, w, _, _, _, _| {
                indices.push(v);
                weights.push(w);
            },
        );
        Ok((indices, weights))
    }

    /// Out-degree of `node_id` reflecting uncompacted delta insertions and deletions.
    pub fn out_degree(&self, base: &CsrGraph, node_id: usize) -> Result<u32> {
        if node_id >= self.effective_num_nodes(base) {
            return Err(Error::InvalidArgument("node outside graph".into()));
        }
        let u = node_id as u32;
        let mut degree = self.upserts.get(&u).map_or(0, |m| m.len());
        if node_id < base.num_nodes {
            let start = base.indptr[node_id] as usize;
            let end = base.indptr[node_id + 1] as usize;
            degree += (start..end)
                .filter(|&i| !self.overrides_base_edge(u, base.indices[i], base.edge_seq_id_at(i)))
                .count();
        }
        u32::try_from(degree).map_err(|_| Error::InvalidArgument("degree exceeds u32".into()))
    }
}
