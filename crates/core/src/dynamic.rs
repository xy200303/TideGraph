//! Incremental dynamic CSR overlay (DeltaOverlay).
use crate::snapshot::rows::RowEdge;
use crate::{
    CsrGraph, EdgeIdentity, Error, GraphEdit, MicroDeltaSegment, Result, take_record_batch_rows,
};
use ahash::{AHashMap, AHashSet};
use arrow_array::{Float32Array, Int64Array, RecordBatch, UInt16Array, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use std::sync::Arc;

/// Full typed temporal provenance edge tuple `(src, dst, weight, timestamp_ms, edge_type, edge_seq_id)`.
pub type FullDeltaEdge = (u32, u32, f32, Option<i64>, u16, i64);

type DeltaEdgePayload = (f32, Option<i64>, u16, i64);

/// Lightweight incremental mutation buffer (`upserts` + `tombstones`) layered over an immutable
/// base [`CsrGraph`].
///
/// - Single-edge / small-batch insertions and deletions run in $O(1)$ per edge without rebuilding
///   the base CSR.
/// - Point and neighborhood queries (`has_edge`, `edge_weight`, `neighbors`, `out_degree`) merge
///   the base CSR row with the vertex's delta entries in $O(\log d_{\text{base}} + d_{\text{delta}})$.
/// - Compaction ([`DeltaOverlay::compact_with_base`]) performs a linear two-pointer sorted merge
///   across `0..effective_num_nodes` in $O(N + |E_{\text{base}}| + |E_{\text{delta}}| \log d_{\text{delta}})$
///   without re-sorting the base CSR.
#[derive(Debug, Clone, Default)]
pub struct DeltaOverlay {
    /// Per-source map of `dst -> (weight, optional_timestamp_ms, edge_type, edge_seq_id)`.
    upserts: AHashMap<u32, AHashMap<u32, DeltaEdgePayload>>,
    /// Per-source set of deleted `dst` endpoints.
    tombstones: AHashMap<u32, AHashSet<u32>>,
    /// Occurrences in the pinned base. Pair-wide operations take precedence.
    removed: AHashSet<EdgeIdentity>,
    /// Keep the untouched-row fast path even after a selective deletion.
    removed_sources: roaring::RoaringBitmap,
    /// Per-vertex compact 16-bit type overrides (`node_id -> node_type`).
    node_types: AHashMap<u32, u16>,
    /// High-water vertex count (`max_id + 1`) seen across inserted endpoints.
    min_num_nodes: usize,
    /// Total pending edge entries across `upserts` and `tombstones`.
    pending_entries: usize,
    /// Whether any inserted edge carried an explicit timestamp.
    has_timestamps: bool,
    /// Whether any inserted edge carried a non-zero `edge_type`.
    has_edge_types: bool,
    /// Whether any inserted edge carried a non-zero `edge_seq_id`.
    has_edge_seq_ids: bool,
}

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

    /// Merge `base` and `self` into a fresh row-sorted [`CsrGraph`] in one linear two-pointer scan.
    pub fn compact_with_base(&self, base: &CsrGraph) -> Result<CsrGraph> {
        if self.is_empty() {
            return Ok(base.clone());
        }
        let n = self.effective_num_nodes(base);
        let keep_ts = base.timestamps_ms.is_some() || self.has_timestamps;
        let keep_et = base.edge_types.is_some() || self.has_edge_types;
        let keep_seq = base.edge_seq_ids.is_some() || self.has_edge_seq_ids;
        let keep_edge_props = base.edge_properties.is_some();

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let est_edges = base.num_edges() + self.pending_entries;
        let mut indices = Vec::with_capacity(est_edges);
        let mut weights = Vec::with_capacity(est_edges);
        let mut timestamps = if keep_ts {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };
        let mut edge_types = if keep_et {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };
        let mut edge_seqs = if keep_seq {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };
        let mut edge_prop_gather = if keep_edge_props {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };

        let mut delta_buf: Vec<RowEdge> = Vec::new();

        for u_idx in 0..n {
            self.visit_merged_row_typed_with_scratch(
                base,
                u_idx,
                &mut delta_buf,
                |v, w, ts, et, seq, base_pos| {
                    indices.push(v);
                    weights.push(w);
                    if let Some(ref mut ts_out) = timestamps {
                        ts_out.push(ts.unwrap_or(0));
                    }
                    if let Some(ref mut et_out) = edge_types {
                        et_out.push(et);
                    }
                    if let Some(ref mut seq_out) = edge_seqs {
                        seq_out.push(seq);
                    }
                    if let Some(ref mut ep_out) = edge_prop_gather {
                        ep_out.push(base_pos);
                    }
                },
            );
            indptr.push(indices.len() as i64);
        }

        let node_names = base.node_names.as_ref().map(|names| {
            let mut out = names.clone();
            while out.len() < n {
                out.push(out.len().to_string());
            }
            out
        });

        let node_types = if base.node_types.is_some() || !self.node_types.is_empty() {
            let mut out = base.node_types.clone().unwrap_or_default();
            if out.len() < n {
                out.resize(n, 0);
            }
            for (&u, &nt) in &self.node_types {
                if (u as usize) < out.len() {
                    out[u as usize] = nt;
                }
            }
            Some(out)
        } else {
            None
        };

        let node_props = match base.node_properties {
            Some(ref np) if np.num_rows() < n => {
                let mut gather: Vec<usize> = (0..np.num_rows()).collect();
                gather.resize(n, usize::MAX);
                Some(take_record_batch_rows(np, &gather)?)
            }
            Some(ref np) => Some(np.clone()),
            None => None,
        };

        let edge_props = match (&base.edge_properties, &edge_prop_gather) {
            (Some(ep), Some(gather)) => Some(take_record_batch_rows(ep, gather)?),
            _ => None,
        };

        CsrGraph::new_with_direction(n, indptr, indices, weights, base.directed)?
            .with_node_names(node_names)?
            .with_node_types(node_types)?
            .with_edge_types(edge_types)?
            .with_edge_seq_ids(edge_seqs)?
            .with_timestamps_ms(timestamps)?
            .with_node_properties(node_props)?
            .with_edge_properties(edge_props)
    }

    /// Visit merged destination-sorted `(dst, weight, timestamp_ms, edge_type, seq_id, base_edge_pos)`
    /// entries for `node_id` using a reusable `delta_buf` scratch vector.
    pub(crate) fn visit_merged_row_typed_with_scratch<F>(
        &self,
        base: &CsrGraph,
        node_id: usize,
        delta_buf: &mut Vec<RowEdge>,
        mut f: F,
    ) where
        F: FnMut(u32, f32, Option<i64>, u16, i64, usize),
    {
        let u = node_id as u32;
        let tset = self.tombstones.get(&u);
        let umap = self.upserts.get(&u);

        let (b_start, b_end) = if node_id < base.num_nodes {
            (
                base.indptr[node_id] as usize,
                base.indptr[node_id + 1] as usize,
            )
        } else {
            (0, 0)
        };

        let base_row = (b_start..b_end).map(|i| RowEdge::from_base(base, base.indices[i], i));
        let emit = |edge: RowEdge| {
            let (v, w, ts, ty, seq) = edge.values();
            f(v, w, ts, ty, seq, edge.base_pos);
        };
        let removed_here = self.removed_sources.contains(u);
        if !removed_here && tset.is_none_or(|s| s.is_empty()) && umap.is_none_or(|m| m.is_empty()) {
            base_row.for_each(emit);
            return;
        }
        delta_buf.clear();
        if let Some(m) = umap {
            delta_buf.extend(
                m.iter()
                    .map(|(&v, &(w, ts, et, seq))| RowEdge::replacement(v, w, ts, et, seq)),
            );
        }
        let sorted = base.rows_sorted || base.indices[b_start..b_end].is_sorted();
        RowEdge::merge(
            delta_buf,
            sorted,
            base_row,
            |v, seq| {
                tset.is_some_and(|s| s.contains(&v))
                    || umap.is_some_and(|m| m.contains_key(&v))
                    || (removed_here
                        && self.removed.contains(&EdgeIdentity {
                            src: u,
                            dst: v,
                            edge_seq_id: seq,
                        }))
            },
            emit,
        );
    }

    /// Visit merged destination-sorted `(dst, weight, timestamp_ms, base_edge_pos)` entries for
    /// `node_id` using a reusable `delta_buf` scratch vector (zero allocation on clean base rows).
    pub(crate) fn visit_merged_row_with_scratch<F>(
        &self,
        base: &CsrGraph,
        node_id: usize,
        delta_buf: &mut Vec<RowEdge>,
        mut f: F,
    ) where
        F: FnMut(u32, f32, Option<i64>, usize),
    {
        self.visit_merged_row_typed_with_scratch(
            base,
            node_id,
            delta_buf,
            |v, w, ts, _, _, pos| f(v, w, ts, pos),
        );
    }

    /// Extract the induced subgraph over `keep_nodes` directly from `base` + `self` without
    /// compacting unvisited rows of `base` ($O(|V_{\text{keep}}| + \sum_{u \in V_{\text{keep}}} d(u))$).
    pub fn induced_subgraph(&self, base: &CsrGraph, keep_nodes: &[u32]) -> Result<CsrGraph> {
        if self.is_empty() {
            return base.induced_subgraph(keep_nodes);
        }
        let n = self.effective_num_nodes(base);
        let mut unique_nodes: Vec<u32> = Vec::with_capacity(keep_nodes.len());
        for &u in keep_nodes {
            if (u as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "induced_subgraph vertex {} exceeds num_nodes {}",
                    u, n
                )));
            }
            unique_nodes.push(u);
        }
        unique_nodes.sort_unstable();
        unique_nodes.dedup();

        let sub_n = unique_nodes.len();
        if sub_n == 0 {
            return CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), base.directed);
        }

        let mut old_to_new: AHashMap<u32, u32> = AHashMap::with_capacity(sub_n);
        for (new_id, &old_id) in unique_nodes.iter().enumerate() {
            old_to_new.insert(old_id, new_id as u32);
        }

        let keep_ts = base.timestamps_ms.is_some() || self.has_timestamps;
        let keep_et = base.edge_types.is_some() || self.has_edge_types;
        let keep_seq = base.edge_seq_ids.is_some() || self.has_edge_seq_ids;
        let keep_edge_props = base.edge_properties.is_some();

        let mut indptr = Vec::with_capacity(sub_n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut sub_ts = if keep_ts { Some(Vec::new()) } else { None };
        let mut sub_et = if keep_et { Some(Vec::new()) } else { None };
        let mut sub_seq = if keep_seq { Some(Vec::new()) } else { None };
        let mut edge_prop_gather = if keep_edge_props {
            Some(Vec::new())
        } else {
            None
        };
        let mut delta_buf: Vec<RowEdge> = Vec::new();

        for &old_u in &unique_nodes {
            let start_out = indices.len();
            self.visit_merged_row_typed_with_scratch(
                base,
                old_u as usize,
                &mut delta_buf,
                |old_v, w, ts, et, seq, base_pos| {
                    if let Some(&new_v) = old_to_new.get(&old_v) {
                        indices.push(new_v);
                        weights.push(w);
                        if let Some(ref mut t_vec) = sub_ts {
                            t_vec.push(ts.unwrap_or(0));
                        }
                        if let Some(ref mut et_vec) = sub_et {
                            et_vec.push(et);
                        }
                        if let Some(ref mut s_vec) = sub_seq {
                            s_vec.push(seq);
                        }
                        if let Some(ref mut ep_vec) = edge_prop_gather {
                            ep_vec.push(base_pos);
                        }
                    }
                },
            );
            if !base.rows_sorted && indices.len() - start_out > 1 {
                let len = indices.len() - start_out;
                let mut perm: Vec<usize> = (0..len).collect();
                perm.sort_unstable_by_key(|&k| indices[start_out + k]);
                let orig_idx = indices[start_out..].to_vec();
                let orig_w = weights[start_out..].to_vec();
                let orig_ts = sub_ts.as_ref().map(|t| t[start_out..].to_vec());
                let orig_et = sub_et.as_ref().map(|e| e[start_out..].to_vec());
                let orig_seq = sub_seq.as_ref().map(|s| s[start_out..].to_vec());
                let orig_ep = edge_prop_gather.as_ref().map(|ep| ep[start_out..].to_vec());
                for (dst_k, src_k) in perm.into_iter().enumerate() {
                    indices[start_out + dst_k] = orig_idx[src_k];
                    weights[start_out + dst_k] = orig_w[src_k];
                    if let (Some(t_vec), Some(ot)) = (sub_ts.as_mut(), orig_ts.as_ref()) {
                        t_vec[start_out + dst_k] = ot[src_k];
                    }
                    if let (Some(et_vec), Some(oet)) = (sub_et.as_mut(), orig_et.as_ref()) {
                        et_vec[start_out + dst_k] = oet[src_k];
                    }
                    if let (Some(s_vec), Some(os)) = (sub_seq.as_mut(), orig_seq.as_ref()) {
                        s_vec[start_out + dst_k] = os[src_k];
                    }
                    if let (Some(ep_vec), Some(oep)) = (edge_prop_gather.as_mut(), orig_ep.as_ref())
                    {
                        ep_vec[start_out + dst_k] = oep[src_k];
                    }
                }
            }
            indptr.push(indices.len() as i64);
        }

        let sub_names = base.node_names.as_ref().map(|names| {
            unique_nodes
                .iter()
                .map(|&old_id| {
                    let idx = old_id as usize;
                    if idx < names.len() {
                        names[idx].clone()
                    } else {
                        idx.to_string()
                    }
                })
                .collect()
        });
        let sub_node_types = if base.node_types.is_some() || !self.node_types.is_empty() {
            Some(
                unique_nodes
                    .iter()
                    .map(|&old_id| self.node_type(base, old_id as usize))
                    .collect::<Vec<u16>>(),
            )
        } else {
            None
        };

        let sub_node_props = match base.node_properties {
            Some(ref np) => {
                let np_rows = np.num_rows();
                let node_rows: Vec<usize> = unique_nodes
                    .iter()
                    .map(|&id| {
                        let idx = id as usize;
                        if idx < np_rows { idx } else { usize::MAX }
                    })
                    .collect();
                Some(take_record_batch_rows(np, &node_rows)?)
            }
            None => None,
        };

        let sub_edge_props = match (&base.edge_properties, &edge_prop_gather) {
            (Some(ep), Some(gather)) => Some(take_record_batch_rows(ep, gather)?),
            _ => None,
        };

        CsrGraph::new_with_direction(sub_n, indptr, indices, weights, base.directed)?
            .with_node_names(sub_names)?
            .with_node_types(sub_node_types)?
            .with_edge_types(sub_et)?
            .with_edge_seq_ids(sub_seq)?
            .with_timestamps_ms(sub_ts)?
            .with_node_properties(sub_node_props)?
            .with_edge_properties(sub_edge_props)
    }

    /// Extract the $k$-hop outgoing neighborhood induced subgraph around `seeds` by merging
    /// `base` and `self` only on visited local vertices (zero full-graph compaction).
    pub fn subgraph(&self, base: &CsrGraph, seeds: &[u32], hops: usize) -> Result<CsrGraph> {
        if self.is_empty() {
            return base.subgraph(seeds, hops);
        }
        let n = self.effective_num_nodes(base);
        let mut visited = AHashMap::<u32, usize>::new();
        let mut queue = std::collections::VecDeque::<(u32, usize)>::new();

        for &s in seeds {
            if (s as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "seed {} exceeds num_nodes {}",
                    s, n
                )));
            }
            if !visited.contains_key(&s) {
                visited.insert(s, 0);
                queue.push_back((s, 0));
            }
        }

        let mut delta_buf = Vec::new();
        while let Some((u, depth)) = queue.pop_front() {
            if depth >= hops {
                continue;
            }
            self.visit_merged_row_with_scratch(
                base,
                u as usize,
                &mut delta_buf,
                |v, _w, _ts, _pos| {
                    if !visited.contains_key(&v) {
                        visited.insert(v, depth + 1);
                        queue.push_back((v, depth + 1));
                    }
                },
            );
        }

        let keep: Vec<u32> = visited.into_keys().collect();
        self.induced_subgraph(base, &keep)
    }

    /// Stream a single-pass two-pointer linear merge of `base` + `self` directly into 64-byte
    /// aligned Arrow IPC files (`<path>.indptr.arrow`, `<path>.edges.arrow`, and optional
    /// `<path>.names.arrow`, `<path>.timestamps.arrow`, `<path>.node_types.arrow`,
    /// `<path>.edge_types.arrow`, `<path>.edge_seq_ids.arrow`) in bounded `1_048_576`-edge batches.
    pub fn compact_to_ipc(&self, base: &CsrGraph, path: &std::path::Path) -> Result<()> {
        base.require_scalar_ipc()?;
        if self.is_empty() {
            return crate::storage::export_graph_ipc(base, path);
        }
        const EDGE_FLUSH_BATCH: usize = 1_048_576;
        let n = self.effective_num_nodes(base);
        let keep_ts = base.timestamps_ms.is_some() || self.has_timestamps;
        let keep_et = base.edge_types.is_some() || self.has_edge_types;
        let keep_seq = base.edge_seq_ids.is_some() || self.has_edge_seq_ids;

        let files = crate::storage::ipc_files(
            base.node_names.is_some(),
            base.node_types.is_some() || !self.node_types.is_empty(),
            keep_ts,
            keep_et,
            keep_seq,
        );
        crate::artifact::FileStage::preflight(path, &files)?;
        let stage = crate::artifact::FileStage::new(path)?;
        let dir = stage.path();
        let edges_schema = Arc::new(Schema::new(vec![
            Field::new("indices", DataType::UInt32, false),
            Field::new("weights", DataType::Float32, false),
        ]));
        let edges_file = std::fs::File::create_new(dir.join("edges.arrow"))?;
        let mut edges_writer = arrow_ipc::writer::FileWriter::try_new(edges_file, &edges_schema)?;

        let ts_path = dir.join("timestamps.arrow");
        let ts_schema = Arc::new(Schema::new(vec![Field::new(
            "timestamp_ms",
            DataType::Int64,
            false,
        )]));
        let mut ts_writer = if keep_ts {
            let f = std::fs::File::create_new(&ts_path)?;
            Some(arrow_ipc::writer::FileWriter::try_new(f, &ts_schema)?)
        } else {
            None
        };

        let et_path = dir.join("edge_types.arrow");
        let et_schema = Arc::new(Schema::new(vec![Field::new(
            "edge_type",
            DataType::UInt16,
            false,
        )]));
        let mut et_writer = if keep_et {
            let f = std::fs::File::create_new(&et_path)?;
            Some(arrow_ipc::writer::FileWriter::try_new(f, &et_schema)?)
        } else {
            None
        };

        let seq_path = dir.join("edge_seq_ids.arrow");
        let seq_schema = Arc::new(Schema::new(vec![Field::new(
            "edge_seq_id",
            DataType::Int64,
            false,
        )]));
        let mut seq_writer = if keep_seq {
            let f = std::fs::File::create_new(&seq_path)?;
            Some(arrow_ipc::writer::FileWriter::try_new(f, &seq_schema)?)
        } else {
            None
        };

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let mut total_edges = 0_i64;

        let mut chunk_indices: Vec<u32> = Vec::with_capacity(EDGE_FLUSH_BATCH);
        let mut chunk_weights: Vec<f32> = Vec::with_capacity(EDGE_FLUSH_BATCH);
        let mut chunk_ts: Vec<i64> = if keep_ts {
            Vec::with_capacity(EDGE_FLUSH_BATCH)
        } else {
            Vec::new()
        };
        let mut chunk_et: Vec<u16> = if keep_et {
            Vec::with_capacity(EDGE_FLUSH_BATCH)
        } else {
            Vec::new()
        };
        let mut chunk_seq: Vec<i64> = if keep_seq {
            Vec::with_capacity(EDGE_FLUSH_BATCH)
        } else {
            Vec::new()
        };
        let mut delta_buf: Vec<RowEdge> = Vec::new();
        let mut wrote_edge_batch = false;

        for u_idx in 0..n {
            let mut row_deg = 0_i64;
            self.visit_merged_row_typed_with_scratch(
                base,
                u_idx,
                &mut delta_buf,
                |v, w, ts, et, seq, _pos| {
                    chunk_indices.push(v);
                    chunk_weights.push(w);
                    if keep_ts {
                        chunk_ts.push(ts.unwrap_or(0));
                    }
                    if keep_et {
                        chunk_et.push(et);
                    }
                    if keep_seq {
                        chunk_seq.push(seq);
                    }
                    row_deg += 1;
                },
            );
            total_edges += row_deg;
            indptr.push(total_edges);

            if chunk_indices.len() >= EDGE_FLUSH_BATCH {
                let batch = RecordBatch::try_new(
                    Arc::clone(&edges_schema),
                    vec![
                        Arc::new(UInt32Array::from(std::mem::take(&mut chunk_indices))),
                        Arc::new(Float32Array::from(std::mem::take(&mut chunk_weights))),
                    ],
                )?;
                edges_writer.write(&batch)?;
                if let Some(ref mut tw) = ts_writer {
                    let tb = RecordBatch::try_new(
                        Arc::clone(&ts_schema),
                        vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_ts)))],
                    )?;
                    tw.write(&tb)?;
                    chunk_ts.reserve(EDGE_FLUSH_BATCH);
                }
                if let Some(ref mut etw) = et_writer {
                    let eb = RecordBatch::try_new(
                        Arc::clone(&et_schema),
                        vec![Arc::new(UInt16Array::from(std::mem::take(&mut chunk_et)))],
                    )?;
                    etw.write(&eb)?;
                    chunk_et.reserve(EDGE_FLUSH_BATCH);
                }
                if let Some(ref mut sqw) = seq_writer {
                    let sb = RecordBatch::try_new(
                        Arc::clone(&seq_schema),
                        vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_seq)))],
                    )?;
                    sqw.write(&sb)?;
                    chunk_seq.reserve(EDGE_FLUSH_BATCH);
                }
                wrote_edge_batch = true;
                chunk_indices.reserve(EDGE_FLUSH_BATCH);
                chunk_weights.reserve(EDGE_FLUSH_BATCH);
            }
        }

        if !chunk_indices.is_empty() || !wrote_edge_batch {
            let batch = RecordBatch::try_new(
                Arc::clone(&edges_schema),
                vec![
                    Arc::new(UInt32Array::from(std::mem::take(&mut chunk_indices))),
                    Arc::new(Float32Array::from(std::mem::take(&mut chunk_weights))),
                ],
            )?;
            edges_writer.write(&batch)?;
            if let Some(ref mut tw) = ts_writer {
                let tb = RecordBatch::try_new(
                    Arc::clone(&ts_schema),
                    vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_ts)))],
                )?;
                tw.write(&tb)?;
            }
            if let Some(ref mut etw) = et_writer {
                let eb = RecordBatch::try_new(
                    Arc::clone(&et_schema),
                    vec![Arc::new(UInt16Array::from(std::mem::take(&mut chunk_et)))],
                )?;
                etw.write(&eb)?;
            }
            if let Some(ref mut sqw) = seq_writer {
                let sb = RecordBatch::try_new(
                    Arc::clone(&seq_schema),
                    vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_seq)))],
                )?;
                sqw.write(&sb)?;
            }
        }
        edges_writer.finish()?;
        if let Some(mut tw) = ts_writer {
            tw.finish()?;
        }
        if let Some(mut etw) = et_writer {
            etw.finish()?;
        }
        if let Some(mut sqw) = seq_writer {
            sqw.finish()?;
        }

        let counts = self.effective_edge_counts(base);
        if total_edges as usize != counts.entries {
            return Err(Error::Internal(
                "compacted rows disagree with delta counts".into(),
            ));
        }
        let meta = counts.ipc_metadata(base.directed);
        let indptr_schema = Arc::new(
            Schema::new(vec![Field::new("indptr", DataType::Int64, false)]).with_metadata(meta),
        );
        let indptr_batch = RecordBatch::try_new(
            Arc::clone(&indptr_schema),
            vec![Arc::new(Int64Array::from(indptr))],
        )?;
        {
            let file = std::fs::File::create_new(dir.join("indptr.arrow"))?;
            let mut writer = arrow_ipc::writer::FileWriter::try_new(file, &indptr_schema)?;
            writer.write(&indptr_batch)?;
            writer.finish()?;
        }

        if let Some(names) = &base.node_names {
            use std::fmt::Write;
            crate::storage::write_ipc_names(dir, n, |push| {
                for name in names {
                    push(name)?;
                }
                let mut generated = String::with_capacity(20);
                for id in names.len()..n {
                    generated.clear();
                    write!(&mut generated, "{id}")
                        .map_err(|_| Error::Internal("node label formatting failed".into()))?;
                    push(&generated)?;
                }
                Ok(())
            })?;
        }
        if base.node_types.is_some() || !self.node_types.is_empty() {
            crate::storage::write_batches(
                std::fs::File::create_new(dir.join("node_types.arrow"))?,
                Schema::new(vec![Field::new("node_type", DataType::UInt16, false)]),
                n,
                |part| {
                    vec![Arc::new(UInt16Array::from(
                        part.map(|u| self.node_type(base, u)).collect::<Vec<_>>(),
                    ))]
                },
            )?;
        }
        drop(edges_writer);
        stage.publish(&files)
    }
}
