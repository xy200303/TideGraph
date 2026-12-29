//! Seal a single write batch. The outgoing and incoming views share edge
//! columns, and the reverse permutation becomes the final position index.
use super::{EdgeIdentity, Error, Result};
use ahash::{AHashMap, AHashSet};
use roaring::RoaringBitmap;

type BatchEdgeAttr = (f32, Option<i64>, u16, i64);

/// Typed temporal provenance edge tuple for incremental [`MicroDeltaSegment`] construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaEdgeRecord {
    pub src: u32,
    pub dst: u32,
    pub weight: f32,
    pub timestamp_ms: Option<i64>,
    pub edge_type: u16,
    pub edge_seq_id: i64,
}

/// Immutable, compact sorted micro-CSR delta segment sealed on a single `ApplyDelta` / PG sync batch.
#[derive(Debug)]
pub struct MicroDeltaSegment {
    pub(super) directed: bool,
    /// Contiguous space sequence watermark reached by this segment (`space.head_seq`).
    pub(crate) seq_id: i64,
    /// High-water `max_vertex_id + 1` referenced inside this segment.
    pub(crate) min_num_nodes: usize,
    /// Sorted unique source vertex IDs with upserts (`out_indptr.len() == out_nodes.len() + 1`).
    pub(crate) out_nodes: Vec<u32>,
    pub(crate) out_indptr: Vec<u64>,
    /// Sorted destination IDs within each `out_nodes[k]` span.
    pub(crate) indices: Vec<u32>,
    pub(crate) weights: Vec<f32>,
    pub(crate) edge_types: Vec<u16>,
    pub(crate) edge_seq_ids: Vec<i64>,
    pub(crate) timestamps_ms: Option<Vec<i64>>,
    /// Incoming reverse index (`in_nodes` sorted unique; `in_edge_pos` index into `indices/weights/...`
    /// paired with `sources` for $O(\log k)$ bidirectional traversal without copying `base`).
    pub(crate) sources: Vec<u32>,
    pub(crate) in_nodes: Vec<u32>,
    pub(crate) in_indptr: Vec<u64>,
    pub(crate) in_edge_pos: Vec<u32>,
    /// Sorted `(src, dst)` tombstones deleting edges from older segments or `base`.
    pub(crate) tombstones: Vec<(u32, u32)>,
    /// Sorted `(dst, src)` mirror of `tombstones` for $O(\log k)$ incoming tombstone checks.
    pub(crate) rev_tombstones: Vec<(u32, u32)>,
    // Selective tombstones are disjoint from pair edits in a sealed batch.
    pub(super) removed_edges: Vec<EdgeIdentity>,
    pub(super) rev_removed_edges: Vec<EdgeIdentity>,
    // Retained by the last reader of an externally funded removal batch.
    pub(super) removal_lease: Option<crate::Resident>,
    /// Sorted `(node_id, node_type)` overrides.
    pub(crate) node_types: Vec<(u32, u16)>,
    /// Precomputed bitmap of source vertices with outgoing upserts or tombstones in this segment,
    /// enabling $O(1)$ zero-allocation bypass on clean base CSR rows.
    pub(crate) touched_out: RoaringBitmap,
    /// Precomputed bitmap of destination vertices with incoming upserts or tombstones in this segment.
    pub(crate) touched_in: RoaringBitmap,
}

impl MicroDeltaSegment {
    /// Seal a batch of upserts, tombstones, and vertex type updates into an immutable [`MicroDeltaSegment`].
    pub fn build(
        seq_id: i64,
        upserts: &[DeltaEdgeRecord],
        removals: &[(u32, u32)],
        node_types_in: &[(u32, u16)],
        directed: bool,
    ) -> Result<Self> {
        Self::build_records(
            seq_id,
            upserts.iter().copied(),
            removals,
            node_types_in,
            directed,
        )
    }

    /// Project each source row only when inserting it into the endpoint map.
    /// The input may be a typed slice, temporal tuple or a native record stream.
    pub(crate) fn build_records(
        seq_id: i64,
        upserts: impl ExactSizeIterator<Item = DeltaEdgeRecord>,
        removals: &[(u32, u32)],
        node_types_in: &[(u32, u16)],
        directed: bool,
    ) -> Result<Self> {
        let mut max_id: Option<u32> = None;
        let mut any_ts = false;

        // Last write wins at each endpoint pair.
        let mut edge_map: AHashMap<(u32, u32), BatchEdgeAttr> =
            AHashMap::with_capacity(upserts.len() * if directed { 1 } else { 2 });
        let mut tomb_set: AHashSet<(u32, u32)> =
            AHashSet::with_capacity(removals.len() * if directed { 1 } else { 2 });

        for &(u, v) in removals {
            max_id = Some(max_id.map_or(u.max(v), |m| m.max(u.max(v))));
            edge_map.remove(&(u, v));
            tomb_set.insert((u, v));
            if !directed && u != v {
                edge_map.remove(&(v, u));
                tomb_set.insert((v, u));
            }
        }

        for rec in upserts {
            if !rec.weight.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "non-finite delta edge weight {} on ({}, {})",
                    rec.weight, rec.src, rec.dst
                )));
            }
            max_id = Some(max_id.map_or(rec.src.max(rec.dst), |m| m.max(rec.src.max(rec.dst))));
            if rec.timestamp_ms.is_some() {
                any_ts = true;
            }
            tomb_set.remove(&(rec.src, rec.dst));
            edge_map.insert(
                (rec.src, rec.dst),
                (rec.weight, rec.timestamp_ms, rec.edge_type, rec.edge_seq_id),
            );
            if !directed && rec.src != rec.dst {
                tomb_set.remove(&(rec.dst, rec.src));
                edge_map.insert(
                    (rec.dst, rec.src),
                    (rec.weight, rec.timestamp_ms, rec.edge_type, rec.edge_seq_id),
                );
            }
        }

        let mut nt_map: AHashMap<u32, u16> = AHashMap::with_capacity(node_types_in.len());
        for &(u, nt) in node_types_in {
            max_id = Some(max_id.map_or(u, |m| m.max(u)));
            nt_map.insert(u, nt);
        }
        let mut node_types: Vec<(u32, u16)> = nt_map.into_iter().collect();
        node_types.sort_unstable_by_key(|&(u, _)| u);

        if max_id == Some(u32::MAX) || edge_map.len() > u32::MAX as usize {
            return Err(Error::InvalidArgument(
                "delta exceeds u32 graph limits".into(),
            ));
        }
        Ok(Self::pack(
            seq_id, directed, max_id, any_ts, edge_map, tomb_set, node_types,
        ))
    }

    fn pack(
        seq_id: i64,
        directed: bool,
        max_id: Option<u32>,
        any_ts: bool,
        edge_map: AHashMap<(u32, u32), BatchEdgeAttr>,
        tomb_set: AHashSet<(u32, u32)>,
        node_types: Vec<(u32, u16)>,
    ) -> Self {
        let mut sorted_edges: Vec<crate::dynamic::FullDeltaEdge> = edge_map
            .into_iter()
            .map(|((u, v), (w, ts, et, seq))| (u, v, w, ts, et, seq))
            .collect();
        sorted_edges.sort_unstable_by_key(|&(u, v, _, _, _, _)| (u, v));

        let total_e = sorted_edges.len();
        let mut out_nodes = Vec::new();
        let mut out_indptr = Vec::new();
        let mut sources = Vec::with_capacity(total_e);
        let mut indices = Vec::with_capacity(total_e);
        let mut weights = Vec::with_capacity(total_e);
        let mut edge_types = Vec::with_capacity(total_e);
        let mut edge_seq_ids = Vec::with_capacity(total_e);
        let mut ts_vec = if any_ts {
            Some(Vec::with_capacity(total_e))
        } else {
            None
        };

        for (pos, (u, v, w, ts, et, seq)) in sorted_edges.into_iter().enumerate() {
            if out_nodes.last().copied() != Some(u) {
                out_nodes.push(u);
                out_indptr.push(pos as u64);
            }
            sources.push(u);
            indices.push(v);
            weights.push(w);
            edge_types.push(et);
            edge_seq_ids.push(seq);
            if let Some(ref mut tv) = ts_vec {
                tv.push(ts.unwrap_or(0));
            }
        }
        out_indptr.push(total_e as u64);

        // Build compact incoming reverse index over this micro-segment:
        let mut in_edge_pos: Vec<u32> = (0..(total_e as u32)).collect();
        in_edge_pos.sort_unstable_by_key(|&p| (indices[p as usize], sources[p as usize]));
        let mut in_nodes = Vec::new();
        let mut in_indptr = Vec::new();
        for (slot, &epos) in in_edge_pos.iter().enumerate() {
            let d = indices[epos as usize];
            if in_nodes.last().copied() != Some(d) {
                in_nodes.push(d);
                in_indptr.push(slot as u64);
            }
        }
        in_indptr.push(total_e as u64);

        let mut tombstones: Vec<(u32, u32)> = tomb_set.into_iter().collect();
        tombstones.sort_unstable();
        let mut rev_tombstones: Vec<(u32, u32)> = tombstones.iter().map(|&(u, v)| (v, u)).collect();
        rev_tombstones.sort_unstable();

        let mut touched_out = RoaringBitmap::new();
        for &u in &out_nodes {
            touched_out.insert(u);
        }
        for &(u, _) in &tombstones {
            touched_out.insert(u);
        }

        let mut touched_in = RoaringBitmap::new();
        for &v in &in_nodes {
            touched_in.insert(v);
        }
        for &(v, _) in &rev_tombstones {
            touched_in.insert(v);
        }

        Self {
            directed,
            seq_id,
            min_num_nodes: max_id.map_or(0, |m| (m as usize) + 1),
            out_nodes,
            out_indptr,
            indices,
            weights,
            edge_types,
            edge_seq_ids,
            timestamps_ms: ts_vec,
            sources,
            in_nodes,
            in_indptr,
            in_edge_pos,
            tombstones,
            rev_tombstones,
            removed_edges: Vec::new(),
            rev_removed_edges: Vec::new(),
            removal_lease: None,
            node_types,
            touched_out,
            touched_in,
        }
    }

    /// Sequence number carried by this immutable batch.
    pub fn seq_id(&self) -> i64 {
        self.seq_id
    }

    /// Smallest node domain that contains all referenced endpoints.
    pub fn min_num_nodes(&self) -> usize {
        self.min_num_nodes
    }

    /// Number of buffered edge entries (upserts + tombstones) in this micro-segment.
    #[inline]
    pub fn entry_count(&self) -> usize {
        self.indices.len() + self.tombstones.len() + self.removed_edges.len()
    }

    /// Approximate heap memory occupied by this micro-segment in bytes.
    pub fn estimated_heap_bytes(&self) -> usize {
        let mut total = self.out_nodes.capacity() * std::mem::size_of::<u32>()
            + self.out_indptr.capacity() * std::mem::size_of::<u64>()
            + self.indices.capacity() * std::mem::size_of::<u32>()
            + self.weights.capacity() * std::mem::size_of::<f32>()
            + self.edge_types.capacity() * std::mem::size_of::<u16>()
            + self.edge_seq_ids.capacity() * std::mem::size_of::<i64>()
            + self.sources.capacity() * std::mem::size_of::<u32>()
            + self.in_nodes.capacity() * std::mem::size_of::<u32>()
            + self.in_indptr.capacity() * std::mem::size_of::<u64>()
            + self.in_edge_pos.capacity() * std::mem::size_of::<u32>()
            + self.tombstones.capacity() * std::mem::size_of::<(u32, u32)>()
            + self.rev_tombstones.capacity() * std::mem::size_of::<(u32, u32)>()
            + self.node_types.capacity() * std::mem::size_of::<(u32, u16)>()
            + (self.removed_edges.capacity() + self.rev_removed_edges.capacity())
                * std::mem::size_of::<EdgeIdentity>()
            + self.touched_out.serialized_size()
            + self.touched_in.serialized_size();
        if let Some(ref ts) = self.timestamps_ms {
            total += ts.capacity() * std::mem::size_of::<i64>();
        }
        total
    }

    /// True if `(src, dst)` is tombstoned in this segment ($O(\log k)$).
    #[inline]
    pub fn has_tombstone(&self, src: u32, dst: u32) -> bool {
        self.tombstones.binary_search(&(src, dst)).is_ok()
    }

    /// Lookup vertex type override in this segment ($O(\log k)$).
    #[inline]
    pub fn lookup_node_type(&self, node_id: u32) -> Option<u16> {
        self.node_types
            .binary_search_by_key(&node_id, |&(u, _)| u)
            .ok()
            .map(|idx| self.node_types[idx].1)
    }

    /// Return outgoing slice range `[start..end)` in `indices/weights/...` for `src`.
    #[inline]
    pub fn outgoing_range(&self, src: u32) -> Option<(usize, usize)> {
        let idx = self.out_nodes.binary_search(&src).ok()?;
        Some((
            self.out_indptr[idx] as usize,
            self.out_indptr[idx + 1] as usize,
        ))
    }

    /// Return incoming slice range `[start..end)` in `in_edge_pos` for `dst`.
    #[inline]
    pub fn incoming_range(&self, dst: u32) -> Option<(usize, usize)> {
        let idx = self.in_nodes.binary_search(&dst).ok()?;
        Some((
            self.in_indptr[idx] as usize,
            self.in_indptr[idx + 1] as usize,
        ))
    }
}
