//! Tiered Micro-CSR lock-free MVCC graph snapshots (`ArcSwap`), Read-Your-Writes
//! `min_required_seq` watermark synchronization, automatic `u32` vertex hole compaction,
//! and multi-tenant idle space hibernation (`mmap` instant wakeup).
//!
//! Design:
//! - **L0 Base (`Arc<CsrGraph>`)**: Immutable 64B-aligned CSR holding bulk edges, optional
//!   `node_types`, `edge_types`, `edge_seq_ids`, and `timestamps_ms`. Never copied on delta writes.
//! - **L1 Micro-Segments (`Arc<Vec<Arc<MicroDeltaSegment>>>`)**: Each `apply_delta` batch seals its
//!   mutations into a tiny, immutable, destination-sorted [`MicroDeltaSegment`] (indexing both
//!   outgoing and incoming spans) and appends an `Arc` pointer to the segment list before swapping
//!   [`ArcSwap<GraphSnapshot>`]. Previous segments and `base` incur **zero byte copies**, and
//!   concurrent readers execute wait-free (`ArcSwap::load_full()`).
//! - **Background / Threshold Compaction & Hole Reclamation**: When `segments.len()` or total
//!   buffered delta edges reach threshold (or on explicit `compact`), `base + segments` merge into
//!   a fresh `Arc<CsrGraph>` without blocking active readers. When deleted vertices leave `> 50%`
//!   isolated internal `u32` holes, surviving vertices are optionally compacted back to `0..N_alive-1`
//!   and the space's `redb` dictionary is rewritten atomically.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use ahash::{AHashMap, AHashSet};
use arc_swap::ArcSwap;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::catalog::DiskGraphCatalog;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use crate::meta_store::{LocalMetaStore, StoredSpaceManifest};
use crate::storage::{export_graph_ipc, import_graph_ipc_mmap};

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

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
    /// Contiguous space sequence watermark reached by this segment (`space.head_seq`).
    pub seq_id: i64,
    /// High-water `max_vertex_id + 1` referenced inside this segment.
    pub min_num_nodes: usize,
    /// Sorted unique source vertex IDs with upserts (`out_offsets.len() == out_srcs.len() + 1`).
    pub out_srcs: Vec<u32>,
    pub out_offsets: Vec<u32>,
    /// Sorted destination IDs within each `out_srcs[k]` span.
    pub dsts: Vec<u32>,
    pub weights: Vec<f32>,
    pub edge_types: Vec<u16>,
    pub edge_seq_ids: Vec<i64>,
    pub timestamps_ms: Option<Vec<i64>>,
    /// Incoming reverse index (`in_dsts` sorted unique; `in_edge_indices` index into `dsts/weights/...`
    /// paired with `edge_srcs` for $O(\log k)$ bidirectional traversal without copying `base`).
    pub edge_srcs: Vec<u32>,
    pub in_dsts: Vec<u32>,
    pub in_offsets: Vec<u32>,
    pub in_edge_pos: Vec<u32>,
    /// Sorted `(src, dst)` tombstones deleting edges from older segments or `base`.
    pub tombstones: Vec<(u32, u32)>,
    /// Sorted `(dst, src)` mirror of `tombstones` for $O(\log k)$ incoming tombstone checks.
    pub rev_tombstones: Vec<(u32, u32)>,
    /// Sorted `(node_id, node_type)` overrides.
    pub node_types: Vec<(u32, u16)>,
    /// Precomputed bitmap of source vertices with outgoing upserts or tombstones in this segment,
    /// enabling $O(1)$ zero-allocation bypass on clean base CSR rows.
    pub touched_out: RoaringBitmap,
    /// Precomputed bitmap of destination vertices with incoming upserts or tombstones in this segment.
    pub touched_in: RoaringBitmap,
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
        let mut max_id: Option<u32> = None;
        let mut any_ts = false;

        // Last-write-wins deduplication within the batch itself:
        type BatchEdgeAttr = (f32, Option<i64>, u16, i64);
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

        let mut sorted_edges: Vec<(u32, u32, f32, Option<i64>, u16, i64)> = edge_map
            .into_iter()
            .map(|((u, v), (w, ts, et, seq))| (u, v, w, ts, et, seq))
            .collect();
        sorted_edges.sort_unstable_by_key(|&(u, v, _, _, _, _)| (u, v));

        let total_e = sorted_edges.len();
        let mut out_srcs = Vec::new();
        let mut out_offsets = Vec::new();
        let mut edge_srcs = Vec::with_capacity(total_e);
        let mut dsts = Vec::with_capacity(total_e);
        let mut weights = Vec::with_capacity(total_e);
        let mut edge_types = Vec::with_capacity(total_e);
        let mut edge_seq_ids = Vec::with_capacity(total_e);
        let mut ts_vec = if any_ts {
            Some(Vec::with_capacity(total_e))
        } else {
            None
        };

        for (pos, &(u, v, w, ts, et, seq)) in sorted_edges.iter().enumerate() {
            if out_srcs.last().copied() != Some(u) {
                out_srcs.push(u);
                out_offsets.push(pos as u32);
            }
            edge_srcs.push(u);
            dsts.push(v);
            weights.push(w);
            edge_types.push(et);
            edge_seq_ids.push(seq);
            if let Some(ref mut tv) = ts_vec {
                tv.push(ts.unwrap_or(0));
            }
        }
        if !out_srcs.is_empty() {
            out_offsets.push(total_e as u32);
        }

        // Build compact incoming reverse index over this micro-segment:
        let mut rev_order: Vec<u32> = (0..(total_e as u32)).collect();
        rev_order.sort_unstable_by_key(|&p| (dsts[p as usize], edge_srcs[p as usize]));
        let mut in_dsts = Vec::new();
        let mut in_offsets = Vec::new();
        let mut in_edge_pos = Vec::with_capacity(total_e);
        for (slot, &epos) in rev_order.iter().enumerate() {
            let d = dsts[epos as usize];
            if in_dsts.last().copied() != Some(d) {
                in_dsts.push(d);
                in_offsets.push(slot as u32);
            }
            in_edge_pos.push(epos);
        }
        if !in_dsts.is_empty() {
            in_offsets.push(total_e as u32);
        }

        let mut tombstones: Vec<(u32, u32)> = tomb_set.into_iter().collect();
        tombstones.sort_unstable();
        let mut rev_tombstones: Vec<(u32, u32)> = tombstones.iter().map(|&(u, v)| (v, u)).collect();
        rev_tombstones.sort_unstable();

        let mut touched_out = RoaringBitmap::new();
        for &u in &out_srcs {
            touched_out.insert(u);
        }
        for &(u, _) in &tombstones {
            touched_out.insert(u);
        }

        let mut touched_in = RoaringBitmap::new();
        for &v in &in_dsts {
            touched_in.insert(v);
        }
        for &(v, _) in &rev_tombstones {
            touched_in.insert(v);
        }

        Ok(Self {
            seq_id,
            min_num_nodes: max_id.map_or(0, |m| (m as usize) + 1),
            out_srcs,
            out_offsets,
            dsts,
            weights,
            edge_types,
            edge_seq_ids,
            timestamps_ms: ts_vec,
            edge_srcs,
            in_dsts,
            in_offsets,
            in_edge_pos,
            tombstones,
            rev_tombstones,
            node_types,
            touched_out,
            touched_in,
        })
    }

    /// Number of buffered edge entries (upserts + tombstones) in this micro-segment.
    #[inline]
    pub fn entry_count(&self) -> usize {
        self.dsts.len() + self.tombstones.len()
    }

    /// Approximate heap memory occupied by this micro-segment in bytes.
    pub fn estimated_heap_bytes(&self) -> usize {
        let mut total = self.out_srcs.capacity() * std::mem::size_of::<u32>()
            + self.out_offsets.capacity() * std::mem::size_of::<u32>()
            + self.dsts.capacity() * std::mem::size_of::<u32>()
            + self.weights.capacity() * std::mem::size_of::<f32>()
            + self.edge_types.capacity() * std::mem::size_of::<u16>()
            + self.edge_seq_ids.capacity() * std::mem::size_of::<i64>()
            + self.edge_srcs.capacity() * std::mem::size_of::<u32>()
            + self.in_dsts.capacity() * std::mem::size_of::<u32>()
            + self.in_offsets.capacity() * std::mem::size_of::<u32>()
            + self.in_edge_pos.capacity() * std::mem::size_of::<u32>()
            + self.tombstones.capacity() * std::mem::size_of::<(u32, u32)>()
            + self.rev_tombstones.capacity() * std::mem::size_of::<(u32, u32)>()
            + self.node_types.capacity() * std::mem::size_of::<(u32, u16)>()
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

    /// Return outgoing slice range `[start..end)` in `dsts/weights/...` for `src`.
    #[inline]
    pub fn outgoing_range(&self, src: u32) -> Option<(usize, usize)> {
        let idx = self.out_srcs.binary_search(&src).ok()?;
        Some((
            self.out_offsets[idx] as usize,
            self.out_offsets[idx + 1] as usize,
        ))
    }

    /// Return incoming slice range `[start..end)` in `in_edge_pos` for `dst`.
    #[inline]
    pub fn incoming_range(&self, dst: u32) -> Option<(usize, usize)> {
        let idx = self.in_dsts.binary_search(&dst).ok()?;
        Some((
            self.in_offsets[idx] as usize,
            self.in_offsets[idx + 1] as usize,
        ))
    }
}

/// Report returned by [`GraphSnapshot::compact_with_hole_reclaim`].
#[derive(Debug)]
pub struct CompactionReport {
    pub compacted_csr: CsrGraph,
    /// Present when internal `u32` vertex IDs were re-indexed to eliminate dead holes.
    /// `reindexed_old_ids[new_id]` gives the old `u32` vertex ID.
    pub reindexed_old_ids: Option<Vec<u32>>,
}

/// Reusable thread-local scratch buffers for zero-allocation multi-vertex [`GraphSnapshot`] traversal.
#[derive(Debug, Default)]
pub struct SnapshotRowScratch {
    seen_or_deleted: AHashSet<u32>,
    merged: Vec<(u32, f32, Option<i64>, u16, i64)>,
}

impl SnapshotRowScratch {
    /// Allocate an empty reusable [`SnapshotRowScratch`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Wait-free immutable MVCC graph snapshot (`L0 base CSR + L1 MicroDeltaSegment stack`).
#[derive(Debug, Clone)]
pub struct GraphSnapshot {
    pub base: Arc<CsrGraph>,
    pub segments: Arc<Vec<Arc<MicroDeltaSegment>>>,
    pub applied_seq: i64,
    pub effective_num_nodes: usize,
    pub node_names_override: Option<Arc<Vec<String>>>,
    override_name_to_id: Arc<OnceLock<AHashMap<String, u32>>>,
}

impl GraphSnapshot {
    /// Wrap a base [`CsrGraph`] at initial sequence watermark `applied_seq`.
    pub fn from_base(base: Arc<CsrGraph>, applied_seq: i64) -> Self {
        let n = base.num_nodes;
        Self {
            base,
            segments: Arc::new(Vec::new()),
            applied_seq,
            effective_num_nodes: n,
            node_names_override: None,
            override_name_to_id: Arc::new(OnceLock::new()),
        }
    }

    /// Total buffered micro-segment entries across `segments`.
    pub fn pending_delta_entries(&self) -> usize {
        self.segments.iter().map(|s| s.entry_count()).sum()
    }

    /// Estimate total heap bytes occupied by this snapshot (`base` CSR + L1 micro-segments + name overrides).
    pub fn estimated_heap_bytes(&self) -> usize {
        let mut total = self.base.estimated_heap_bytes();
        for seg in self.segments.iter() {
            total += seg.estimated_heap_bytes();
        }
        if let Some(ref ov) = self.node_names_override {
            total += ov.capacity() * std::mem::size_of::<String>();
            for s in ov.iter() {
                total += s.capacity();
            }
        }
        total
    }

    /// True when any timestamp column is present on `base` or any micro-segment.
    pub fn has_timestamps(&self) -> bool {
        self.base.timestamps_ms.is_some() || self.segments.iter().any(|s| s.timestamps_ms.is_some())
    }

    /// True when any edge type column is present on `base` or any micro-segment.
    pub fn has_edge_types(&self) -> bool {
        self.base.edge_types.is_some()
            || self
                .segments
                .iter()
                .any(|s| s.edge_types.iter().any(|&t| t != 0))
    }

    /// True when any provenance `edge_seq_id` is present on `base` or any micro-segment.
    pub fn has_edge_seq_ids(&self) -> bool {
        self.base.edge_seq_ids.is_some()
            || self
                .segments
                .iter()
                .any(|s| s.edge_seq_ids.iter().any(|&sq| sq != 0))
    }

    /// Resolve external vertex key/UUID for `node_id` if available.
    pub fn node_name(&self, node_id: usize) -> Option<&str> {
        if let Some(ref ov) = self.node_names_override
            && let Some(s) = ov.get(node_id)
        {
            return Some(s.as_str());
        }
        self.base
            .node_names
            .as_ref()
            .and_then(|v| v.get(node_id))
            .map(String::as_str)
    }

    /// Resolve an external string/UUID vertex key to its dense `u32` ID in $O(1)$ (building the
    /// reverse hash map lazily at most once per snapshot version).
    pub fn lookup_node_id(&self, key: &str) -> Option<u32> {
        if let Some(ref ov) = self.node_names_override {
            let map = self.override_name_to_id.get_or_init(|| {
                let mut m = AHashMap::with_capacity(ov.len());
                for (idx, name) in ov.iter().enumerate() {
                    m.entry(name.clone()).or_insert(idx as u32);
                }
                m
            });
            return map.get(key).copied();
        }
        self.base.lookup_node_id(key)
    }

    /// Resolve compact 16-bit `node_type` for `node_id` (newest segment override wins).
    #[inline]
    pub fn node_type(&self, node_id: usize) -> u16 {
        let uid = node_id as u32;
        for seg in self.segments.iter().rev() {
            if let Some(nt) = seg.lookup_node_type(uid) {
                return nt;
            }
        }
        self.base.node_type(node_id)
    }

    /// Append a sealed [`MicroDeltaSegment`] without copying `base` or prior segments.
    pub fn with_appended_segment(
        &self,
        seg: Arc<MicroDeltaSegment>,
        names_override: Option<Arc<Vec<String>>>,
    ) -> Self {
        let mut next_segs = (*self.segments).clone();
        let next_seq = self.applied_seq.max(seg.seq_id);
        let next_n = self
            .effective_num_nodes
            .max(seg.min_num_nodes)
            .max(names_override.as_ref().map_or(0, |v| v.len()));
        let (next_names, next_cache) = match names_override {
            Some(ov) => (Some(ov), Arc::new(OnceLock::new())),
            None => (
                self.node_names_override.clone(),
                Arc::clone(&self.override_name_to_id),
            ),
        };
        next_segs.push(seg);
        Self {
            base: Arc::clone(&self.base),
            segments: Arc::new(next_segs),
            applied_seq: next_seq,
            effective_num_nodes: next_n,
            node_names_override: next_names,
            override_name_to_id: next_cache,
        }
    }

    /// Visit merged destination-sorted outgoing edges `(dst, weight, ts_ms, edge_type, edge_seq_id)`
    /// of `node_id` across `segments[newest..oldest]` and `base` with exact last-write-wins & tombstone masking.
    pub fn visit_outgoing_row<F>(&self, node_id: usize, mut f: F)
    where
        F: FnMut(u32, f32, Option<i64>, u16, i64),
    {
        let u = node_id as u32;
        if self.segments.is_empty() || !self.segments.iter().any(|s| s.touched_out.contains(u)) {
            if node_id < self.base.num_nodes {
                let s = self.base.indptr[node_id] as usize;
                let e = self.base.indptr[node_id + 1] as usize;
                for pos in s..e {
                    let ts = self.base.timestamps_ms.as_ref().map(|t| t[pos]);
                    f(
                        self.base.indices[pos],
                        self.base.weights[pos],
                        ts,
                        self.base.edge_type_at(pos),
                        self.base.edge_seq_id_at(pos),
                    );
                }
            }
            return;
        }
        let mut scratch = SnapshotRowScratch::new();
        self.visit_outgoing_row_with_scratch(node_id, &mut scratch, f);
    }

    /// Zero-allocation variant of [`GraphSnapshot::visit_outgoing_row`] reusing `scratch` across vertices.
    pub fn visit_outgoing_row_with_scratch<F>(
        &self,
        node_id: usize,
        scratch: &mut SnapshotRowScratch,
        mut f: F,
    ) where
        F: FnMut(u32, f32, Option<i64>, u16, i64),
    {
        let u = node_id as u32;
        if self.segments.is_empty() || !self.segments.iter().any(|s| s.touched_out.contains(u)) {
            if node_id < self.base.num_nodes {
                let s = self.base.indptr[node_id] as usize;
                let e = self.base.indptr[node_id + 1] as usize;
                for pos in s..e {
                    let ts = self.base.timestamps_ms.as_ref().map(|t| t[pos]);
                    f(
                        self.base.indices[pos],
                        self.base.weights[pos],
                        ts,
                        self.base.edge_type_at(pos),
                        self.base.edge_seq_id_at(pos),
                    );
                }
            }
            return;
        }

        scratch.seen_or_deleted.clear();
        scratch.merged.clear();

        for seg in self.segments.iter().rev() {
            if !seg.touched_out.contains(u) {
                continue;
            }
            if let Some((s, e)) = seg.outgoing_range(u) {
                for pos in s..e {
                    let dst = seg.dsts[pos];
                    if scratch.seen_or_deleted.insert(dst) {
                        let ts = seg.timestamps_ms.as_ref().map(|t| t[pos]);
                        scratch.merged.push((
                            dst,
                            seg.weights[pos],
                            ts,
                            seg.edge_types[pos],
                            seg.edge_seq_ids[pos],
                        ));
                    }
                }
            }
            let start_t = seg.tombstones.partition_point(|&(su, _)| su < u);
            for &(su, dv) in &seg.tombstones[start_t..] {
                if su != u {
                    break;
                }
                scratch.seen_or_deleted.insert(dv);
            }
        }

        if node_id < self.base.num_nodes {
            let bs = self.base.indptr[node_id] as usize;
            let be = self.base.indptr[node_id + 1] as usize;
            if scratch.seen_or_deleted.is_empty() && scratch.merged.is_empty() {
                for pos in bs..be {
                    let ts = self.base.timestamps_ms.as_ref().map(|t| t[pos]);
                    f(
                        self.base.indices[pos],
                        self.base.weights[pos],
                        ts,
                        self.base.edge_type_at(pos),
                        self.base.edge_seq_id_at(pos),
                    );
                }
                return;
            }
            for pos in bs..be {
                let dst = self.base.indices[pos];
                if !scratch.seen_or_deleted.contains(&dst) {
                    let ts = self.base.timestamps_ms.as_ref().map(|t| t[pos]);
                    scratch.merged.push((
                        dst,
                        self.base.weights[pos],
                        ts,
                        self.base.edge_type_at(pos),
                        self.base.edge_seq_id_at(pos),
                    ));
                }
            }
        }

        scratch.merged.sort_unstable_by_key(|&(v, _, _, _, _)| v);
        for &(v, w, ts, et, seq) in &scratch.merged {
            f(v, w, ts, et, seq);
        }
    }

    /// Visit merged incoming edges `(src, weight, ts_ms, edge_type, edge_seq_id)` into `node_id`
    /// across `segments[newest..oldest]` and `base.incoming_csc()` in $O(d_{\text{in}}(u) + \sum \log k_i)$.
    pub fn visit_incoming_row<F>(&self, node_id: usize, mut f: F)
    where
        F: FnMut(u32, f32, Option<i64>, u16, i64),
    {
        if !self.base.directed {
            self.visit_outgoing_row(node_id, f);
            return;
        }
        let dst_u32 = node_id as u32;
        if self.segments.is_empty() || !self.segments.iter().any(|s| s.touched_in.contains(dst_u32))
        {
            if node_id < self.base.num_nodes {
                let csc = self.base.incoming_csc();
                let s = csc.indptr[node_id];
                let e = csc.indptr[node_id + 1];
                for slot in s..e {
                    let src = csc.srcs[slot];
                    let pos = csc.edge_ids[slot];
                    let ts = self.base.timestamps_ms.as_ref().map(|t| t[pos]);
                    f(
                        src,
                        self.base.weights[pos],
                        ts,
                        self.base.edge_type_at(pos),
                        self.base.edge_seq_id_at(pos),
                    );
                }
            }
            return;
        }
        let mut scratch = SnapshotRowScratch::new();
        self.visit_incoming_row_with_scratch(node_id, &mut scratch, f);
    }

    /// Zero-allocation variant of [`GraphSnapshot::visit_incoming_row`] reusing `scratch` across vertices.
    pub fn visit_incoming_row_with_scratch<F>(
        &self,
        node_id: usize,
        scratch: &mut SnapshotRowScratch,
        mut f: F,
    ) where
        F: FnMut(u32, f32, Option<i64>, u16, i64),
    {
        if !self.base.directed {
            self.visit_outgoing_row_with_scratch(node_id, scratch, f);
            return;
        }
        let dst_u32 = node_id as u32;
        if self.segments.is_empty() || !self.segments.iter().any(|s| s.touched_in.contains(dst_u32))
        {
            if node_id < self.base.num_nodes {
                let csc = self.base.incoming_csc();
                let s = csc.indptr[node_id];
                let e = csc.indptr[node_id + 1];
                for slot in s..e {
                    let src = csc.srcs[slot];
                    let pos = csc.edge_ids[slot];
                    let ts = self.base.timestamps_ms.as_ref().map(|t| t[pos]);
                    f(
                        src,
                        self.base.weights[pos],
                        ts,
                        self.base.edge_type_at(pos),
                        self.base.edge_seq_id_at(pos),
                    );
                }
            }
            return;
        }

        scratch.seen_or_deleted.clear();
        for seg in self.segments.iter().rev() {
            if !seg.touched_in.contains(dst_u32) {
                continue;
            }
            if let Some((s, e)) = seg.incoming_range(dst_u32) {
                for slot in s..e {
                    let pos = seg.in_edge_pos[slot] as usize;
                    let src = seg.edge_srcs[pos];
                    if scratch.seen_or_deleted.insert(src) {
                        let ts = seg.timestamps_ms.as_ref().map(|t| t[pos]);
                        f(
                            src,
                            seg.weights[pos],
                            ts,
                            seg.edge_types[pos],
                            seg.edge_seq_ids[pos],
                        );
                    }
                }
            }
            let start_t = seg.rev_tombstones.partition_point(|&(dv, _)| dv < dst_u32);
            for &(dv, su) in &seg.rev_tombstones[start_t..] {
                if dv != dst_u32 {
                    break;
                }
                scratch.seen_or_deleted.insert(su);
            }
        }

        if node_id < self.base.num_nodes {
            let csc = self.base.incoming_csc();
            let s = csc.indptr[node_id];
            let e = csc.indptr[node_id + 1];
            for slot in s..e {
                let src = csc.srcs[slot];
                if !scratch.seen_or_deleted.contains(&src) {
                    let pos = csc.edge_ids[slot];
                    let ts = self.base.timestamps_ms.as_ref().map(|t| t[pos]);
                    f(
                        src,
                        self.base.weights[pos],
                        ts,
                        self.base.edge_type_at(pos),
                        self.base.edge_seq_id_at(pos),
                    );
                }
            }
        }
    }

    /// Approximate total degree (out + in) of `node_id` in $O(1)$ for hub penalty estimation.
    #[inline]
    pub fn approx_total_degree(&self, node_id: usize) -> u32 {
        if node_id < self.base.num_nodes {
            let out_d = self.base.degrees[node_id];
            let in_d = if self.base.directed {
                self.base.incoming_csc().in_degrees[node_id]
            } else {
                0
            };
            out_d.saturating_add(in_d)
        } else {
            1
        }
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
            let mut cloned = (*self.base).clone();
            if let Some(ref ov) = self.node_names_override
                && ov.len() == cloned.num_nodes
            {
                cloned = cloned.with_node_names(Some((**ov).clone()))?;
            }
            return Ok(cloned);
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
        let keep_ts = self.has_timestamps();
        let keep_et = self.has_edge_types();
        let keep_seq = self.has_edge_seq_ids();
        let has_nt = self.base.node_types.is_some()
            || self.segments.iter().any(|s| !s.node_types.is_empty());

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let est = self.base.num_edges() + self.pending_delta_entries();
        let mut indices = Vec::with_capacity(est);
        let mut weights = Vec::with_capacity(est);
        let mut ts_out = if keep_ts {
            Some(Vec::with_capacity(est))
        } else {
            None
        };
        let mut et_out = if keep_et {
            Some(Vec::with_capacity(est))
        } else {
            None
        };
        let mut seq_out = if keep_seq {
            Some(Vec::with_capacity(est))
        } else {
            None
        };

        let mut active_mask = vec![false; n];
        let mut row_scratch = SnapshotRowScratch::new();
        for u in 0..n {
            self.visit_outgoing_row_with_scratch(u, &mut row_scratch, |v, w, ts, et, seq| {
                if (v as usize) < n {
                    active_mask[u] = true;
                    active_mask[v as usize] = true;
                    indices.push(v);
                    weights.push(w);
                    if let Some(ref mut tv) = ts_out {
                        tv.push(ts.unwrap_or(0));
                    }
                    if let Some(ref mut ev) = et_out {
                        ev.push(et);
                    }
                    if let Some(ref mut sv) = seq_out {
                        sv.push(seq);
                    }
                }
            });
            indptr.push(indices.len() as i64);
        }

        let resolved_names: Option<Vec<String>> =
            if self.node_names_override.is_some() || self.base.node_names.is_some() {
                let mut names = Vec::with_capacity(n);
                for u in 0..n {
                    names.push(
                        self.node_name(u)
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| u.to_string()),
                    );
                }
                Some(names)
            } else {
                None
            };

        let resolved_nt: Option<Vec<u16>> = if has_nt {
            Some((0..n).map(|u| self.node_type(u)).collect())
        } else {
            None
        };

        let alive_count = active_mask.iter().filter(|&&a| a).count();
        let hole_ratio = if n == 0 {
            0.0
        } else {
            1.0 - (alive_count as f32 / n as f32)
        };

        if n >= min_nodes_for_reindex && hole_ratio >= hole_ratio_threshold && alive_count < n {
            let mut old_to_new = vec![u32::MAX; n];
            let mut kept_old_ids = Vec::with_capacity(alive_count);
            for (old_u, &alive) in active_mask.iter().enumerate() {
                if alive {
                    old_to_new[old_u] = kept_old_ids.len() as u32;
                    kept_old_ids.push(old_u as u32);
                }
            }
            let new_n = kept_old_ids.len();
            let mut new_indptr = Vec::with_capacity(new_n + 1);
            new_indptr.push(0_i64);
            let mut new_indices = Vec::with_capacity(indices.len());
            let mut new_weights = Vec::with_capacity(weights.len());
            let mut new_ts = ts_out.as_ref().map(|v| Vec::with_capacity(v.len()));
            let mut new_et = et_out.as_ref().map(|v| Vec::with_capacity(v.len()));
            let mut new_seq = seq_out.as_ref().map(|v| Vec::with_capacity(v.len()));

            for &old_u in &kept_old_ids {
                let s = indptr[old_u as usize] as usize;
                let e = indptr[old_u as usize + 1] as usize;
                for pos in s..e {
                    let nv = old_to_new[indices[pos] as usize];
                    if nv != u32::MAX {
                        new_indices.push(nv);
                        new_weights.push(weights[pos]);
                        if let (Some(dst), Some(src)) = (new_ts.as_mut(), ts_out.as_ref()) {
                            dst.push(src[pos]);
                        }
                        if let (Some(dst), Some(src)) = (new_et.as_mut(), et_out.as_ref()) {
                            dst.push(src[pos]);
                        }
                        if let (Some(dst), Some(src)) = (new_seq.as_mut(), seq_out.as_ref()) {
                            dst.push(src[pos]);
                        }
                    }
                }
                new_indptr.push(new_indices.len() as i64);
            }

            let new_names = resolved_names.map(|names| {
                kept_old_ids
                    .iter()
                    .map(|&old| names[old as usize].clone())
                    .collect()
            });
            let new_nt =
                resolved_nt.map(|nt| kept_old_ids.iter().map(|&old| nt[old as usize]).collect());

            let csr = CsrGraph::new_with_direction(
                new_n,
                new_indptr,
                new_indices,
                new_weights,
                self.base.directed,
            )?
            .with_node_names(new_names)?
            .with_node_types(new_nt)?
            .with_edge_types(new_et)?
            .with_edge_seq_ids(new_seq)?
            .with_timestamps_ms(new_ts)?;

            return Ok(CompactionReport {
                compacted_csr: csr,
                reindexed_old_ids: Some(kept_old_ids),
            });
        }

        let csr = CsrGraph::new_with_direction(n, indptr, indices, weights, self.base.directed)?
            .with_node_names(resolved_names)?
            .with_node_types(resolved_nt)?
            .with_edge_types(et_out)?
            .with_edge_seq_ids(seq_out)?
            .with_timestamps_ms(ts_out)?;

        Ok(CompactionReport {
            compacted_csr: csr,
            reindexed_old_ids: None,
        })
    }
}

/// Lock-free MVCC space handle wrapping [`ArcSwap<GraphSnapshot>`] with serialized delta appends,
/// Read-Your-Writes watermark catch-up, and automatic tiered segment compaction.
pub struct SnapshotSpace {
    space_id: String,
    current: ArcSwap<GraphSnapshot>,
    write_lock: Mutex<()>,
    last_access_ms: AtomicI64,
    max_segments: usize,
    max_delta_entries: usize,
}

impl SnapshotSpace {
    /// Create a new [`SnapshotSpace`] rooted at `initial`.
    pub fn new(space_id: impl Into<String>, initial: GraphSnapshot) -> Self {
        Self {
            space_id: space_id.into(),
            current: ArcSwap::from_pointee(initial),
            write_lock: Mutex::new(()),
            last_access_ms: AtomicI64::new(now_unix_ms()),
            max_segments: 16,
            max_delta_entries: 100_000,
        }
    }

    /// Space identifier (`kg_spaces.id`).
    #[inline]
    pub fn space_id(&self) -> &str {
        &self.space_id
    }

    /// Configure auto-compaction thresholds (`max_segments`, `max_delta_entries`).
    pub fn with_thresholds(mut self, max_segments: usize, max_delta_entries: usize) -> Self {
        self.max_segments = max_segments.max(1);
        self.max_delta_entries = max_delta_entries.max(1);
        self
    }

    /// Wait-free $O(1)$ load of the latest immutable [`GraphSnapshot`].
    #[inline]
    pub fn load(&self) -> Arc<GraphSnapshot> {
        self.last_access_ms.store(now_unix_ms(), Ordering::Relaxed);
        self.current.load_full()
    }

    /// Latest contiguous sequence ID (`applied_seq`) reflected in this space.
    #[inline]
    pub fn applied_seq(&self) -> i64 {
        self.current.load().applied_seq
    }

    /// Last access timestamp in Unix epoch milliseconds (used for idle LRU hibernation).
    #[inline]
    pub fn last_access_unix_ms(&self) -> i64 {
        self.last_access_ms.load(Ordering::Relaxed)
    }

    /// Enforce **Read-Your-Writes** consistency: if `min_required_seq > applied_seq`, invokes
    /// `catch_up` under the space's single-flight write mutex and verifies the resulting watermark.
    pub fn ensure_min_seq<F>(
        &self,
        min_required_seq: i64,
        catch_up: F,
    ) -> Result<Arc<GraphSnapshot>>
    where
        F: FnOnce(&Self, i64) -> Result<()>,
    {
        let fast = self.load();
        if min_required_seq <= fast.applied_seq {
            return Ok(fast);
        }
        catch_up(self, min_required_seq)?;
        let after = self.load();
        if after.applied_seq < min_required_seq {
            return Err(Error::Runtime(format!(
                "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                self.space_id, after.applied_seq, min_required_seq
            )));
        }
        Ok(after)
    }

    /// Seal and atomically publish an incremental delta batch as a new [`MicroDeltaSegment`]
    /// (auto-compacting if `max_segments` or `max_delta_entries` is exceeded).
    pub fn apply_delta(
        &self,
        seq_id: i64,
        upserts: &[DeltaEdgeRecord],
        removals: &[(u32, u32)],
        node_types: &[(u32, u16)],
        names_override: Option<Arc<Vec<String>>>,
    ) -> Result<Arc<GraphSnapshot>> {
        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| Error::Internal("SnapshotSpace write_lock poisoned".into()))?;
        let cur = self.current.load_full();
        let seg = Arc::new(MicroDeltaSegment::build(
            seq_id,
            upserts,
            removals,
            node_types,
            cur.base.directed,
        )?);
        let next = cur.with_appended_segment(seg, names_override);

        let final_snap = if next.segments.len() >= self.max_segments
            || next.pending_delta_entries() >= self.max_delta_entries
        {
            let merged_csr = next.materialize_csr()?;
            Arc::new(GraphSnapshot::from_base(
                Arc::new(merged_csr),
                next.applied_seq,
            ))
        } else {
            Arc::new(next)
        };

        self.current.store(Arc::clone(&final_snap));
        self.last_access_ms.store(now_unix_ms(), Ordering::Relaxed);
        Ok(final_snap)
    }

    /// Compact all pending [`MicroDeltaSegment`]s into a fresh base [`CsrGraph`], optionally
    /// reclaiming internal `u32` holes and exporting to Arrow IPC (`ipc_out`).
    pub fn compact(
        &self,
        reclaim_holes: bool,
        hole_ratio_threshold: f32,
        min_nodes_for_reindex: usize,
        meta_store: Option<&LocalMetaStore>,
        ipc_out: Option<&Path>,
    ) -> Result<(Arc<GraphSnapshot>, bool)> {
        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| Error::Internal("SnapshotSpace write_lock poisoned".into()))?;
        let cur = self.current.load_full();
        let report = if reclaim_holes {
            cur.compact_with_hole_reclaim(hole_ratio_threshold, min_nodes_for_reindex)?
        } else {
            CompactionReport {
                compacted_csr: cur.materialize_csr()?,
                reindexed_old_ids: None,
            }
        };
        let did_reindex = report.reindexed_old_ids.is_some();

        if let Some(store) = meta_store {
            if did_reindex && let Some(ref names) = report.compacted_csr.node_names {
                store.replace_space_dictionary(&self.space_id, names)?;
            }
            if let Some(p) = ipc_out {
                store.set_watermark(&self.space_id, cur.applied_seq, Some(&p.to_string_lossy()))?;
            } else {
                store.set_watermark(&self.space_id, cur.applied_seq, None)?;
            }
        }
        if let Some(p) = ipc_out {
            export_graph_ipc(&report.compacted_csr, p)?;
        }

        let fresh = Arc::new(GraphSnapshot::from_base(
            Arc::new(report.compacted_csr),
            cur.applied_seq,
        ));
        self.current.store(Arc::clone(&fresh));
        Ok((fresh, did_reindex))
    }
}

/// Summary status of a multi-tenant graph space managed by [`SpaceManager`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedSpaceInfo {
    pub space_id: String,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub pending_segments: usize,
    pub pending_delta_entries: usize,
    pub applied_seq: i64,
    pub directed: bool,
    pub hibernated: bool,
    pub has_pg_sync: bool,
    #[serde(default)]
    pub disk_scanned: bool,
    #[serde(default)]
    pub resident_bytes: usize,
}

fn fnv1a64_hex(raw: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in raw.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", h)
}

#[derive(Clone)]
struct SpacePgSyncConfig {
    pub dsn: String,
    /// SQL template accepting `{last_seq}` placeholder (or standard `SELECT seq_id, src, dst, weight...`).
    pub delta_query_template: String,
}

enum SpaceResidency {
    Resident(Arc<SnapshotSpace>),
    Hibernated {
        ipc_prefix: PathBuf,
        applied_seq: i64,
        num_nodes: usize,
        num_edges: usize,
        directed: bool,
    },
    DiskScanned {
        catalog: Arc<DiskGraphCatalog>,
        applied_seq: i64,
    },
}

struct ManagedSpaceEntry {
    residency: SpaceResidency,
    pg_sync: Option<SpacePgSyncConfig>,
    pipeline_lock: Arc<Mutex<()>>,
}

/// Multi-tenant graph space manager with `ArcSwap` lock-free reads, Read-Your-Writes PG delta
/// catch-up, single-flight per-space pipeline locks, byte-budgeted LRU `mmap` hibernation,
/// and automatic restart manifest recovery from `redb`.
pub struct SpaceManager {
    spaces: RwLock<BTreeMap<String, ManagedSpaceEntry>>,
    cache_dir: PathBuf,
    meta_store: Option<LocalMetaStore>,
    max_resident_spaces: usize,
    max_resident_bytes: Option<usize>,
    idle_ttl_ms: i64,
}

impl SpaceManager {
    /// Construct a [`SpaceManager`] storing hibernated Arrow IPC snapshots under `cache_dir`.
    pub fn new(
        cache_dir: PathBuf,
        meta_store: Option<LocalMetaStore>,
        max_resident_spaces: usize,
        idle_ttl_ms: i64,
    ) -> Self {
        Self::with_memory_budget(
            cache_dir,
            meta_store,
            max_resident_spaces,
            None,
            idle_ttl_ms,
        )
    }

    /// Construct a [`SpaceManager`] with an optional hard resident heap byte budget (`max_resident_bytes`)
    /// and automatically recover any previously hibernated spaces recorded in `meta_store`.
    pub fn with_memory_budget(
        cache_dir: PathBuf,
        meta_store: Option<LocalMetaStore>,
        max_resident_spaces: usize,
        max_resident_bytes: Option<usize>,
        idle_ttl_ms: i64,
    ) -> Self {
        let mut recovered = BTreeMap::new();
        if let Some(ref store) = meta_store
            && let Ok(manifests) = store.list_space_manifests()
        {
            for m in manifests {
                let prefix = PathBuf::from(&m.ipc_prefix);
                if prefix.with_extension("indptr.arrow").exists()
                    && prefix.with_extension("edges.arrow").exists()
                {
                    recovered.insert(
                        m.space_id,
                        ManagedSpaceEntry {
                            residency: SpaceResidency::Hibernated {
                                ipc_prefix: prefix,
                                applied_seq: m.applied_seq,
                                num_nodes: m.num_nodes,
                                num_edges: m.num_edges,
                                directed: m.directed,
                            },
                            pg_sync: None,
                            pipeline_lock: Arc::new(Mutex::new(())),
                        },
                    );
                }
            }
        }
        Self {
            spaces: RwLock::new(recovered),
            cache_dir,
            meta_store,
            max_resident_spaces: max_resident_spaces.max(1),
            max_resident_bytes: max_resident_bytes.filter(|&b| b > 0),
            idle_ttl_ms: idle_ttl_ms.max(1_000),
        }
    }

    /// Configured cache directory root for hibernated Arrow IPC space files.
    #[inline]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Configured maximum resident byte budget, if any.
    #[inline]
    pub fn max_resident_bytes(&self) -> Option<usize> {
        self.max_resident_bytes
    }

    /// Total estimated heap memory currently occupied by all resident graph spaces in bytes.
    pub fn resident_memory_bytes(&self) -> usize {
        let Ok(guard) = self.spaces.read() else {
            return 0;
        };
        guard
            .values()
            .map(|e| match e.residency {
                SpaceResidency::Resident(ref sp) => sp.load().estimated_heap_bytes(),
                SpaceResidency::Hibernated { .. } | SpaceResidency::DiskScanned { .. } => 0,
            })
            .sum()
    }

    /// Borrow the optional embedded `redb` [`LocalMetaStore`].
    #[inline]
    pub fn meta_store(&self) -> Option<&LocalMetaStore> {
        self.meta_store.as_ref()
    }

    /// Collision-free Arrow IPC filename prefix inside `self.cache_dir` (`space_<sanitized>_<fnv1a64>`),
    /// preventing distinct multi-tenant IDs such as `"tenant_a:space_1"` and `"tenant_a_space:1"`
    /// from overwriting each other on disk.
    fn space_ipc_prefix(&self, space_id: &str) -> PathBuf {
        let sanitized: String = space_id
            .chars()
            .take(48)
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.cache_dir
            .join(format!("space_{}_{}", sanitized, fnv1a64_hex(space_id)))
    }

    /// Mount or replace a named `space_id` with `base_csr`, `applied_seq`, and optional PG delta sync config.
    pub fn mount_space(
        &self,
        space_id: &str,
        mut base_csr: CsrGraph,
        applied_seq: i64,
        pg_dsn: Option<String>,
        pg_delta_query_template: Option<String>,
    ) -> Result<ManagedSpaceInfo> {
        let sid = space_id.trim();
        if sid.is_empty() {
            return Err(Error::InvalidArgument("space_id must not be empty".into()));
        }

        // Seed per-space `redb` vertex dictionary if `base_csr` carries external `node_names`:
        if let Some(ref store) = self.meta_store {
            if let Some(ref names) = base_csr.node_names {
                store.replace_space_dictionary(sid, names)?;
            } else {
                let existing = store.export_space_names(sid)?;
                if existing.len() == base_csr.num_nodes && !existing.is_empty() {
                    base_csr = base_csr.with_node_names(Some(existing))?;
                }
            }
            store.set_watermark(sid, applied_seq, None)?;
        }

        let snap = GraphSnapshot::from_base(Arc::new(base_csr), applied_seq);
        let space = Arc::new(SnapshotSpace::new(sid, snap));
        let pg_sync = match (pg_dsn, pg_delta_query_template) {
            (Some(dsn), Some(tpl)) if !dsn.trim().is_empty() && !tpl.trim().is_empty() => {
                Some(SpacePgSyncConfig {
                    dsn,
                    delta_query_template: tpl,
                })
            }
            _ => None,
        };

        let info = Self::info_from_resident(sid, &space, pg_sync.is_some());
        {
            let mut guard = self
                .spaces
                .write()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard.insert(
                sid.to_string(),
                ManagedSpaceEntry {
                    residency: SpaceResidency::Resident(space),
                    pg_sync,
                    pipeline_lock: Arc::new(Mutex::new(())),
                },
            );
        }
        let _ = self.enforce_resident_cap(Some(sid));
        Ok(info)
    }

    /// Mount or replace a named read-only `< 1 MB` out-of-core [`DiskGraphCatalog`] space (`scan_csv`, `scan_graphar`, `scan_ipc`, `scan_pg`).
    pub fn mount_disk_catalog(
        &self,
        space_id: &str,
        catalog: Arc<DiskGraphCatalog>,
        applied_seq: i64,
    ) -> Result<ManagedSpaceInfo> {
        let sid = space_id.trim();
        if sid.is_empty() {
            return Err(Error::InvalidArgument("space_id must not be empty".into()));
        }
        if let Some(ref store) = self.meta_store {
            if let Ok(Some(names)) = catalog.load_node_names()
                && !names.is_empty()
            {
                store.replace_space_dictionary(sid, &names)?;
            }
            store.set_watermark(sid, applied_seq, None)?;
        }
        let info = ManagedSpaceInfo {
            space_id: sid.to_string(),
            num_nodes: catalog.num_nodes,
            num_edges: catalog.num_edges,
            pending_segments: 0,
            pending_delta_entries: 0,
            applied_seq,
            directed: catalog.directed,
            hibernated: false,
            has_pg_sync: false,
            disk_scanned: true,
            resident_bytes: 0,
        };
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        guard.insert(
            sid.to_string(),
            ManagedSpaceEntry {
                residency: SpaceResidency::DiskScanned {
                    catalog,
                    applied_seq,
                },
                pg_sync: None,
                pipeline_lock: Arc::new(Mutex::new(())),
            },
        );
        Ok(info)
    }

    /// If `space_id` is mounted as an out-of-core `< 1 MB` [`DiskGraphCatalog`], return `(catalog, applied_seq)`.
    pub fn get_disk_catalog(&self, space_id: &str) -> Result<Option<(Arc<DiskGraphCatalog>, i64)>> {
        let sid = space_id.trim();
        let guard = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        Ok(guard.get(sid).and_then(|e| match e.residency {
            SpaceResidency::DiskScanned {
                ref catalog,
                applied_seq,
            } => Some((Arc::clone(catalog), applied_seq)),
            _ => None,
        }))
    }

    /// Unmount and drop `space_id` (removing any hibernated Arrow IPC cache files and persisted manifest).
    pub fn unmount_space(&self, space_id: &str) -> Result<bool> {
        let sid = space_id.trim();
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let removed_entry = guard.remove(sid);
        let existed = removed_entry.is_some();
        drop(guard);

        if let Some(ref store) = self.meta_store {
            let _ = store.delete_space_manifest(sid);
        }

        let mut prefixes = vec![self.space_ipc_prefix(sid)];
        if let Some(ManagedSpaceEntry {
            residency: SpaceResidency::Hibernated { ipc_prefix, .. },
            ..
        }) = removed_entry
            && !prefixes.contains(&ipc_prefix)
        {
            prefixes.push(ipc_prefix);
        }
        for prefix in prefixes {
            for ext in [
                "indptr.arrow",
                "edges.arrow",
                "names.arrow",
                "timestamps.arrow",
                "node_types.arrow",
                "edge_types.arrow",
                "edge_seq_ids.arrow",
            ] {
                let p = prefix.with_extension(ext);
                if p.exists() {
                    let _ = fs::remove_file(p);
                }
            }
        }
        Ok(existed)
    }

    /// Acquire the single-flight pipeline lock for `space_id` (returns `None` if another heavy
    /// pipeline is already running on `space_id`, preventing duplicate concurrent PG rebuilds).
    pub fn try_acquire_pipeline_lock(&self, space_id: &str) -> Result<Arc<Mutex<()>>> {
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        if let Some(entry) = guard.get(space_id.trim()) {
            return Ok(Arc::clone(&entry.pipeline_lock));
        }
        let empty = CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), true)?;
        let space = Arc::new(SnapshotSpace::new(
            space_id.trim(),
            GraphSnapshot::from_base(Arc::new(empty), 0),
        ));
        let lock = Arc::new(Mutex::new(()));
        guard.insert(
            space_id.trim().to_string(),
            ManagedSpaceEntry {
                residency: SpaceResidency::Resident(space),
                pg_sync: None,
                pipeline_lock: Arc::clone(&lock),
            },
        );
        Ok(lock)
    }

    /// Get the resident [`SnapshotSpace`] for `space_id`, transparently waking it via Arrow IPC
    /// `mmap` in milliseconds if it was hibernated.
    pub fn get_or_wake_space(&self, space_id: &str) -> Result<Arc<SnapshotSpace>> {
        let sid = space_id.trim();
        {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            let entry = guard
                .get(sid)
                .ok_or_else(|| Error::InvalidArgument(format!("space '{}' is not mounted", sid)))?;
            if let SpaceResidency::Resident(ref sp) = entry.residency {
                return Ok(Arc::clone(sp));
            }
            if matches!(entry.residency, SpaceResidency::DiskScanned { .. }) {
                return Err(Error::InvalidArgument(format!(
                    "space '{}' is mounted in read-only out-of-core scan_* mode",
                    sid
                )));
            }
        }

        // Wake hibernated space under write lock via Arrow IPC `mmap`:
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let entry = guard
            .get_mut(sid)
            .ok_or_else(|| Error::InvalidArgument(format!("space '{}' is not mounted", sid)))?;
        match entry.residency {
            SpaceResidency::Resident(ref sp) => Ok(Arc::clone(sp)),
            SpaceResidency::DiskScanned { .. } => Err(Error::InvalidArgument(format!(
                "space '{}' is mounted in read-only out-of-core scan_* mode",
                sid
            ))),
            SpaceResidency::Hibernated {
                ref ipc_prefix,
                applied_seq,
                ..
            } => {
                let csr = import_graph_ipc_mmap(ipc_prefix)?;
                let sp = Arc::new(SnapshotSpace::new(
                    sid,
                    GraphSnapshot::from_base(Arc::new(csr), applied_seq),
                ));
                entry.residency = SpaceResidency::Resident(Arc::clone(&sp));
                Ok(sp)
            }
        }
    }

    /// Obtain a Read-Your-Writes consistent [`GraphSnapshot`] (`applied_seq >= min_required_seq`),
    /// automatically pulling missing `seq_id > applied_seq` rows from PostgreSQL when configured.
    pub fn load_snapshot_at_least(
        &self,
        space_id: &str,
        min_required_seq: i64,
    ) -> Result<Arc<GraphSnapshot>> {
        let space = self.get_or_wake_space(space_id)?;
        let fast = space.load();
        if min_required_seq <= 0 || fast.applied_seq >= min_required_seq {
            return Ok(fast);
        }

        let pg_cfg = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard.get(space_id.trim()).and_then(|e| e.pg_sync.clone())
        };

        space.ensure_min_seq(min_required_seq, |sp, _target| {
            let Some(cfg) = pg_cfg else {
                return Ok(());
            };
            self.pull_and_apply_pg_delta(sp, &cfg)
        })
    }

    /// Explicitly trigger incremental PostgreSQL delta catch-up (`seq_id > applied_seq`) on `space_id`.
    pub fn sync_space_from_pg(
        &self,
        space_id: &str,
        override_dsn: Option<&str>,
        override_query: Option<&str>,
    ) -> Result<ManagedSpaceInfo> {
        let space = self.get_or_wake_space(space_id)?;
        let cfg = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            let stored = guard.get(space_id.trim()).and_then(|e| e.pg_sync.clone());
            match (override_dsn, override_query, stored) {
                (Some(d), Some(q), _) if !d.is_empty() && !q.is_empty() => SpacePgSyncConfig {
                    dsn: d.to_string(),
                    delta_query_template: q.to_string(),
                },
                (None, Some(q), Some(st)) if !q.is_empty() => SpacePgSyncConfig {
                    dsn: st.dsn,
                    delta_query_template: q.to_string(),
                },
                (_, _, Some(st)) => st,
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "space '{}' has no PostgreSQL delta sync DSN/query configured",
                        space_id
                    )));
                }
            }
        };
        self.pull_and_apply_pg_delta(&space, &cfg)?;
        self.space_info(space_id)
    }

    fn pull_and_apply_pg_delta(
        &self,
        space: &SnapshotSpace,
        cfg: &SpacePgSyncConfig,
    ) -> Result<()> {
        let cur_seq = space.applied_seq();
        let sql = cfg
            .delta_query_template
            .replace("{last_seq}", &cur_seq.to_string());
        let rows = crate::pg_stream::pull_pg_delta_rows(&cfg.dsn, &sql)?;
        if rows.is_empty() {
            return Ok(());
        }
        self.apply_external_delta_rows(space.space_id(), &rows)
    }

    /// Intern external string/UUID vertex keys for `rows` and apply them atomically to `space_id`.
    pub fn apply_external_delta_rows(
        &self,
        space_id: &str,
        rows: &[crate::pg_stream::PgDeltaRow],
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let space = self.get_or_wake_space(space_id)?;
        let cur = space.load();

        let mut names_vec: Vec<String> = if let Some(ref ov) = cur.node_names_override {
            (**ov).clone()
        } else if let Some(ref bn) = cur.base.node_names {
            bn.clone()
        } else if let Some(ref store) = self.meta_store {
            store.export_space_names(space_id)?
        } else {
            (0..cur.effective_num_nodes)
                .map(|i| i.to_string())
                .collect()
        };

        let mut key_to_id: AHashMap<String, u32> =
            AHashMap::with_capacity(names_vec.len() + rows.len() * 2);
        for (idx, name) in names_vec.iter().enumerate() {
            key_to_id.insert(name.clone(), idx as u32);
        }

        let mut new_keys: Vec<String> = Vec::new();
        let mut resolve_key = |k: &str| -> u32 {
            if let Some(&id) = key_to_id.get(k) {
                id
            } else {
                let id = names_vec.len() as u32;
                names_vec.push(k.to_string());
                key_to_id.insert(k.to_string(), id);
                new_keys.push(k.to_string());
                id
            }
        };

        let mut upserts = Vec::with_capacity(rows.len());
        let mut removals = Vec::new();
        let mut max_seq = cur.applied_seq;

        for row in rows {
            if row.seq_id > max_seq {
                max_seq = row.seq_id;
            }
            let u = resolve_key(&row.src_key);
            let v = resolve_key(&row.dst_key);
            if row.is_deleted {
                removals.push((u, v));
            } else {
                upserts.push(DeltaEdgeRecord {
                    src: u,
                    dst: v,
                    weight: row.weight,
                    timestamp_ms: row.timestamp_ms,
                    edge_type: row.edge_type,
                    edge_seq_id: row.seq_id,
                });
            }
        }

        if let Some(ref store) = self.meta_store {
            if !new_keys.is_empty() {
                let refs: Vec<&str> = new_keys.iter().map(String::as_str).collect();
                let _ = store.intern_space_nodes(space_id, &refs)?;
            }
            store.set_watermark(space_id, max_seq, None)?;
        }

        let _ = space.apply_delta(max_seq, &upserts, &removals, &[], Some(Arc::new(names_vec)))?;
        Ok(())
    }

    fn info_from_resident(
        space_id: &str,
        space: &SnapshotSpace,
        has_pg_sync: bool,
    ) -> ManagedSpaceInfo {
        let snap = space.current.load();
        ManagedSpaceInfo {
            space_id: space_id.to_string(),
            num_nodes: snap.effective_num_nodes,
            num_edges: snap.base.num_edges()
                + snap.segments.iter().map(|s| s.dsts.len()).sum::<usize>(),
            pending_segments: snap.segments.len(),
            pending_delta_entries: snap.pending_delta_entries(),
            applied_seq: snap.applied_seq,
            directed: snap.base.directed,
            hibernated: false,
            has_pg_sync,
            disk_scanned: false,
            resident_bytes: snap.estimated_heap_bytes(),
        }
    }

    /// Batch-resolve dense `u32` vertex IDs back to external `UUID`/string keys for `space_id` in
    /// $O(K)$ (resident in-memory names) or $O(K \log N)$ (`redb` dictionary without waking disk).
    /// Unmapped or out-of-bounds IDs resolve to `""`, preserving 1:1 positional alignment with `ids`.
    pub fn resolve_space_nodes(&self, space_id: &str, ids: &[u32]) -> Result<Vec<String>> {
        let sid = space_id.trim();
        if sid.is_empty() {
            return Err(Error::InvalidArgument("space_id must not be empty".into()));
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        // 1. Fast lock-free O(1)-per-id slice lookup when `space_id` is currently resident in RAM:
        let resident_opt = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard.get(sid).and_then(|e| match e.residency {
                SpaceResidency::Resident(ref sp) => Some(Arc::clone(sp)),
                SpaceResidency::Hibernated { .. } | SpaceResidency::DiskScanned { .. } => None,
            })
        };
        if let Some(sp) = resident_opt {
            let snap = sp.load();
            if let Some(names) = snap
                .node_names_override
                .as_deref()
                .map(Vec::as_slice)
                .or(snap.base.node_names.as_deref())
            {
                let mut out = Vec::with_capacity(ids.len());
                let mut missing_indices = Vec::new();
                for (pos, &id) in ids.iter().enumerate() {
                    if let Some(k) = names.get(id as usize) {
                        out.push(k.clone());
                    } else {
                        out.push(String::new());
                        missing_indices.push((pos, id));
                    }
                }
                if !missing_indices.is_empty()
                    && let Some(ref store) = self.meta_store
                {
                    let extra_ids: Vec<u32> = missing_indices.iter().map(|&(_, id)| id).collect();
                    if let Ok(extra_keys) = store.resolve_space_nodes(sid, &extra_ids) {
                        for ((pos, _), k) in missing_indices.into_iter().zip(extra_keys) {
                            out[pos] = k;
                        }
                    }
                }
                return Ok(out);
            }
        }

        // 2. O(K log N) single-transaction `redb` lookup (works even while `space_id` is hibernated):
        if let Some(ref store) = self.meta_store {
            return store.resolve_space_nodes(sid, ids);
        }

        // 2b. DiskScanned catalog fallback when running without `--meta-db`:
        if let Some((catalog, _)) = self.get_disk_catalog(sid)? {
            let names = catalog.load_node_names()?;
            return Ok(ids
                .iter()
                .map(|&id| {
                    names
                        .as_deref()
                        .and_then(|ns| ns.get(id as usize).cloned())
                        .unwrap_or_default()
                })
                .collect());
        }

        // 3. Fallback when running without `--meta-db` and `space_id` is hibernated:
        let sp = self.get_or_wake_space(sid)?;
        let snap = sp.load();
        let names = snap
            .node_names_override
            .as_deref()
            .map(Vec::as_slice)
            .or(snap.base.node_names.as_deref());
        Ok(ids
            .iter()
            .map(|&id| {
                names
                    .and_then(|ns| ns.get(id as usize).cloned())
                    .unwrap_or_default()
            })
            .collect())
    }

    /// Return metadata for a single `space_id`.
    pub fn space_info(&self, space_id: &str) -> Result<ManagedSpaceInfo> {
        let sid = space_id.trim();
        let guard = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let entry = guard
            .get(sid)
            .ok_or_else(|| Error::InvalidArgument(format!("space '{}' is not mounted", sid)))?;
        let has_pg = entry.pg_sync.is_some();
        Ok(match entry.residency {
            SpaceResidency::Resident(ref sp) => Self::info_from_resident(sid, sp, has_pg),
            SpaceResidency::Hibernated {
                applied_seq,
                num_nodes,
                num_edges,
                directed,
                ..
            } => ManagedSpaceInfo {
                space_id: sid.to_string(),
                num_nodes,
                num_edges,
                pending_segments: 0,
                pending_delta_entries: 0,
                applied_seq,
                directed,
                hibernated: true,
                has_pg_sync: has_pg,
                disk_scanned: false,
                resident_bytes: 0,
            },
            SpaceResidency::DiskScanned {
                ref catalog,
                applied_seq,
            } => ManagedSpaceInfo {
                space_id: sid.to_string(),
                num_nodes: catalog.num_nodes,
                num_edges: catalog.num_edges,
                pending_segments: 0,
                pending_delta_entries: 0,
                applied_seq,
                directed: catalog.directed,
                hibernated: false,
                has_pg_sync: false,
                disk_scanned: true,
                resident_bytes: 0,
            },
        })
    }

    /// List all mounted and hibernated graph spaces.
    pub fn list_spaces(&self) -> Result<Vec<ManagedSpaceInfo>> {
        let guard = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let mut out = Vec::with_capacity(guard.len());
        for (sid, entry) in guard.iter() {
            let has_pg = entry.pg_sync.is_some();
            match entry.residency {
                SpaceResidency::Resident(ref sp) => {
                    out.push(Self::info_from_resident(sid, sp, has_pg));
                }
                SpaceResidency::Hibernated {
                    applied_seq,
                    num_nodes,
                    num_edges,
                    directed,
                    ..
                } => {
                    out.push(ManagedSpaceInfo {
                        space_id: sid.clone(),
                        num_nodes,
                        num_edges,
                        pending_segments: 0,
                        pending_delta_entries: 0,
                        applied_seq,
                        directed,
                        hibernated: true,
                        has_pg_sync: has_pg,
                        disk_scanned: false,
                        resident_bytes: 0,
                    });
                }
                SpaceResidency::DiskScanned {
                    ref catalog,
                    applied_seq,
                } => {
                    out.push(ManagedSpaceInfo {
                        space_id: sid.clone(),
                        num_nodes: catalog.num_nodes,
                        num_edges: catalog.num_edges,
                        pending_segments: 0,
                        pending_delta_entries: 0,
                        applied_seq,
                        directed: catalog.directed,
                        hibernated: false,
                        has_pg_sync: false,
                        disk_scanned: true,
                        resident_bytes: 0,
                    });
                }
            }
        }
        Ok(out)
    }

    /// Hibernate spaces idle longer than `self.idle_ttl_ms` onto local Arrow IPC files, freeing RAM.
    pub fn evict_idle_spaces(&self) -> Result<usize> {
        let cutoff = now_unix_ms() - self.idle_ttl_ms;
        let candidates: Vec<String> = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard
                .iter()
                .filter_map(|(sid, entry)| match entry.residency {
                    SpaceResidency::Resident(ref sp) if sp.last_access_unix_ms() <= cutoff => {
                        Some(sid.clone())
                    }
                    _ => None,
                })
                .collect()
        };
        let mut count = 0;
        for sid in candidates {
            if self.hibernate_space(&sid)? {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Explicitly hibernate `space_id` to local Arrow IPC files so its RAM buffers are released
    /// until the next query transparently wakes it via `mmap`.
    pub fn hibernate_space(&self, space_id: &str) -> Result<bool> {
        let sid = space_id.trim();
        let sp_opt = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard.get(sid).and_then(|e| match e.residency {
                SpaceResidency::Resident(ref sp) => Some(Arc::clone(sp)),
                SpaceResidency::Hibernated { .. } | SpaceResidency::DiskScanned { .. } => None,
            })
        };
        let Some(sp) = sp_opt else {
            return Ok(false);
        };
        fs::create_dir_all(&self.cache_dir)?;
        let ipc_prefix = self.space_ipc_prefix(sid);
        let (compacted, _) =
            sp.compact(false, 0.5, 64, self.meta_store.as_ref(), Some(&ipc_prefix))?;
        if let Some(ref store) = self.meta_store {
            let _ = store.save_space_manifest(&StoredSpaceManifest {
                space_id: sid.to_string(),
                ipc_prefix: ipc_prefix.to_string_lossy().into_owned(),
                applied_seq: compacted.applied_seq,
                num_nodes: compacted.base.num_nodes,
                num_edges: compacted.base.num_edges(),
                directed: compacted.base.directed,
                updated_at_ms: now_unix_ms(),
            });
        }
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        if let Some(entry) = guard.get_mut(sid) {
            entry.residency = SpaceResidency::Hibernated {
                ipc_prefix,
                applied_seq: compacted.applied_seq,
                num_nodes: compacted.base.num_nodes,
                num_edges: compacted.base.num_edges(),
                directed: compacted.base.directed,
            };
            return Ok(true);
        }
        Ok(false)
    }

    /// Enforce both `max_resident_spaces` count limit and `max_resident_bytes` memory budget
    /// by hibernating the least-recently-accessed resident spaces onto `mmap`-ready Arrow IPC files.
    pub fn enforce_memory_budget(&self, pin_space_id: Option<&str>) -> Result<()> {
        self.enforce_resident_cap(pin_space_id)
    }

    fn enforce_resident_cap(&self, pin_space_id: Option<&str>) -> Result<()> {
        let mut resident_lru: Vec<(i64, usize, String)> = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard
                .iter()
                .filter_map(|(sid, entry)| match entry.residency {
                    SpaceResidency::Resident(ref sp) => Some((
                        sp.last_access_unix_ms(),
                        sp.load().estimated_heap_bytes(),
                        sid.clone(),
                    )),
                    SpaceResidency::Hibernated { .. } | SpaceResidency::DiskScanned { .. } => None,
                })
                .collect()
        };
        let mut cur_count = resident_lru.len();
        let mut cur_bytes: usize = resident_lru.iter().map(|&(_, b, _)| b).sum();
        let over_count = cur_count > self.max_resident_spaces;
        let over_bytes = self.max_resident_bytes.is_some_and(|cap| cur_bytes > cap);
        if !over_count && !over_bytes {
            return Ok(());
        }
        resident_lru.sort_unstable_by_key(|&(ts, _, _)| ts);
        for (_, bytes, sid) in resident_lru {
            let still_over_count = cur_count > self.max_resident_spaces;
            let still_over_bytes = self.max_resident_bytes.is_some_and(|cap| cur_bytes > cap);
            if !still_over_count && !still_over_bytes {
                break;
            }
            if pin_space_id == Some(sid.as_str()) {
                continue;
            }
            if self.hibernate_space(&sid)? {
                cur_count = cur_count.saturating_sub(1);
                cur_bytes = cur_bytes.saturating_sub(bytes);
            }
        }
        Ok(())
    }
}
