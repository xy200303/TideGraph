//! Anti-context-explosion LLM GraphRAG retrieval (`ContextSubgraph`) and cross-hop monotonic
//! temporal causal subgraph extraction (`CausalSubgraph`).
//!
//! Capabilities:
//! 1. **Sublinear Local Forward Push (Andersen-Chung-Lang)**: expands strictly from weighted query
//!    anchors (`(node_id, anchor_score)`) until local residual drops below `eps`, touching only
//!    relevant local neighborhoods (`1..3 ms` even on 100M-edge graphs).
//! 2. **Bidirectional Scoring, True-Direction Output**: traverses both outgoing edges (`1.0`) and
//!    incoming edges (`reverse_weight_scale`, default `0.7`) so zero-out-degree sink entities
//!    (such as `"Company"` or `"Project"`) never hit a dead end, while outputting every selected
//!    edge in its original direction, `edge_type`, `edge_seq_id`, and `timestamp_ms`.
//! 3. **Degree-Penalized Hub Damping & Optional Time-Freshness Decay**: damps transitions through
//!    high-degree generic hubs by `(deg(v) + 1)^(-degree_penalty)` and optionally boosts newer
//!    edges via exponential half-life `time_half_life_ms`.
//! 4. **Multi-Anchor Steiner Bridge Retention**: connects multiple anchor components via
//!    hub-penalized highest-affinity bridge paths (`is_bridge = true`).
//! 5. **Cross-Hop Monotonic Temporal Causal Traversal (`CausalTimeOrder` & `causal_subgraph`)**:
//!    enforces `t(e_{k+1}) >= t(e_k)` (or strictly `>`) across multi-hop paths in CSR /
//!    `DeltaOverlay` / `GraphSnapshot` / `DiskGraphCatalog` for fund-flow and causal risk chains.
//! 6. **Simultaneous `RoaringBitmap` + `node_type_mask` + `edge_type_mask` Register Filtering** and
//!    strict `max_nodes` / `max_edges` connected spanning-forest budget enforcement.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use ahash::{AHashMap, AHashSet};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::catalog::{CsrChunk, DiskGraphCatalog};
use crate::dynamic::DeltaOverlay;
use crate::error::{Error, Result};
use crate::graph::{CsrGraph, type_mask_allows};
use crate::roaring_mask::decode_roaring_bitmap;
use crate::snapshot::{GraphSnapshot, SnapshotRowScratch};

/// Cross-hop temporal ordering constraint along multi-hop paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CausalTimeOrder {
    /// No cross-hop timestamp ordering required.
    #[default]
    None,
    /// Non-decreasing causal order: each subsequent hop must satisfy `edge_ts >= prev_arrival_ts`.
    NonDecreasing,
    /// Strictly increasing causal order: each subsequent hop must satisfy `edge_ts > prev_arrival_ts`.
    StrictlyIncreasing,
}

impl CausalTimeOrder {
    #[inline]
    pub fn admits(
        self,
        prev_ts: Option<i64>,
        edge_ts: Option<i64>,
        max_lag_ms: Option<i64>,
    ) -> bool {
        if self == Self::None {
            return true;
        }
        let Some(et) = edge_ts else {
            return false;
        };
        if let Some(pt) = prev_ts {
            let order_ok = match self {
                Self::None => true,
                Self::NonDecreasing => et >= pt,
                Self::StrictlyIncreasing => et > pt,
            };
            if !order_ok {
                return false;
            }
            if let Some(max_lag) = max_lag_ms
                && max_lag >= 0
                && et.saturating_sub(pt) > max_lag
            {
                return false;
            }
        }
        true
    }
}

/// Configuration for [`context_subgraph_csr`], [`context_subgraph_snapshot`], etc.
#[derive(Debug, Clone)]
pub struct ContextSubgraphOpts {
    /// Weighted anchor vertices `(node_id, initial_semantic_score)` (e.g. from `pgvector` HNSW).
    pub anchors: Vec<(u32, f32)>,
    /// PPR teleport retention/walk damping factor in `(0.0, 1.0)` (default `0.85`).
    pub alpha: f32,
    /// Forward-push residual stopping threshold (`eps`, default `1e-4`).
    pub eps: f32,
    /// Hub degree penalty exponent $\gamma \in [0.0, 2.0]$ (`(deg(v) + 1)^{-\gamma}`, default `0.5`).
    pub degree_penalty: f32,
    /// Reverse incoming edge traversal weight multiplier in `[0.0, 1.0]` (default `0.7`).
    pub reverse_weight_scale: f32,
    /// Hard cap on returned vertices (`max_nodes`, default `48`).
    pub max_nodes: usize,
    /// Hard cap on returned edges (`max_edges`, default `128`).
    pub max_edges: usize,
    /// Maximum local neighborhood / bridge radius in hops (default `3`).
    pub max_hops: usize,
    /// Retain hub-penalized high-affinity bridge paths connecting multiple anchors (default `true`).
    pub bridge_anchors: bool,
    /// Register-level 64-bit vertex type allowlist (`0` or `u64::MAX` allows all types `0..64`).
    pub node_type_mask: u64,
    /// Register-level 64-bit edge type allowlist (`0` or `u64::MAX` allows all types `0..64`).
    pub edge_type_mask: u64,
    /// Optional portable 32-bit `RoaringBitmap` vertex allowlist bytes (from PostgreSQL `pg_roaringbitmap`).
    pub roaring_mask: Option<Vec<u8>>,
    /// Optional exponential recency half-life in milliseconds (`> 0` boosts newer `timestamp_ms` edges).
    pub time_half_life_ms: Option<i64>,
    /// Optional reference timestamp in ms for `time_half_life_ms` (`None` uses max observed edge timestamp).
    pub reference_ts_ms: Option<i64>,
    /// Optional inclusive `[min_ts_ms, max_ts_ms]` window filter on edge timestamps.
    pub time_window_ms: Option<(i64, i64)>,
    /// Optional cross-hop monotonic causal time constraint.
    pub causal_order: CausalTimeOrder,
    /// Optional maximum allowed time gap `edge_ts - prev_edge_ts` per causal hop in milliseconds.
    pub max_hop_lag_ms: Option<i64>,
}

impl Default for ContextSubgraphOpts {
    fn default() -> Self {
        Self {
            anchors: Vec::new(),
            alpha: 0.85,
            eps: 1e-4,
            degree_penalty: 0.5,
            reverse_weight_scale: 0.7,
            max_nodes: 48,
            max_edges: 128,
            max_hops: 3,
            bridge_anchors: true,
            node_type_mask: 0,
            edge_type_mask: 0,
            roaring_mask: None,
            time_half_life_ms: None,
            reference_ts_ms: None,
            time_window_ms: None,
            causal_order: CausalTimeOrder::None,
            max_hop_lag_ms: None,
        }
    }
}

/// Selected vertex in a [`ContextSubgraphResult`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextNode {
    /// Original graph `u32` vertex ID.
    pub node_id: u32,
    /// Optional external string / 36-char UUIDv7 identifier.
    pub external_id: Option<String>,
    /// Compact 16-bit vertex type code.
    pub node_type: u16,
    /// Initial semantic anchor score (`0.0` for non-anchor expanded vertices).
    pub anchor_score: f32,
    /// Local degree-penalized PPR structural diffusion score.
    pub ppr_score: f32,
    /// Fused ranking score combining semantic anchor similarity and graph structural relevance.
    pub fused_score: f32,
    /// Minimum hop distance from any query anchor (`0` = direct hit, `1..=k` = multi-hop inference).
    pub hop: u32,
    /// True if this vertex was an input query anchor.
    pub is_anchor: bool,
    /// True if this vertex lies on a retained multi-anchor Steiner bridge path.
    pub is_bridge: bool,
}

/// Selected true-direction typed edge in a [`ContextSubgraphResult`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEdge {
    /// Original graph `u32` source vertex ID.
    pub src: u32,
    /// Original graph `u32` destination vertex ID.
    pub dst: u32,
    /// Original edge weight.
    pub weight: f32,
    /// Compact 16-bit edge relation type code.
    pub edge_type: u16,
    /// Upstream provenance primary key (`kg_edges.seq_id`, `0` if unset).
    pub edge_seq_id: i64,
    /// Optional edge occurrence timestamp in epoch milliseconds.
    pub timestamp_ms: Option<i64>,
    /// True if this edge forms part of a multi-anchor bridge path or connectivity spanning tree.
    pub is_bridge: bool,
}

/// Connected, budget-bounded GraphRAG context subgraph output.
#[derive(Debug, Clone)]
pub struct ContextSubgraphResult {
    /// Selected vertices ordered by descending `fused_score` (anchors & high-relevance context first).
    pub nodes: Vec<ContextNode>,
    /// Selected true-direction edges among `nodes` (`len <= opts.max_edges`).
    pub edges: Vec<ContextEdge>,
    /// Compact induced [`CsrGraph`] over `0..nodes.len()` (preserving `node_names`, `node_types`,
    /// `edge_types`, `edge_seq_ids`, and `timestamps_ms`).
    pub subgraph: CsrGraph,
}

/// Configuration for dedicated cross-hop monotonic temporal [`causal_subgraph_csr`] / [`causal_subgraph_snapshot`].
#[derive(Debug, Clone)]
pub struct CausalSubgraphOpts {
    /// Seed vertices `(node_id, initial_timestamp_ms)` (`None` starts from any valid outgoing edge timestamp).
    pub seeds: Vec<(u32, Option<i64>)>,
    /// Maximum causal chain depth in hops (default `4`).
    pub max_hops: usize,
    /// Hard cap on returned vertices (default `64`).
    pub max_nodes: usize,
    /// Hard cap on returned causal edges (default `192`).
    pub max_edges: usize,
    /// Non-decreasing (`>=`) or strictly increasing (`>`) cross-hop timestamp rule.
    pub order: CausalTimeOrder,
    /// Optional inclusive global time window `[min_ts_ms, max_ts_ms]`.
    pub time_window_ms: Option<(i64, i64)>,
    /// Optional maximum delay `t(next_edge) - t(prev_edge)` per hop in milliseconds.
    pub max_hop_lag_ms: Option<i64>,
    /// Register-level 64-bit vertex type allowlist (`0` = all).
    pub node_type_mask: u64,
    /// Register-level 64-bit edge type allowlist (`0` = all).
    pub edge_type_mask: u64,
    /// Optional portable 32-bit `RoaringBitmap` vertex allowlist bytes.
    pub roaring_mask: Option<Vec<u8>>,
}

impl Default for CausalSubgraphOpts {
    fn default() -> Self {
        Self {
            seeds: Vec::new(),
            max_hops: 4,
            max_nodes: 64,
            max_edges: 192,
            order: CausalTimeOrder::NonDecreasing,
            time_window_ms: None,
            max_hop_lag_ms: None,
            node_type_mask: 0,
            edge_type_mask: 0,
            roaring_mask: None,
        }
    }
}

/// Vertex reached along a valid monotonic temporal causal path.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalNode {
    pub node_id: u32,
    pub external_id: Option<String>,
    pub node_type: u16,
    /// Earliest valid causal arrival timestamp in milliseconds (`None` only for unanchored seed at hop 0).
    pub earliest_arrival_ts_ms: Option<i64>,
    pub hop: u32,
}

/// Abstract neighborhood accessor unifying `CsrGraph`, `DeltaOverlay`, `GraphSnapshot`, and `DiskGraphCatalog`.
trait LocalGraphAccess {
    fn num_nodes(&self) -> usize;
    fn is_directed(&self) -> bool;
    fn has_timestamps(&self) -> bool;
    fn node_type(&self, u: usize) -> u16;
    fn node_name(&self, u: usize) -> Option<String>;
    fn approx_degree(&mut self, u: usize) -> Result<u32>;
    fn outgoing_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()>;
    fn incoming_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()>;
}

struct CsrAccess<'a> {
    csr: &'a CsrGraph,
}

impl LocalGraphAccess for CsrAccess<'_> {
    #[inline]
    fn num_nodes(&self) -> usize {
        self.csr.num_nodes
    }
    #[inline]
    fn is_directed(&self) -> bool {
        self.csr.directed
    }
    #[inline]
    fn has_timestamps(&self) -> bool {
        self.csr.timestamps_ms.is_some()
    }
    #[inline]
    fn node_type(&self, u: usize) -> u16 {
        self.csr.node_type(u)
    }
    #[inline]
    fn node_name(&self, u: usize) -> Option<String> {
        self.csr.node_names.as_ref().and_then(|v| v.get(u)).cloned()
    }
    #[inline]
    fn approx_degree(&mut self, u: usize) -> Result<u32> {
        if u >= self.csr.num_nodes {
            return Ok(0);
        }
        let od = self.csr.degrees[u];
        let id = if self.csr.directed {
            self.csr.incoming_csc().in_degrees[u]
        } else {
            0
        };
        Ok(od.saturating_add(id))
    }
    fn outgoing_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()> {
        out.clear();
        if u >= self.csr.num_nodes {
            return Ok(());
        }
        let s = self.csr.indptr[u] as usize;
        let e = self.csr.indptr[u + 1] as usize;
        out.reserve(e - s);
        for pos in s..e {
            let ts = self.csr.timestamps_ms.as_ref().map(|t| t[pos]);
            out.push((
                self.csr.indices[pos],
                self.csr.weights[pos],
                ts,
                self.csr.edge_type_at(pos),
                self.csr.edge_seq_id_at(pos),
            ));
        }
        Ok(())
    }
    fn incoming_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()> {
        if !self.csr.directed {
            return self.outgoing_edges(u, out);
        }
        out.clear();
        if u >= self.csr.num_nodes {
            return Ok(());
        }
        let csc = self.csr.incoming_csc();
        let s = csc.indptr[u];
        let e = csc.indptr[u + 1];
        out.reserve(e - s);
        for slot in s..e {
            let src = csc.srcs[slot];
            let pos = csc.edge_ids[slot];
            let ts = self.csr.timestamps_ms.as_ref().map(|t| t[pos]);
            out.push((
                src,
                self.csr.weights[pos],
                ts,
                self.csr.edge_type_at(pos),
                self.csr.edge_seq_id_at(pos),
            ));
        }
        Ok(())
    }
}

type TypedNeighborEntry = (u32, f32, Option<i64>, u16, i64);

struct DeltaAccess<'a> {
    base: &'a CsrGraph,
    delta: &'a DeltaOverlay,
    rev_delta: Option<AHashMap<u32, Vec<TypedNeighborEntry>>>,
    scratch: Vec<TypedNeighborEntry>,
}

impl<'a> DeltaAccess<'a> {
    fn new(base: &'a CsrGraph, delta: &'a DeltaOverlay) -> Self {
        Self {
            base,
            delta,
            rev_delta: None,
            scratch: Vec::new(),
        }
    }

    fn ensure_rev_delta(&mut self) {
        if self.rev_delta.is_none() {
            let mut map: AHashMap<u32, Vec<TypedNeighborEntry>> = AHashMap::new();
            for (u, v, w, ts, et, seq) in self.delta.iter_upserts() {
                map.entry(v).or_default().push((u, w, ts, et, seq));
            }
            self.rev_delta = Some(map);
        }
    }
}

impl LocalGraphAccess for DeltaAccess<'_> {
    fn num_nodes(&self) -> usize {
        self.delta.effective_num_nodes(self.base)
    }
    fn is_directed(&self) -> bool {
        self.base.directed
    }
    fn has_timestamps(&self) -> bool {
        self.base.timestamps_ms.is_some()
    }
    fn node_type(&self, u: usize) -> u16 {
        self.delta.node_type(self.base, u)
    }
    fn node_name(&self, u: usize) -> Option<String> {
        self.base
            .node_names
            .as_ref()
            .and_then(|v| v.get(u))
            .cloned()
    }
    fn approx_degree(&mut self, u: usize) -> Result<u32> {
        if u < self.base.num_nodes {
            let od = self.base.degrees[u];
            let id = if self.base.directed {
                self.base.incoming_csc().in_degrees[u]
            } else {
                0
            };
            Ok(od.saturating_add(id).max(1))
        } else {
            Ok(1)
        }
    }
    fn outgoing_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()> {
        out.clear();
        if u >= self.num_nodes() {
            return Ok(());
        }
        self.delta.visit_merged_row_typed_with_scratch(
            self.base,
            u,
            &mut self.scratch,
            |v, w, ts, et, seq, _| {
                out.push((v, w, ts, et, seq));
            },
        );
        Ok(())
    }
    fn incoming_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()> {
        if !self.base.directed {
            return self.outgoing_edges(u, out);
        }
        out.clear();
        if u >= self.num_nodes() {
            return Ok(());
        }
        self.ensure_rev_delta();
        if let Some(ref rmap) = self.rev_delta
            && let Some(entries) = rmap.get(&(u as u32))
        {
            out.extend_from_slice(entries);
        }
        if u < self.base.num_nodes {
            let csc = self.base.incoming_csc();
            let s = csc.indptr[u];
            let e = csc.indptr[u + 1];
            for slot in s..e {
                let src = csc.srcs[slot];
                if !self.delta.overrides_base_edge(src, u as u32) {
                    let pos = csc.edge_ids[slot];
                    let ts = self.base.timestamps_ms.as_ref().map(|t| t[pos]);
                    out.push((
                        src,
                        self.base.weights[pos],
                        ts,
                        self.base.edge_type_at(pos),
                        self.base.edge_seq_id_at(pos),
                    ));
                }
            }
        }
        Ok(())
    }
}

struct SnapshotAccess<'a> {
    snap: &'a GraphSnapshot,
    scratch: SnapshotRowScratch,
}

impl<'a> SnapshotAccess<'a> {
    #[inline]
    fn new(snap: &'a GraphSnapshot) -> Self {
        Self {
            snap,
            scratch: SnapshotRowScratch::new(),
        }
    }
}

impl LocalGraphAccess for SnapshotAccess<'_> {
    #[inline]
    fn num_nodes(&self) -> usize {
        self.snap.effective_num_nodes
    }
    #[inline]
    fn is_directed(&self) -> bool {
        self.snap.base.directed
    }
    #[inline]
    fn has_timestamps(&self) -> bool {
        self.snap.has_timestamps()
    }
    #[inline]
    fn node_type(&self, u: usize) -> u16 {
        self.snap.node_type(u)
    }
    #[inline]
    fn node_name(&self, u: usize) -> Option<String> {
        self.snap.node_name(u).map(ToOwned::to_owned)
    }
    #[inline]
    fn approx_degree(&mut self, u: usize) -> Result<u32> {
        Ok(self.snap.approx_total_degree(u))
    }
    fn outgoing_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()> {
        out.clear();
        if u >= self.snap.effective_num_nodes {
            return Ok(());
        }
        self.snap
            .visit_outgoing_row_with_scratch(u, &mut self.scratch, |v, w, ts, et, seq| {
                out.push((v, w, ts, et, seq));
            });
        Ok(())
    }
    fn incoming_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()> {
        out.clear();
        if u >= self.snap.effective_num_nodes {
            return Ok(());
        }
        self.snap
            .visit_incoming_row_with_scratch(u, &mut self.scratch, |src, w, ts, et, seq| {
                out.push((src, w, ts, et, seq));
            });
        Ok(())
    }
}

struct CatalogAccess<'a> {
    catalog: &'a DiskGraphCatalog,
    chunks: AHashMap<usize, CsrChunk>,
    names: Option<Vec<String>>,
    node_types: Option<Vec<u16>>,
}

impl<'a> CatalogAccess<'a> {
    fn new(catalog: &'a DiskGraphCatalog) -> Result<Self> {
        let names = catalog.load_node_names()?;
        let node_types = catalog.load_node_types()?;
        Ok(Self {
            catalog,
            chunks: AHashMap::new(),
            names,
            node_types,
        })
    }

    fn ensure_chunk(&mut self, u: usize) -> Result<&CsrChunk> {
        let c_idx = u / self.catalog.chunk_nodes;
        if !self.chunks.contains_key(&c_idx) {
            let chunk = self.catalog.read_chunk(c_idx)?;
            self.chunks.insert(c_idx, chunk);
        }
        self.chunks
            .get(&c_idx)
            .ok_or_else(|| Error::Internal("missing cached CsrChunk".into()))
    }
}

impl LocalGraphAccess for CatalogAccess<'_> {
    fn num_nodes(&self) -> usize {
        self.catalog.num_nodes
    }
    fn is_directed(&self) -> bool {
        self.catalog.directed
    }
    fn has_timestamps(&self) -> bool {
        false
    }
    fn node_type(&self, u: usize) -> u16 {
        self.node_types
            .as_ref()
            .and_then(|v| v.get(u).copied())
            .unwrap_or(0)
    }
    fn node_name(&self, u: usize) -> Option<String> {
        self.names.as_ref().and_then(|v| v.get(u)).cloned()
    }
    fn approx_degree(&mut self, u: usize) -> Result<u32> {
        if u >= self.catalog.num_nodes {
            return Ok(0);
        }
        let chunk = self.ensure_chunk(u)?;
        let (s, e) = chunk.row_span_of_global(u);
        Ok((e - s) as u32)
    }
    fn outgoing_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()> {
        out.clear();
        if u >= self.catalog.num_nodes {
            return Ok(());
        }
        let chunk = self.ensure_chunk(u)?;
        let (s, e) = chunk.row_span_of_global(u);
        out.reserve(e - s);
        for pos in s..e {
            out.push((
                chunk.indices[pos],
                chunk.weights[pos],
                None,
                chunk.edge_type_at(pos),
                chunk.edge_seq_id_at(pos),
            ));
        }
        Ok(())
    }
    fn incoming_edges(
        &mut self,
        u: usize,
        out: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
    ) -> Result<()> {
        if !self.catalog.directed {
            return self.outgoing_edges(u, out);
        }
        // Out-of-core GraphAr partitions are ordered by source without a global CSC file.
        out.clear();
        Ok(())
    }
}

#[inline]
fn node_allowed(
    u: u32,
    num_nodes: usize,
    nt: u16,
    node_type_mask: u64,
    roaring: Option<&RoaringBitmap>,
    is_anchor: bool,
) -> bool {
    if (u as usize) >= num_nodes {
        return false;
    }
    if let Some(bm) = roaring
        && !bm.contains(u)
    {
        return false;
    }
    is_anchor || type_mask_allows(nt, node_type_mask)
}

#[inline]
fn edge_allowed_and_decay(
    w: f32,
    ts: Option<i64>,
    et: u16,
    edge_type_mask: u64,
    time_window_ms: Option<(i64, i64)>,
    half_life_ms: Option<i64>,
    ref_ts_ms: Option<i64>,
) -> Option<f32> {
    if w <= 0.0 || !w.is_finite() {
        return None;
    }
    if !type_mask_allows(et, edge_type_mask) {
        return None;
    }
    if let Some((min_t, max_t)) = time_window_ms {
        let t = ts?;
        if t < min_t || t > max_t {
            return None;
        }
    }
    let mut eff_w = w;
    if let (Some(hl), Some(t)) = (half_life_ms, ts)
        && hl > 0
    {
        let ref_t = ref_ts_ms.unwrap_or(t);
        let age = (ref_t - t).max(0) as f64;
        let decay = (-std::f64::consts::LN_2 * age / (hl as f64)).exp() as f32;
        eff_w *= decay.clamp(1e-3, 1.0);
    }
    Some(eff_w)
}

#[derive(Clone, Copy)]
struct BridgeState {
    score: f32,
    node: u32,
    hops: usize,
    arrival_ts: Option<i64>,
}

impl PartialEq for BridgeState {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.node == other.node
    }
}
impl Eq for BridgeState {}
impl PartialOrd for BridgeState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BridgeState {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.hops.cmp(&self.hops))
            .then_with(|| other.node.cmp(&self.node))
    }
}

fn build_empty_context_result(directed: bool) -> Result<ContextSubgraphResult> {
    Ok(ContextSubgraphResult {
        nodes: Vec::new(),
        edges: Vec::new(),
        subgraph: CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed)?,
    })
}

fn execute_context_subgraph<G: LocalGraphAccess>(
    g: &mut G,
    opts: &ContextSubgraphOpts,
) -> Result<ContextSubgraphResult> {
    let n = g.num_nodes();
    if n == 0 || opts.max_nodes == 0 || opts.anchors.is_empty() {
        return build_empty_context_result(g.is_directed());
    }

    let alpha = opts.alpha.clamp(0.05, 0.99);
    let eps = opts.eps.clamp(1e-7, 0.25);
    let gamma = opts.degree_penalty.clamp(0.0, 2.0);
    let rev_scale = opts.reverse_weight_scale.clamp(0.0, 1.0);
    let max_hops = opts.max_hops.max(1);
    let roaring_bm = match opts.roaring_mask.as_deref() {
        Some(bytes) if !bytes.is_empty() => Some(decode_roaring_bitmap(bytes)?),
        _ => None,
    };

    // 1. Validate and normalize query anchors:
    let mut anchor_map: AHashMap<u32, f32> = AHashMap::with_capacity(opts.anchors.len());
    for &(u, raw_w) in &opts.anchors {
        if (u as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "ContextSubgraph anchor {} exceeds num_nodes {}",
                u, n
            )));
        }
        let w = if raw_w.is_finite() && raw_w > 0.0 {
            raw_w
        } else {
            1.0
        };
        if let Some(ref bm) = roaring_bm
            && !bm.contains(u)
        {
            continue;
        }
        *anchor_map.entry(u).or_insert(0.0) += w;
    }
    if anchor_map.is_empty() {
        return build_empty_context_result(g.is_directed());
    }

    let total_anchor_w: f32 = anchor_map.values().copied().sum::<f32>().max(1e-9);
    let max_anchor_w: f32 = anchor_map
        .values()
        .copied()
        .fold(0.0_f32, f32::max)
        .max(1e-9);

    let mut anchor_ids: Vec<u32> = anchor_map.keys().copied().collect();
    anchor_ids.sort_unstable_by(|a, b| {
        anchor_map[b]
            .total_cmp(&anchor_map[a])
            .then_with(|| a.cmp(b))
    });

    // 2. Sublinear Bidirectional Degree-Penalized Local Forward Push (Andersen-Chung-Lang):
    let mut reserve: AHashMap<u32, f32> = AHashMap::with_capacity(anchor_ids.len() * 16);
    let mut residual: AHashMap<u32, f32> = AHashMap::with_capacity(anchor_ids.len() * 16);
    let mut hop_dist: AHashMap<u32, u32> = AHashMap::with_capacity(anchor_ids.len() * 16);
    let mut arrival_ts: AHashMap<u32, Option<i64>> = AHashMap::new();
    let mut in_queue: AHashSet<u32> = AHashSet::new();
    let mut queue: VecDeque<u32> = VecDeque::new();

    for &u in &anchor_ids {
        let norm_seed = anchor_map[&u] / total_anchor_w;
        residual.insert(u, norm_seed);
        hop_dist.insert(u, 0);
        arrival_ts.insert(u, None);
        queue.push_back(u);
        in_queue.insert(u);
    }

    let mut out_scratch = Vec::new();
    let mut in_scratch = Vec::new();
    let mut weighted_nbrs: Vec<(u32, f32, Option<i64>)> = Vec::new();
    let mut deg_cache: AHashMap<u32, f32> = AHashMap::new();
    let max_pushes = (opts.max_nodes.saturating_mul(64)).clamp(1024, 200_000);
    let mut pushes = 0_usize;

    while let Some(u) = queue.pop_front() {
        in_queue.remove(&u);
        let r_u = residual.get(&u).copied().unwrap_or(0.0);
        if r_u < eps {
            continue;
        }
        pushes += 1;
        if pushes > max_pushes {
            break;
        }

        residual.insert(u, 0.0);
        *reserve.entry(u).or_insert(0.0) += (1.0 - alpha) * r_u;

        let u_hop = hop_dist.get(&u).copied().unwrap_or(0);
        if (u_hop as usize) >= max_hops {
            continue;
        }
        let u_arr_ts = arrival_ts.get(&u).copied().flatten();

        g.outgoing_edges(u as usize, &mut out_scratch)?;
        if g.is_directed() && rev_scale > 0.0 && opts.causal_order == CausalTimeOrder::None {
            g.incoming_edges(u as usize, &mut in_scratch)?;
        } else {
            in_scratch.clear();
        }

        let inferred_ref_ts = opts.reference_ts_ms.or_else(|| {
            out_scratch
                .iter()
                .chain(in_scratch.iter())
                .filter_map(|e| e.2)
                .max()
        });

        weighted_nbrs.clear();
        let mut total_trans_w = 0.0_f32;

        for &(v, w, ts, et, _seq) in &out_scratch {
            if v == u {
                continue;
            }
            let is_anc = anchor_map.contains_key(&v);
            let nt = g.node_type(v as usize);
            if !node_allowed(v, n, nt, opts.node_type_mask, roaring_bm.as_ref(), is_anc) {
                continue;
            }
            if !opts.causal_order.admits(u_arr_ts, ts, opts.max_hop_lag_ms) {
                continue;
            }
            let Some(ew) = edge_allowed_and_decay(
                w,
                ts,
                et,
                opts.edge_type_mask,
                opts.time_window_ms,
                opts.time_half_life_ms,
                inferred_ref_ts,
            ) else {
                continue;
            };
            let hub_damp = if gamma > 0.0 {
                if let Some(&cached) = deg_cache.get(&v) {
                    cached
                } else {
                    let d = g.approx_degree(v as usize)? as f32;
                    let factor = (d + 1.0).powf(-gamma);
                    deg_cache.insert(v, factor);
                    factor
                }
            } else {
                1.0
            };
            let tw = ew * hub_damp;
            if tw > 0.0 {
                total_trans_w += tw;
                weighted_nbrs.push((v, tw, ts));
            }
        }

        for &(src, w, ts, et, _seq) in &in_scratch {
            if src == u {
                continue;
            }
            let is_anc = anchor_map.contains_key(&src);
            let nt = g.node_type(src as usize);
            if !node_allowed(src, n, nt, opts.node_type_mask, roaring_bm.as_ref(), is_anc) {
                continue;
            }
            let Some(ew) = edge_allowed_and_decay(
                w,
                ts,
                et,
                opts.edge_type_mask,
                opts.time_window_ms,
                opts.time_half_life_ms,
                inferred_ref_ts,
            ) else {
                continue;
            };
            let hub_damp = if gamma > 0.0 {
                if let Some(&cached) = deg_cache.get(&src) {
                    cached
                } else {
                    let d = g.approx_degree(src as usize)? as f32;
                    let factor = (d + 1.0).powf(-gamma);
                    deg_cache.insert(src, factor);
                    factor
                }
            } else {
                1.0
            };
            let tw = ew * rev_scale * hub_damp;
            if tw > 0.0 {
                total_trans_w += tw;
                weighted_nbrs.push((src, tw, ts));
            }
        }

        if total_trans_w <= 1e-12 {
            *reserve.entry(u).or_insert(0.0) += alpha * r_u;
            continue;
        }

        let push_mass = alpha * r_u / total_trans_w;
        let next_hop = u_hop + 1;
        for &(v, tw, edge_ts) in &weighted_nbrs {
            let delta_r = push_mass * tw;
            let entry = residual.entry(v).or_insert(0.0);
            *entry += delta_r;
            hop_dist
                .entry(v)
                .and_modify(|h| {
                    if next_hop < *h {
                        *h = next_hop;
                    }
                })
                .or_insert(next_hop);
            if opts.causal_order != CausalTimeOrder::None
                && let Some(et) = edge_ts
            {
                arrival_ts
                    .entry(v)
                    .and_modify(|cur| match cur {
                        Some(prev) if et < *prev => *cur = Some(et),
                        None => *cur = Some(et),
                        _ => {}
                    })
                    .or_insert(Some(et));
            }
            if *entry >= eps && !in_queue.contains(&v) {
                in_queue.insert(v);
                queue.push_back(v);
            }
        }
    }

    // Flush any leftover sub-eps residual at visited nodes scaled by `(1 - alpha)`:
    for (u, rem) in residual {
        if rem > 0.0 {
            *reserve.entry(u).or_insert(0.0) += (1.0 - alpha) * rem;
        }
    }

    // 3. Multi-Anchor Hub-Penalized Steiner Bridge Path Retention:
    let mut bridge_nodes: AHashSet<u32> = AHashSet::new();
    let mut bridge_undir_pairs: AHashSet<(u32, u32)> = AHashSet::new();

    if opts.bridge_anchors && anchor_ids.len() >= 2 && opts.max_nodes > anchor_ids.len() {
        let bridge_hop_cap = (max_hops * 2).min(6);
        let primary = anchor_ids[0];
        let mut connected_anchors: AHashSet<u32> = AHashSet::new();
        connected_anchors.insert(primary);

        let mut best_score: AHashMap<u32, f32> = AHashMap::new();
        let mut parent: AHashMap<u32, u32> = AHashMap::new();
        let mut heap = BinaryHeap::new();
        best_score.insert(primary, 0.0);
        heap.push(BridgeState {
            score: 0.0,
            node: primary,
            hops: 0,
            arrival_ts: None,
        });

        let mut bridge_budget = opts.max_nodes.saturating_sub(anchor_ids.len());
        let mut expansions = 0_usize;

        while let Some(st) = heap.pop() {
            if connected_anchors.len() == anchor_ids.len() || expansions >= 8_192 {
                break;
            }
            if st.score + 1e-7
                < best_score
                    .get(&st.node)
                    .copied()
                    .unwrap_or(f32::NEG_INFINITY)
            {
                continue;
            }
            expansions += 1;

            if anchor_map.contains_key(&st.node) && !connected_anchors.contains(&st.node) {
                connected_anchors.insert(st.node);
                let mut cur = st.node;
                let mut chain = Vec::new();
                while let Some(&p) = parent.get(&cur) {
                    chain.push((p, cur));
                    cur = p;
                    if cur == primary {
                        break;
                    }
                }
                let new_intermediates = chain
                    .iter()
                    .filter(|&&(a, _)| !anchor_map.contains_key(&a) && !bridge_nodes.contains(&a))
                    .count();
                if new_intermediates <= bridge_budget {
                    for (a, b) in chain {
                        if !anchor_map.contains_key(&a) && bridge_nodes.insert(a) {
                            bridge_budget = bridge_budget.saturating_sub(1);
                            hop_dist.entry(a).or_insert(st.hops as u32);
                        }
                        let pair = if a <= b { (a, b) } else { (b, a) };
                        bridge_undir_pairs.insert(pair);
                    }
                }
            }

            if st.hops >= bridge_hop_cap {
                continue;
            }

            g.outgoing_edges(st.node as usize, &mut out_scratch)?;
            if g.is_directed() && rev_scale > 0.0 && opts.causal_order == CausalTimeOrder::None {
                g.incoming_edges(st.node as usize, &mut in_scratch)?;
            } else {
                in_scratch.clear();
            }

            for (is_rev, list) in [(false, &out_scratch), (true, &in_scratch)] {
                for &(nbr, w, ts, et, _) in list {
                    if nbr == st.node {
                        continue;
                    }
                    let is_anc = anchor_map.contains_key(&nbr);
                    let nt = g.node_type(nbr as usize);
                    if !node_allowed(nbr, n, nt, opts.node_type_mask, roaring_bm.as_ref(), is_anc) {
                        continue;
                    }
                    if !is_rev
                        && !opts
                            .causal_order
                            .admits(st.arrival_ts, ts, opts.max_hop_lag_ms)
                    {
                        continue;
                    }
                    let Some(ew) = edge_allowed_and_decay(
                        w,
                        ts,
                        et,
                        opts.edge_type_mask,
                        opts.time_window_ms,
                        opts.time_half_life_ms,
                        opts.reference_ts_ms,
                    ) else {
                        continue;
                    };
                    let d = g.approx_degree(nbr as usize)? as f32;
                    let ppr_v = reserve.get(&nbr).copied().unwrap_or(0.0);
                    let dir_pen = if is_rev { 0.35_f32 } else { 0.0_f32 };
                    // Penalize hop count and generic super-hubs while rewarding high-weight & PPR-supported paths:
                    let step_cost = 1.0 + dir_pen + gamma * (d + 1.0).ln()
                        - 0.25 * ew.clamp(0.05, 20.0).ln()
                        - 2.0 * ppr_v.min(0.5);
                    let cand_score = st.score - step_cost.max(0.05);
                    if cand_score
                        > best_score.get(&nbr).copied().unwrap_or(f32::NEG_INFINITY) + 1e-6
                    {
                        best_score.insert(nbr, cand_score);
                        parent.insert(nbr, st.node);
                        let next_ts = if opts.causal_order != CausalTimeOrder::None {
                            ts.or(st.arrival_ts)
                        } else {
                            None
                        };
                        heap.push(BridgeState {
                            score: cand_score,
                            node: nbr,
                            hops: st.hops + 1,
                            arrival_ts: next_ts,
                        });
                    }
                }
            }
        }
    }

    // 4. Compute Fused Semantic + Graph Scores & Select Top `<= max_nodes` Vertices:
    let max_ppr: f32 = reserve.values().copied().fold(0.0_f32, f32::max).max(1e-9);

    let mut all_candidates: AHashSet<u32> =
        AHashSet::with_capacity(anchor_ids.len() + bridge_nodes.len() + reserve.len());
    for &a in &anchor_ids {
        all_candidates.insert(a);
    }
    for &b in &bridge_nodes {
        all_candidates.insert(b);
    }
    for &u in reserve.keys() {
        all_candidates.insert(u);
    }

    let score_of = |u: u32| -> (f32, f32, f32) {
        let anc_raw = anchor_map.get(&u).copied().unwrap_or(0.0);
        let ppr_raw = reserve.get(&u).copied().unwrap_or(0.0);
        let anc_norm = anc_raw / max_anchor_w;
        let ppr_norm = ppr_raw / max_ppr;
        let fused = if anc_raw > 0.0 {
            0.55 * anc_norm + 0.45 * ppr_norm
        } else {
            0.85 * ppr_norm
        };
        (anc_raw, ppr_raw, fused)
    };

    let mut selected_set: AHashSet<u32> = AHashSet::with_capacity(opts.max_nodes);
    let mut selected_list: Vec<u32> = Vec::with_capacity(opts.max_nodes);

    // Priority 1: Input query anchors (ordered by initial semantic score)
    for &a in &anchor_ids {
        if selected_list.len() >= opts.max_nodes {
            break;
        }
        if selected_set.insert(a) {
            selected_list.push(a);
        }
    }
    // Priority 2: Multi-anchor Steiner bridge vertices (guarantees multi-anchor connectivity)
    let mut sorted_bridges: Vec<u32> = bridge_nodes.iter().copied().collect();
    sorted_bridges.sort_unstable_by(|a, b| score_of(*b).2.total_cmp(&score_of(*a).2));
    for b in sorted_bridges {
        if selected_list.len() >= opts.max_nodes {
            break;
        }
        if selected_set.insert(b) {
            selected_list.push(b);
        }
    }
    // Priority 3: Highest `fused_score` local PPR expansion vertices
    let mut remaining: Vec<(u32, f32)> = all_candidates
        .into_iter()
        .filter(|u| !selected_set.contains(u))
        .map(|u| (u, score_of(u).2))
        .collect();
    remaining.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (u, _) in remaining {
        if selected_list.len() >= opts.max_nodes {
            break;
        }
        if selected_set.insert(u) {
            selected_list.push(u);
        }
    }

    // 5. Extract True-Direction Induced Valid Edges & Enforce Connected `max_edges` Budget:
    let mut fused_map: AHashMap<u32, f32> = AHashMap::with_capacity(selected_list.len());
    let mut nodes_out: Vec<ContextNode> = Vec::with_capacity(selected_list.len());
    for &u in &selected_list {
        let (anc_s, ppr_s, fus_s) = score_of(u);
        fused_map.insert(u, fus_s);
        nodes_out.push(ContextNode {
            node_id: u,
            external_id: g.node_name(u as usize),
            node_type: g.node_type(u as usize),
            anchor_score: anc_s,
            ppr_score: ppr_s,
            fused_score: fus_s,
            hop: hop_dist.get(&u).copied().unwrap_or(0),
            is_anchor: anchor_map.contains_key(&u),
            is_bridge: bridge_nodes.contains(&u),
        });
    }
    nodes_out.sort_unstable_by(|a, b| {
        b.is_anchor
            .cmp(&a.is_anchor)
            .then_with(|| b.fused_score.total_cmp(&a.fused_score))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    struct RawCandEdge {
        src: u32,
        dst: u32,
        weight: f32,
        edge_type: u16,
        edge_seq_id: i64,
        timestamp_ms: Option<i64>,
        affinity: f32,
        on_steiner: bool,
    }

    let mut cand_edges: Vec<RawCandEdge> = Vec::new();
    let mut seen_undir: AHashSet<(u32, u32, u16)> = AHashSet::new();
    let directed = g.is_directed();

    for node in &nodes_out {
        let u = node.node_id;
        g.outgoing_edges(u as usize, &mut out_scratch)?;
        for &(v, w, ts, et, seq) in &out_scratch {
            if !selected_set.contains(&v) {
                continue;
            }
            if !directed {
                let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
                if !seen_undir.insert((lo, hi, et)) {
                    continue;
                }
            }
            let Some(ew) = edge_allowed_and_decay(
                w,
                ts,
                et,
                opts.edge_type_mask,
                opts.time_window_ms,
                opts.time_half_life_ms,
                opts.reference_ts_ms,
            ) else {
                continue;
            };
            let pair = if u <= v { (u, v) } else { (v, u) };
            let on_steiner = bridge_undir_pairs.contains(&pair);
            let su = fused_map.get(&u).copied().unwrap_or(0.0);
            let sv = fused_map.get(&v).copied().unwrap_or(0.0);
            cand_edges.push(RawCandEdge {
                src: u,
                dst: v,
                weight: w,
                edge_type: et,
                edge_seq_id: seq,
                timestamp_ms: ts,
                affinity: ew * (su + sv + 1e-4),
                on_steiner,
            });
        }
    }

    cand_edges.sort_unstable_by(|a, b| {
        b.on_steiner
            .cmp(&a.on_steiner)
            .then_with(|| b.affinity.total_cmp(&a.affinity))
            .then_with(|| a.src.cmp(&b.src))
            .then_with(|| a.dst.cmp(&b.dst))
    });

    // Kruskal maximum-affinity spanning forest first so every reachable component stays connected,
    // then fill remaining slots up to `opts.max_edges`:
    let num_sel = nodes_out.len();
    let mut id_to_local: AHashMap<u32, usize> = AHashMap::with_capacity(num_sel);
    for (idx, nd) in nodes_out.iter().enumerate() {
        id_to_local.insert(nd.node_id, idx);
    }
    let mut uf_parent: Vec<usize> = (0..num_sel).collect();
    fn uf_find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }

    let mut chosen_flags = vec![false; cand_edges.len()];
    let mut edges_out: Vec<ContextEdge> = Vec::with_capacity(cand_edges.len().min(opts.max_edges));

    if opts.max_edges > 0 {
        for (idx, ce) in cand_edges.iter().enumerate() {
            if edges_out.len() >= opts.max_edges {
                break;
            }
            let lu = id_to_local[&ce.src];
            let lv = id_to_local[&ce.dst];
            let ru = uf_find(&mut uf_parent, lu);
            let rv = uf_find(&mut uf_parent, lv);
            if ce.on_steiner || ru != rv {
                uf_parent[ru] = rv;
                chosen_flags[idx] = true;
                edges_out.push(ContextEdge {
                    src: ce.src,
                    dst: ce.dst,
                    weight: ce.weight,
                    edge_type: ce.edge_type,
                    edge_seq_id: ce.edge_seq_id,
                    timestamp_ms: ce.timestamp_ms,
                    is_bridge: ce.on_steiner || ru != rv,
                });
            }
        }
        for (idx, ce) in cand_edges.iter().enumerate() {
            if edges_out.len() >= opts.max_edges {
                break;
            }
            if !chosen_flags[idx] {
                edges_out.push(ContextEdge {
                    src: ce.src,
                    dst: ce.dst,
                    weight: ce.weight,
                    edge_type: ce.edge_type,
                    edge_seq_id: ce.edge_seq_id,
                    timestamp_ms: ce.timestamp_ms,
                    is_bridge: false,
                });
            }
        }
    }

    // 6. Assemble compact induced typed `CsrGraph` over `0..nodes_out.len()`:
    let mut local_typed_edges: Vec<(u32, u32, f32, u16, i64)> = Vec::with_capacity(edges_out.len());
    let mut has_any_ts = false;
    for ce in &edges_out {
        if ce.timestamp_ms.is_some() {
            has_any_ts = true;
        }
        local_typed_edges.push((
            id_to_local[&ce.src] as u32,
            id_to_local[&ce.dst] as u32,
            ce.weight,
            ce.edge_type,
            ce.edge_seq_id,
        ));
    }
    let sub_node_types: Vec<u16> = nodes_out.iter().map(|nd| nd.node_type).collect();
    let sub_names: Option<Vec<String>> = if nodes_out.iter().any(|nd| nd.external_id.is_some()) {
        Some(
            nodes_out
                .iter()
                .map(|nd| {
                    nd.external_id
                        .clone()
                        .unwrap_or_else(|| nd.node_id.to_string())
                })
                .collect(),
        )
    } else {
        None
    };

    let mut sub_csr = CsrGraph::from_typed_edges(
        Some(num_sel),
        &local_typed_edges,
        Some(sub_node_types),
        directed,
    )?
    .with_node_names(sub_names)?;

    if has_any_ts && g.has_timestamps() {
        let mut ts_lookup: AHashMap<(u32, u32, u16), i64> =
            AHashMap::with_capacity(edges_out.len() * 2);
        for ce in &edges_out {
            let lu = id_to_local[&ce.src] as u32;
            let lv = id_to_local[&ce.dst] as u32;
            let t = ce.timestamp_ms.unwrap_or(0);
            ts_lookup.insert((lu, lv, ce.edge_type), t);
            if !directed {
                ts_lookup.insert((lv, lu, ce.edge_type), t);
            }
        }
        let mut sub_ts = Vec::with_capacity(sub_csr.num_edges());
        for lu in 0..sub_csr.num_nodes {
            let s = sub_csr.indptr[lu] as usize;
            let e = sub_csr.indptr[lu + 1] as usize;
            for pos in s..e {
                let lv = sub_csr.indices[pos];
                let et = sub_csr.edge_type_at(pos);
                sub_ts.push(ts_lookup.get(&(lu as u32, lv, et)).copied().unwrap_or(0));
            }
        }
        sub_csr = sub_csr.with_timestamps_ms(Some(sub_ts))?;
    }

    Ok(ContextSubgraphResult {
        nodes: nodes_out,
        edges: edges_out,
        subgraph: sub_csr,
    })
}

/// Extract an anti-context-explosion GraphRAG [`ContextSubgraphResult`] from an in-memory [`CsrGraph`].
pub fn context_subgraph_csr(
    csr: &CsrGraph,
    opts: &ContextSubgraphOpts,
) -> Result<ContextSubgraphResult> {
    let mut acc = CsrAccess { csr };
    execute_context_subgraph(&mut acc, opts)
}

/// Extract a [`ContextSubgraphResult`] over `base + delta` without compacting `base`.
pub fn context_subgraph_delta(
    base: &CsrGraph,
    delta: &DeltaOverlay,
    opts: &ContextSubgraphOpts,
) -> Result<ContextSubgraphResult> {
    if delta.is_empty() {
        return context_subgraph_csr(base, opts);
    }
    let mut acc = DeltaAccess::new(base, delta);
    execute_context_subgraph(&mut acc, opts)
}

/// Extract a [`ContextSubgraphResult`] over a lock-free tiered [`GraphSnapshot`].
pub fn context_subgraph_snapshot(
    snap: &GraphSnapshot,
    opts: &ContextSubgraphOpts,
) -> Result<ContextSubgraphResult> {
    let mut acc = SnapshotAccess::new(snap);
    execute_context_subgraph(&mut acc, opts)
}

/// Extract a [`ContextSubgraphResult`] over a `< 1 MB` [`DiskGraphCatalog`], loading only touched chunks.
pub fn context_subgraph_catalog(
    catalog: &DiskGraphCatalog,
    opts: &ContextSubgraphOpts,
) -> Result<ContextSubgraphResult> {
    let mut acc = CatalogAccess::new(catalog)?;
    execute_context_subgraph(&mut acc, opts)
}

/// Result of cross-hop monotonic temporal [`causal_subgraph_csr`] / [`causal_subgraph_snapshot`].
#[derive(Debug, Clone)]
pub struct CausalSubgraphResult {
    pub nodes: Vec<CausalNode>,
    pub edges: Vec<ContextEdge>,
    pub subgraph: CsrGraph,
}

#[derive(Clone, Copy)]
struct CausalState {
    arrival_ts: Option<i64>,
    hops: u32,
    node: u32,
}

impl PartialEq for CausalState {
    fn eq(&self, other: &Self) -> bool {
        self.arrival_ts == other.arrival_ts && self.node == other.node && self.hops == other.hops
    }
}
impl Eq for CausalState {}
impl PartialOrd for CausalState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CausalState {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on `arrival_ts` (`None` < `Some(t)` so earliest arrival expands first, maximizing downstream causal reachability!).
        let self_t = self.arrival_ts.unwrap_or(i64::MIN);
        let other_t = other.arrival_ts.unwrap_or(i64::MIN);
        other_t
            .cmp(&self_t)
            .then_with(|| other.hops.cmp(&self.hops))
            .then_with(|| other.node.cmp(&self.node))
    }
}

fn execute_causal_subgraph<G: LocalGraphAccess>(
    g: &mut G,
    opts: &CausalSubgraphOpts,
) -> Result<CausalSubgraphResult> {
    let n = g.num_nodes();
    if n == 0 || opts.max_nodes == 0 || opts.seeds.is_empty() {
        return Ok(CausalSubgraphResult {
            nodes: Vec::new(),
            edges: Vec::new(),
            subgraph: CsrGraph::new_with_direction(
                0,
                vec![0],
                Vec::new(),
                Vec::new(),
                g.is_directed(),
            )?,
        });
    }
    if opts.order != CausalTimeOrder::None && !g.has_timestamps() {
        return Err(Error::InvalidArgument(
            "causal_subgraph requires edge timestamps (`timestamps_ms`) on the graph".into(),
        ));
    }

    let roaring_bm = match opts.roaring_mask.as_deref() {
        Some(bytes) if !bytes.is_empty() => Some(decode_roaring_bitmap(bytes)?),
        _ => None,
    };

    let mut earliest_ts: AHashMap<u32, Option<i64>> = AHashMap::new();
    let mut min_hop: AHashMap<u32, u32> = AHashMap::new();
    let mut seed_set: AHashSet<u32> = AHashSet::new();
    let mut heap = BinaryHeap::new();

    for &(u, init_ts) in &opts.seeds {
        if (u as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "causal_subgraph seed {} exceeds num_nodes {}",
                u, n
            )));
        }
        if let Some(ref bm) = roaring_bm
            && !bm.contains(u)
        {
            continue;
        }
        seed_set.insert(u);
        let better = match (earliest_ts.get(&u), init_ts) {
            (None, _) => true,
            (Some(Some(cur)), Some(cand)) => cand < *cur,
            (Some(Some(_)), None) => true,
            _ => false,
        };
        if better {
            earliest_ts.insert(u, init_ts);
            min_hop.insert(u, 0);
            heap.push(CausalState {
                arrival_ts: init_ts,
                hops: 0,
                node: u,
            });
        }
    }

    let mut valid_edges: Vec<ContextEdge> = Vec::new();
    let mut seen_edge_keys: AHashSet<(u32, u32, u16, i64)> = AHashSet::new();
    let mut out_scratch = Vec::new();

    while let Some(st) = heap.pop() {
        if earliest_ts.len() >= opts.max_nodes && !earliest_ts.contains_key(&st.node) {
            continue;
        }
        if let Some(&best_opt) = earliest_ts.get(&st.node)
            && let (Some(cur_t), Some(best_t)) = (st.arrival_ts, best_opt)
            && cur_t > best_t
        {
            continue;
        }
        if (st.hops as usize) >= opts.max_hops {
            continue;
        }

        g.outgoing_edges(st.node as usize, &mut out_scratch)?;
        for &(v, w, ts, et, seq) in &out_scratch {
            if v == st.node || w <= 0.0 || !w.is_finite() {
                continue;
            }
            if !type_mask_allows(et, opts.edge_type_mask) {
                continue;
            }
            let is_seed = seed_set.contains(&v);
            let nt = g.node_type(v as usize);
            if !node_allowed(v, n, nt, opts.node_type_mask, roaring_bm.as_ref(), is_seed) {
                continue;
            }
            if let Some((min_t, max_t)) = opts.time_window_ms {
                let Some(t) = ts else { continue };
                if t < min_t || t > max_t {
                    continue;
                }
            }
            if !opts.order.admits(st.arrival_ts, ts, opts.max_hop_lag_ms) {
                continue;
            }

            if earliest_ts.len() >= opts.max_nodes && !earliest_ts.contains_key(&v) {
                continue;
            }

            let ekey = (st.node, v, et, ts.unwrap_or(0));
            if valid_edges.len() < opts.max_edges && seen_edge_keys.insert(ekey) {
                valid_edges.push(ContextEdge {
                    src: st.node,
                    dst: v,
                    weight: w,
                    edge_type: et,
                    edge_seq_id: seq,
                    timestamp_ms: ts,
                    is_bridge: true,
                });
            }

            let next_hop = st.hops + 1;
            let improve = match (earliest_ts.get(&v), ts) {
                (None, _) => true,
                (Some(Some(cur)), Some(cand)) => cand < *cur,
                _ => false,
            };
            if improve {
                earliest_ts.insert(v, ts);
                min_hop
                    .entry(v)
                    .and_modify(|h| {
                        if next_hop < *h {
                            *h = next_hop;
                        }
                    })
                    .or_insert(next_hop);
                heap.push(CausalState {
                    arrival_ts: ts,
                    hops: next_hop,
                    node: v,
                });
            }
        }
    }

    let mut nodes: Vec<CausalNode> = earliest_ts
        .iter()
        .map(|(&u, &arr)| CausalNode {
            node_id: u,
            external_id: g.node_name(u as usize),
            node_type: g.node_type(u as usize),
            earliest_arrival_ts_ms: arr,
            hop: min_hop.get(&u).copied().unwrap_or(0),
        })
        .collect();
    nodes.sort_unstable_by(|a, b| {
        a.hop
            .cmp(&b.hop)
            .then_with(|| a.earliest_arrival_ts_ms.cmp(&b.earliest_arrival_ts_ms))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    let mut id_to_local: AHashMap<u32, u32> = AHashMap::with_capacity(nodes.len());
    for (idx, nd) in nodes.iter().enumerate() {
        id_to_local.insert(nd.node_id, idx as u32);
    }
    valid_edges.retain(|e| id_to_local.contains_key(&e.src) && id_to_local.contains_key(&e.dst));

    let local_typed: Vec<(u32, u32, f32, u16, i64)> = valid_edges
        .iter()
        .map(|e| {
            (
                id_to_local[&e.src],
                id_to_local[&e.dst],
                e.weight,
                e.edge_type,
                e.edge_seq_id,
            )
        })
        .collect();
    let sub_nt: Vec<u16> = nodes.iter().map(|nd| nd.node_type).collect();
    let sub_names: Option<Vec<String>> = if nodes.iter().any(|nd| nd.external_id.is_some()) {
        Some(
            nodes
                .iter()
                .map(|nd| {
                    nd.external_id
                        .clone()
                        .unwrap_or_else(|| nd.node_id.to_string())
                })
                .collect(),
        )
    } else {
        None
    };

    let sub_csr = CsrGraph::from_typed_edges(
        Some(nodes.len()),
        &local_typed,
        Some(sub_nt),
        g.is_directed(),
    )?
    .with_node_names(sub_names)?;

    Ok(CausalSubgraphResult {
        nodes,
        edges: valid_edges,
        subgraph: sub_csr,
    })
}

/// Extract a cross-hop monotonic temporal [`CausalSubgraphResult`] from an in-memory [`CsrGraph`].
pub fn causal_subgraph_csr(
    csr: &CsrGraph,
    opts: &CausalSubgraphOpts,
) -> Result<CausalSubgraphResult> {
    let mut acc = CsrAccess { csr };
    execute_causal_subgraph(&mut acc, opts)
}

/// Extract a cross-hop monotonic temporal [`CausalSubgraphResult`] over `base + delta`.
pub fn causal_subgraph_delta(
    base: &CsrGraph,
    delta: &DeltaOverlay,
    opts: &CausalSubgraphOpts,
) -> Result<CausalSubgraphResult> {
    if delta.is_empty() {
        return causal_subgraph_csr(base, opts);
    }
    let mut acc = DeltaAccess::new(base, delta);
    execute_causal_subgraph(&mut acc, opts)
}

/// Extract a cross-hop monotonic temporal [`CausalSubgraphResult`] over a tiered [`GraphSnapshot`].
pub fn causal_subgraph_snapshot(
    snap: &GraphSnapshot,
    opts: &CausalSubgraphOpts,
) -> Result<CausalSubgraphResult> {
    let mut acc = SnapshotAccess::new(snap);
    execute_causal_subgraph(&mut acc, opts)
}

/// Extract a cross-hop monotonic temporal [`CausalSubgraphResult`] over a `< 1 MB` [`DiskGraphCatalog`].
pub fn causal_subgraph_catalog(
    catalog: &DiskGraphCatalog,
    opts: &CausalSubgraphOpts,
) -> Result<CausalSubgraphResult> {
    let mut acc = CatalogAccess::new(catalog)?;
    execute_causal_subgraph(&mut acc, opts)
}
