//! Options, temporal ordering rules, and result structures for context and causal subgraphs.

use crate::ResultBuffer;
use crate::graph::CsrGraph;
use serde::{Deserialize, Serialize};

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

/// Configuration for [`super::context_subgraph_csr`], [`super::context_subgraph_snapshot`], etc.
#[derive(Debug, Clone)]
pub struct ContextSubgraphOpts {
    /// Cooperatively stop expansion and discard an unfinished result.
    pub cancellation: crate::CancellationToken,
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
            cancellation: Default::default(),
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
#[derive(Debug)]
pub struct ContextSubgraphResult {
    /// Selected vertices ordered by descending `fused_score` (anchors & high-relevance context first).
    pub nodes: ResultBuffer<ContextNode>,
    /// Selected true-direction edges among `nodes` (`len <= opts.max_edges`).
    pub edges: ResultBuffer<ContextEdge>,
    /// Compact induced [`CsrGraph`] over `0..nodes.len()` (preserving `node_names`, `node_types`,
    /// `edge_types`, `edge_seq_ids`, and `timestamps_ms`).
    pub subgraph: CsrGraph,
}

/// Configuration for dedicated cross-hop monotonic temporal [`super::causal_subgraph_csr`] / [`super::causal_subgraph_snapshot`].
#[derive(Debug, Clone)]
pub struct CausalSubgraphOpts {
    /// Cooperatively stop expansion and discard an unfinished result.
    pub cancellation: crate::CancellationToken,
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
            cancellation: Default::default(),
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

pub(super) type TypedNeighborEntry = (u32, f32, Option<i64>, u16, i64);

/// Result of cross-hop monotonic temporal [`super::causal_subgraph_csr`] / [`super::causal_subgraph_snapshot`].
#[derive(Debug)]
pub struct CausalSubgraphResult {
    pub nodes: ResultBuffer<CausalNode>,
    pub edges: ResultBuffer<ContextEdge>,
    pub subgraph: CsrGraph,
}
