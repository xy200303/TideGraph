//! Ranked neighborhoods and time-ordered paths over one graph snapshot.
//! Adjacency is consumed in source order. Retained edges keep their attributes
//! and original direction, including parallel observations.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use ahash::{AHashMap, AHashSet};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

mod access;
mod catalog;
mod expansion;
mod memory;
use crate::ResultBuffer;
use memory::Buffer;
mod selection;
use crate::catalog::DiskGraphCatalog;
use crate::dynamic::DeltaOverlay;
use crate::error::{Error, Result};
use crate::graph::{CsrGraph, type_mask_allows};
use crate::roaring_mask::decode_roaring_bitmap;
use crate::snapshot::GraphSnapshot;
use access::{CsrAccess, DeltaAccess, LocalGraphAccess, SnapshotAccess};
use catalog::CatalogAccess;
use expansion::{Expansion, Neighborhood};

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

#[derive(Clone, Copy)]
struct Degree {
    total: u32,
    damping: f32,
}

impl Degree {
    fn new(total: u32, gamma: f32) -> Self {
        Self {
            total,
            damping: (total as f32 + 1.0).powf(-gamma),
        }
    }
}

enum DegreeState {
    Counting(u32),
    Ready(Degree),
}

struct DegreeCache {
    gamma: f32,
    nodes: AHashMap<u32, DegreeState>,
    pending: Vec<u32>,
}

impl DegreeCache {
    fn new(gamma: f32) -> Self {
        Self {
            gamma,
            nodes: AHashMap::new(),
            pending: Vec::new(),
        }
    }

    fn request(&mut self, id: u32) {
        if self.gamma != 0.0
            && let std::collections::hash_map::Entry::Vacant(slot) = self.nodes.entry(id)
        {
            slot.insert(DegreeState::Counting(0));
            self.pending.push(id);
        }
    }

    fn fill_with(&mut self, mut lookup: impl FnMut(u32) -> Result<u32>) -> Result<()> {
        for id in self.pending.drain(..) {
            let value = Degree::new(lookup(id)?, self.gamma);
            self.nodes.insert(id, DegreeState::Ready(value));
        }
        Ok(())
    }

    fn get(&self, node: u32) -> Result<Degree> {
        if self.gamma == 0.0 {
            return Ok(Degree {
                total: 0,
                damping: 1.0,
            });
        }
        match self.nodes.get(&node) {
            Some(DegreeState::Ready(value)) => Ok(*value),
            _ => Err(Error::Internal("unresolved neighborhood degree".into())),
        }
    }
}

type TypedNeighborEntry = (u32, f32, Option<i64>, u16, i64);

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
    Some(decay(w, ts, half_life_ms, ref_ts_ms))
}

fn decay(w: f32, ts: Option<i64>, half_life_ms: Option<i64>, ref_ts_ms: Option<i64>) -> f32 {
    let mut eff_w = w;
    if let (Some(hl), Some(t)) = (half_life_ms, ts)
        && hl > 0
    {
        let ref_t = ref_ts_ms.unwrap_or(t);
        let age = ref_t.saturating_sub(t).max(0) as f64;
        let decay = (-std::f64::consts::LN_2 * age / (hl as f64)).exp() as f32;
        eff_w *= decay.clamp(1e-3, 1.0);
    }
    eff_w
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

fn compact_subgraph<'a>(
    budget: &std::sync::Arc<crate::ResourceBudget>,
    nodes: impl ExactSizeIterator<Item = (u32, u16, Option<&'a str>)> + Clone,
    edges: &[ContextEdge],
    id_to_local: &AHashMap<u32, usize>,
    directed: bool,
    temporal: bool,
) -> Result<CsrGraph> {
    let labels = if nodes.clone().any(|(_, _, name)| name.is_some()) {
        Some(nodes.clone().try_fold(0usize, |sum, (_, _, name)| {
            sum.checked_add(name.map_or(10, str::len))
                .ok_or_else(memory::overflow)
        })?)
    } else {
        None
    };
    let bytes = memory::compact_bytes(nodes.len(), labels, edges, directed, temporal)?;
    let quota = memory::reserve(budget, bytes)?;
    let node_types = nodes.clone().map(|(_, kind, _)| kind).collect();
    let names = labels.is_some().then(|| {
        nodes
            .clone()
            .map(|(id, _, name)| name.map_or_else(|| id.to_string(), str::to_owned))
            .collect()
    });
    let mut typed = Vec::with_capacity(edges.len());
    let mut timestamps = temporal.then(|| Vec::with_capacity(edges.len()));
    for e in edges {
        let local = |id| {
            id_to_local
                .get(&id)
                .copied()
                .and_then(|i| u32::try_from(i).ok())
                .ok_or_else(|| Error::Internal("missing subgraph endpoint".into()))
        };
        typed.push((
            local(e.src)?,
            local(e.dst)?,
            e.weight,
            e.edge_type,
            e.edge_seq_id,
        ));
        if let Some(ts) = &mut timestamps {
            ts.push(e.timestamp_ms.ok_or_else(|| {
                Error::InvalidArgument("missing timestamp in temporal subgraph".into())
            })?);
        }
    }
    CsrGraph::from_typed_observations(
        Some(nodes.len()),
        &typed,
        Some(node_types),
        directed,
        timestamps.as_deref(),
    )?
    .with_node_names(names)?
    .retain_import_quota(quota)
}

fn build_empty_context_result(directed: bool, temporal: bool) -> Result<ContextSubgraphResult> {
    Ok(ContextSubgraphResult {
        nodes: ResultBuffer::default(),
        edges: ResultBuffer::default(),
        subgraph: CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed)?
            .with_timestamps_ms(temporal.then(Vec::new))?,
    })
}

fn execute_context_subgraph<G: LocalGraphAccess>(
    g: &mut G,
    opts: &ContextSubgraphOpts,
) -> Result<ContextSubgraphResult> {
    let n = g.num_nodes();
    if n == 0 || opts.max_nodes == 0 || opts.anchors.is_empty() {
        return build_empty_context_result(g.is_directed(), g.has_timestamps());
    }

    let alpha = opts.alpha.clamp(0.05, 0.99);
    let eps = opts.eps.clamp(1e-7, 0.25);
    let gamma = opts.degree_penalty.clamp(0.0, 2.0);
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
        return build_empty_context_result(g.is_directed(), g.has_timestamps());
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

    let expansion = Expansion {
        opts,
        anchors: &anchor_map,
        mask: roaring_bm.as_ref(),
    };
    let mut neighborhood = Neighborhood::new();
    let mut degrees = DegreeCache::new(gamma);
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

        neighborhood.prepare(g, &expansion, u, u_arr_ts, &mut degrees)?;
        let next_hop = u_hop + 1;
        let pushed = neighborhood.push(
            g,
            &expansion,
            &degrees,
            alpha * r_u,
            |v, delta_r, edge_ts| {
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
            },
        )?;
        if !pushed {
            *reserve.entry(u).or_insert(0.0) += alpha * r_u;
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
        let bridge_hop_cap = max_hops.min(3) * 2;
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
        let mut chain = Vec::with_capacity(bridge_hop_cap);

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
                chain.clear();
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
                    for &(a, b) in &chain {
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

            neighborhood.prepare(g, &expansion, st.node, st.arrival_ts, &mut degrees)?;
            neighborhood.for_each(g, &expansion, |edge| {
                let nbr = edge.id;
                let ts = edge.ts;
                let is_rev = edge.reverse;
                let ew = edge.weight_at(opts, opts.reference_ts_ms);
                let d = degrees.get(nbr)?.total as f32;
                let ppr_v = reserve.get(&nbr).copied().unwrap_or(0.0);
                let dir_pen = if is_rev { 0.35_f32 } else { 0.0_f32 };
                // Penalize hop count and generic super-hubs while rewarding high-weight & PPR-supported paths:
                let step_cost = 1.0 + dir_pen + gamma * (d + 1.0).ln()
                    - 0.25 * ew.clamp(0.05, 20.0).ln()
                    - 2.0 * ppr_v.min(0.5);
                let cand_score = st.score - step_cost.max(0.05);
                if cand_score > best_score.get(&nbr).copied().unwrap_or(f32::NEG_INFINITY) + 1e-6 {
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
                Ok(())
            })?;
        }
    }
    drop(degrees);
    g.finish_search();

    // 4. Compute Fused Semantic + Graph Scores & Select Top `<= max_nodes` Vertices:
    let max_ppr: f32 = reserve.values().copied().fold(0.0_f32, f32::max).max(1e-9);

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

    // Fill the result by priority. A candidate is considered only in its
    // highest-priority group, so the heap never holds every visited node.
    let cap = opts.max_nodes.min(n);
    let mut selected_list: Vec<_> = anchor_ids.iter().copied().take(cap).collect();
    selected_list.extend(selection::ranked(
        bridge_nodes
            .iter()
            .copied()
            .filter(|u| !anchor_map.contains_key(u)),
        cap - selected_list.len(),
        |u| score_of(u).2,
    ));
    selected_list.extend(selection::ranked(
        reserve
            .keys()
            .copied()
            .filter(|u| !anchor_map.contains_key(u) && !bridge_nodes.contains(u)),
        cap - selected_list.len(),
        |u| score_of(u).2,
    ));

    let labels = selected_list.iter().try_fold(0usize, |sum, &u| {
        sum.checked_add(g.node_name(u as usize).map_or(0, str::len))
            .ok_or_else(memory::overflow)
    })?;
    let mut selected = Buffer::with_capacity(g.budget(), selected_list.len(), labels)?;
    let nodes_out = &mut selected.values;
    for &u in &selected_list {
        let (anc_s, ppr_s, fus_s) = score_of(u);
        nodes_out.push(ContextNode {
            node_id: u,
            external_id: g.node_name(u as usize).map(str::to_owned),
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

    let nodes_out = selected.finish()?;
    let id_to_local: AHashMap<u32, usize> = nodes_out
        .iter()
        .enumerate()
        .map(|(idx, node)| (node.node_id, idx))
        .collect();
    let directed = g.is_directed();
    let edges_out = selection::edges(g, opts, &nodes_out, &id_to_local, &bridge_undir_pairs)?;

    let sub_csr = compact_subgraph(
        g.budget(),
        nodes_out
            .iter()
            .map(|nd| (nd.node_id, nd.node_type, nd.external_id.as_deref())),
        &edges_out,
        &id_to_local,
        directed,
        g.has_timestamps(),
    )?;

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

/// Directed reverse traversal may scan source blocks to locate incoming edges.
/// Decoded blocks share one bounded window with forward traversal.
pub fn context_subgraph_catalog(
    catalog: &DiskGraphCatalog,
    opts: &ContextSubgraphOpts,
) -> Result<ContextSubgraphResult> {
    let mut acc = CatalogAccess::for_context(catalog, opts)?;
    execute_context_subgraph(&mut acc, opts)
}

/// Result of cross-hop monotonic temporal [`causal_subgraph_csr`] / [`causal_subgraph_snapshot`].
#[derive(Debug)]
pub struct CausalSubgraphResult {
    pub nodes: ResultBuffer<CausalNode>,
    pub edges: ResultBuffer<ContextEdge>,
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
            nodes: ResultBuffer::default(),
            edges: ResultBuffer::default(),
            subgraph: CsrGraph::new_with_direction(
                0,
                vec![0],
                Vec::new(),
                Vec::new(),
                g.is_directed(),
            )?
            .with_timestamps_ms(g.has_timestamps().then(Vec::new))?,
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
        if seed_set.len() == opts.max_nodes && !seed_set.contains(&u) {
            return Err(Error::InvalidArgument(
                "causal_subgraph has more distinct seeds than max_nodes".into(),
            ));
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

    let mut valid_edges = Buffer::with_capacity(g.budget(), 0, 0)?;
    let mut emitted = AHashSet::new();
    let mut orientations = AHashSet::new();
    let directed = g.is_directed();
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

        let mut next_pos = 0_usize;
        g.visit_outgoing(st.node as usize, |(v, w, ts, et, seq), nt| {
            let pos = next_pos;
            next_pos += 1;
            if v == st.node || w <= 0.0 || !w.is_finite() {
                return Ok(());
            }
            if !type_mask_allows(et, opts.edge_type_mask) {
                return Ok(());
            }
            let is_seed = seed_set.contains(&v);
            if !node_allowed(v, n, nt, opts.node_type_mask, roaring_bm.as_ref(), is_seed) {
                return Ok(());
            }
            if let Some((min_t, max_t)) = opts.time_window_ms {
                let Some(t) = ts else { return Ok(()) };
                if t < min_t || t > max_t {
                    return Ok(());
                }
            }
            if !opts.order.admits(st.arrival_ts, ts, opts.max_hop_lag_ms) {
                return Ok(());
            }

            if earliest_ts.len() >= opts.max_nodes && !earliest_ts.contains_key(&v) {
                return Ok(());
            }

            // Repeated visits can reach the same source earlier. Keep distinct
            // row positions, and only the first observed orientation of a
            // mirrored edge. A reverse traversal can still improve arrival time.
            let attributes = (w.to_bits(), et, seq, ts);
            if valid_edges.values.len() < opts.max_edges
                && (directed || !orientations.contains(&(v, st.node, attributes)))
                && emitted.insert((st.node, pos))
            {
                if !directed {
                    orientations.insert((st.node, v, attributes));
                }
                valid_edges.push(
                    ContextEdge {
                        src: st.node,
                        dst: v,
                        weight: w,
                        edge_type: et,
                        edge_seq_id: seq,
                        timestamp_ms: ts,
                        is_bridge: true,
                    },
                    opts.max_edges,
                )?;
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
            Ok(())
        })?;
    }

    let labels = earliest_ts.keys().try_fold(0usize, |sum, &u| {
        sum.checked_add(g.node_name(u as usize).map_or(0, str::len))
            .ok_or_else(memory::overflow)
    })?;
    let mut rows = Buffer::with_capacity(g.budget(), earliest_ts.len(), labels)?;
    rows.values
        .extend(earliest_ts.iter().map(|(&u, &arr)| CausalNode {
            node_id: u,
            external_id: g.node_name(u as usize).map(str::to_owned),
            node_type: g.node_type(u as usize),
            earliest_arrival_ts_ms: arr,
            hop: min_hop.get(&u).copied().unwrap_or(0),
        }));
    rows.values.sort_unstable_by(|a, b| {
        a.hop
            .cmp(&b.hop)
            .then_with(|| a.earliest_arrival_ts_ms.cmp(&b.earliest_arrival_ts_ms))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    let nodes = rows.finish()?;
    let mut id_to_local: AHashMap<u32, usize> = AHashMap::with_capacity(nodes.len());
    for (idx, nd) in nodes.iter().enumerate() {
        id_to_local.insert(nd.node_id, idx);
    }
    let valid_edges = valid_edges.finish()?;

    let sub_csr = compact_subgraph(
        g.budget(),
        nodes
            .iter()
            .map(|nd| (nd.node_id, nd.node_type, nd.external_id.as_deref())),
        &valid_edges,
        &id_to_local,
        directed,
        g.has_timestamps(),
    )?;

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

/// Traverse timestamped disk rows without creating a resident graph.
pub fn causal_subgraph_catalog(
    catalog: &DiskGraphCatalog,
    opts: &CausalSubgraphOpts,
) -> Result<CausalSubgraphResult> {
    let mut acc = CatalogAccess::adaptive(catalog)?;
    execute_causal_subgraph(&mut acc, opts)
}
