//! Ranking and bridge searches may need the same neighborhood more than once.
//! Keep short rows inline. Large rows are replayed against the pinned snapshot
//! so a single hub or a run of parallel edges cannot size the row scratch.

use super::memory::Frontier;
use std::cmp::Ordering;

use ahash::AHashMap;
use roaring::RoaringBitmap;

use super::types::CausalTimeOrder;
use crate::catalog::DiskGraphCatalog;
use crate::decode_roaring_bitmap;
use crate::dynamic::DeltaOverlay;
use crate::error::{Error, Result};
use crate::graph::{CsrGraph, type_mask_allows};
use crate::snapshot::GraphSnapshot;

const INLINE_EDGES: usize = 128;

pub(super) struct Expansion<'a> {
    pub opts: &'a ContextSubgraphOpts,
    pub anchors: &'a AHashMap<u32, f32>,
    pub mask: Option<&'a RoaringBitmap>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Transition {
    pub id: u32,
    pub weight: f32,
    pub ts: Option<i64>,
    pub reverse: bool,
}

impl Transition {
    pub fn weight_at(self, opts: &ContextSubgraphOpts, reference: Option<i64>) -> f32 {
        super::decay(self.weight, self.ts, opts.time_half_life_ms, reference)
    }
}

impl Expansion<'_> {
    fn scan(
        &self,
        graph: &mut impl LocalGraphAccess,
        u: u32,
        arrival: Option<i64>,
        mut emit: impl FnMut(Transition) -> Result<()>,
    ) -> Result<Option<i64>> {
        let opts = self.opts;
        let n = graph.num_nodes();
        let mut latest = None;
        let mut visited = 0usize;
        let mut accept = |reverse, (v, w, ts, et, _): super::TypedNeighborEntry, nt| {
            if visited.is_multiple_of(4096) {
                opts.cancellation.check()?;
            }
            visited += 1;
            // The time reference includes filtered and self edges, matching
            // the original definition of the latest timestamp in the row.
            latest = latest.max(ts);
            if v != u
                && node_allowed(
                    v,
                    n,
                    nt,
                    opts.node_type_mask,
                    self.mask,
                    self.anchors.contains_key(&v),
                )
                && opts.causal_order.admits(arrival, ts, opts.max_hop_lag_ms)
                && let Some(weight) = edge_allowed_and_decay(
                    w,
                    ts,
                    et,
                    opts.edge_type_mask,
                    opts.time_window_ms,
                    None,
                    None,
                )
            {
                emit(Transition {
                    id: v,
                    weight,
                    ts,
                    reverse,
                })?;
            }
            Ok(())
        };
        graph.visit_outgoing(u as usize, |edge, nt| accept(false, edge, nt))?;
        if graph.is_directed()
            && opts.reverse_weight_scale > 0.0
            && opts.causal_order == CausalTimeOrder::None
        {
            graph.visit_incoming(u as usize, |edge, nt| accept(true, edge, nt))?;
        }
        Ok(latest)
    }
}

pub(super) struct Neighborhood {
    row: [Transition; INLINE_EDGES],
    len: usize,
    source: u32,
    arrival: Option<i64>,
    reference: Option<i64>,
}

impl Neighborhood {
    pub fn new() -> Self {
        Self {
            row: [Transition::default(); INLINE_EDGES],
            len: 0,
            source: 0,
            arrival: None,
            reference: None,
        }
    }

    pub fn prepare(
        &mut self,
        graph: &mut impl LocalGraphAccess,
        expansion: &Expansion<'_>,
        source: u32,
        arrival: Option<i64>,
        degrees: &mut DegreeCache,
    ) -> Result<()> {
        self.source = source;
        self.arrival = arrival;
        self.len = 0;
        let latest = expansion.scan(graph, source, arrival, |edge| {
            if let Some(slot) = self.row.get_mut(self.len) {
                *slot = edge;
            }
            self.len += 1;
            degrees.request(edge.id)?;
            Ok(())
        })?;
        self.reference = expansion.opts.reference_ts_ms.or(latest);
        graph.resolve_degrees(degrees)
    }

    pub fn for_each(
        &self,
        graph: &mut impl LocalGraphAccess,
        expansion: &Expansion<'_>,
        mut emit: impl FnMut(Transition) -> Result<()>,
    ) -> Result<()> {
        if self.len <= self.row.len() {
            for &edge in &self.row[..self.len] {
                emit(edge)?;
            }
        } else {
            expansion.scan(graph, self.source, self.arrival, emit)?;
        }
        Ok(())
    }

    pub fn push(
        &self,
        graph: &mut impl LocalGraphAccess,
        expansion: &Expansion<'_>,
        degrees: &DegreeCache,
        mass: f32,
        mut add: impl FnMut(u32, f32, Option<i64>) -> Result<()>,
    ) -> Result<bool> {
        let reverse_scale = expansion.opts.reverse_weight_scale.clamp(0., 1.);
        let weight = |edge: Transition| -> Result<f32> {
            let mut w = edge.weight_at(expansion.opts, self.reference);
            if edge.reverse {
                w *= reverse_scale;
            }
            Ok(w * degrees.get(edge.id)?.damping)
        };
        let mut total = 0.0;
        self.for_each(graph, expansion, |edge| {
            let w = weight(edge)?;
            if w > 0.0 {
                total += w;
            }
            Ok(())
        })?;
        if total <= 1e-12 {
            return Ok(false);
        }
        let scale = mass / total;
        self.for_each(graph, expansion, |edge| {
            let w = weight(edge)?;
            if w > 0.0 {
                add(edge.id, scale * w, edge.ts)?;
            }
            Ok(())
        })?;
        Ok(true)
    }
}

use super::access::{CsrAccess, DeltaAccess, LocalGraphAccess, SnapshotAccess};
use super::catalog::CatalogAccess;
use super::compact::{build_empty_context_result, compact_subgraph};
use super::memory::{self, Buffer, SearchMap};
use super::selection;
use super::types::{ContextNode, ContextSubgraphOpts, ContextSubgraphResult};

#[derive(Clone, Copy)]
pub(super) struct Degree {
    pub(super) total: u32,
    pub(super) damping: f32,
}

impl Degree {
    pub(super) fn new(total: u32, gamma: f32) -> Self {
        Self {
            total,
            damping: (total as f32 + 1.0).powf(-gamma),
        }
    }
}

pub(super) enum DegreeState {
    Counting(u32),
    Ready(Degree),
}

pub(super) struct DegreeCache {
    pub(super) gamma: f32,
    pub(super) nodes: SearchMap<u32, DegreeState>,
    pub(super) pending: crate::WorkspaceBuffer<u32>,
}

impl DegreeCache {
    pub(super) fn new(gamma: f32, work: &crate::Workspace) -> Result<Self> {
        Ok(Self {
            gamma,
            nodes: SearchMap::new(work),
            pending: work.buffer()?,
        })
    }
    pub(super) fn request(&mut self, id: u32) -> Result<()> {
        if self.gamma != 0.0
            && let std::collections::hash_map::Entry::Vacant(slot) = self.nodes.entry(id)?
        {
            self.pending.push(id)?;
            slot.insert(DegreeState::Counting(0));
        }
        Ok(())
    }
    pub(super) fn fill_with(&mut self, mut lookup: impl FnMut(u32) -> Result<u32>) -> Result<()> {
        for &id in self.pending.iter() {
            let value = Degree::new(lookup(id)?, self.gamma);
            self.nodes.insert(id, DegreeState::Ready(value))?;
        }
        self.pending.clear();
        Ok(())
    }

    pub(super) fn get(&self, node: u32) -> Result<Degree> {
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

#[inline]
pub(super) fn node_allowed(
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
pub(super) fn edge_allowed_and_decay(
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

pub(super) fn decay(
    w: f32,
    ts: Option<i64>,
    half_life_ms: Option<i64>,
    ref_ts_ms: Option<i64>,
) -> f32 {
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

fn execute_context_subgraph<G: LocalGraphAccess>(
    g: &mut G,
    opts: &ContextSubgraphOpts,
) -> Result<ContextSubgraphResult> {
    opts.cancellation.check()?;
    let n = g.num_nodes();
    if n == 0 || opts.max_nodes == 0 || opts.anchors.is_empty() {
        return build_empty_context_result(g.is_directed(), g.has_timestamps());
    }

    let alpha = opts.alpha.clamp(0.05, 0.99);
    let eps = opts.eps.clamp(1e-7, 0.25);
    let gamma = opts.degree_penalty.clamp(0.0, 2.0);
    let max_hops = opts.max_hops.max(1);
    let work = crate::Workspace::new(g.budget());
    let roaring_bm = match opts.roaring_mask.as_deref() {
        Some(bytes) if !bytes.is_empty() => Some(decode_roaring_bitmap(bytes)?),
        _ => None,
    };

    // 1. Validate and normalize query anchors:
    let mut anchor_map: SearchMap<u32, f32> = SearchMap::new(&work);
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
        *anchor_map.entry(u)?.or_insert(0.0) += w;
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

    let mut anchor_ids = work.with_capacity(anchor_map.len())?;
    for &node in anchor_map.keys() {
        anchor_ids.push(node)?;
    }
    anchor_ids.sort_unstable_by(|a, b| {
        anchor_map[b]
            .total_cmp(&anchor_map[a])
            .then_with(|| a.cmp(b))
    });

    // 2. Sublinear Bidirectional Degree-Penalized Local Forward Push (Andersen-Chung-Lang):
    let mut reserve: SearchMap<u32, f32> = SearchMap::new(&work);
    let mut residual: SearchMap<u32, f32> = SearchMap::new(&work);
    let mut hop_dist: SearchMap<u32, u32> = SearchMap::new(&work);
    let mut arrival_ts: SearchMap<u32, Option<i64>> = SearchMap::new(&work);
    let mut in_queue = SearchMap::new(&work);
    let mut queue = Frontier::new(&work);

    for &u in anchor_ids.iter() {
        let norm_seed = anchor_map[&u] / total_anchor_w;
        residual.insert(u, norm_seed)?;
        hop_dist.insert(u, 0)?;
        arrival_ts.insert(u, None)?;
        queue.push_back(u)?;
        in_queue.insert(u, true)?;
    }

    let expansion = Expansion {
        opts,
        anchors: &anchor_map,
        mask: roaring_bm.as_ref(),
    };
    let mut neighborhood = Neighborhood::new();
    let mut degrees = DegreeCache::new(gamma, &work)?;
    let max_pushes = (opts.max_nodes.saturating_mul(64)).clamp(1024, 200_000);
    let mut pushes = 0_usize;

    while let Some(u) = queue.pop_front() {
        opts.cancellation.check()?;
        in_queue.insert(u, false)?;
        let r_u = residual.get(&u).copied().unwrap_or(0.0);
        if r_u < eps {
            continue;
        }
        pushes += 1;
        if pushes > max_pushes {
            break;
        }

        residual.insert(u, 0.0)?;
        *reserve.entry(u)?.or_insert(0.0) += (1.0 - alpha) * r_u;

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
                let entry = residual.entry(v)?.or_insert(0.0);
                *entry += delta_r;
                hop_dist
                    .entry(v)?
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
                        .entry(v)?
                        .and_modify(|cur| match cur {
                            Some(prev) if et < *prev => *cur = Some(et),
                            None => *cur = Some(et),
                            _ => {}
                        })
                        .or_insert(Some(et));
                }
                if *entry >= eps && !in_queue.get(&v).copied().unwrap_or(false) {
                    in_queue.insert(v, true)?;
                    queue.push_back(v)?;
                }
                Ok(())
            },
        )?;
        if !pushed {
            *reserve.entry(u)?.or_insert(0.0) += alpha * r_u;
        }
    }

    // Flush any leftover sub-eps residual at visited nodes scaled by `(1 - alpha)`:
    drop((queue, in_queue, arrival_ts));
    for (&u, &rem) in residual.iter() {
        if rem > 0.0 {
            *reserve.entry(u)?.or_insert(0.0) += (1.0 - alpha) * rem;
        }
    }

    drop(residual);
    // 3. Multi-Anchor Hub-Penalized Steiner Bridge Path Retention:
    let mut bridge_nodes = SearchMap::new(&work);
    let mut bridge_undir_pairs = SearchMap::new(&work);

    if opts.bridge_anchors && anchor_ids.len() >= 2 && opts.max_nodes > anchor_ids.len() {
        let bridge_hop_cap = max_hops.min(3) * 2;
        let primary = anchor_ids[0];
        let mut connected_anchors = SearchMap::new(&work);
        connected_anchors.mark(primary)?;

        let mut best_score: SearchMap<u32, f32> = SearchMap::new(&work);
        let mut parent: SearchMap<u32, u32> = SearchMap::new(&work);
        let mut heap = work.priority_queue()?;
        best_score.insert(primary, 0.0)?;
        heap.reserve(1)?;
        heap.push(BridgeState {
            score: 0.0,
            node: primary,
            hops: 0,
            arrival_ts: None,
        })?;

        let mut bridge_budget = opts.max_nodes.saturating_sub(anchor_ids.len());
        let mut expansions = 0_usize;
        let mut chain = Vec::with_capacity(bridge_hop_cap);

        while let Some(st) = heap.pop() {
            opts.cancellation.check()?;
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

            if anchor_map.contains_key(&st.node) && !connected_anchors.contains_key(&st.node) {
                connected_anchors.mark(st.node)?;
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
                    .filter(|&&(a, _)| {
                        !anchor_map.contains_key(&a) && !bridge_nodes.contains_key(&a)
                    })
                    .count();
                if new_intermediates <= bridge_budget {
                    for &(a, b) in &chain {
                        if !anchor_map.contains_key(&a) && bridge_nodes.mark(a)? {
                            bridge_budget = bridge_budget.saturating_sub(1);
                            hop_dist.entry(a)?.or_insert(st.hops as u32);
                        }
                        let pair = if a <= b { (a, b) } else { (b, a) };
                        bridge_undir_pairs.mark(pair)?;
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
                    best_score.insert(nbr, cand_score)?;
                    parent.insert(nbr, st.node)?;
                    let next_ts = if opts.causal_order != CausalTimeOrder::None {
                        ts.or(st.arrival_ts)
                    } else {
                        None
                    };
                    heap.reserve(1)?;
                    heap.push(BridgeState {
                        score: cand_score,
                        node: nbr,
                        hops: st.hops + 1,
                        arrival_ts: next_ts,
                    })?;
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
    let mut selected_list = anchor_ids;
    selected_list.truncate(cap);
    selection::ranked(
        &work,
        &mut selected_list,
        bridge_nodes
            .keys()
            .copied()
            .filter(|u| !anchor_map.contains_key(u)),
        cap,
        |u| score_of(u).2,
    )?;
    selection::ranked(
        &work,
        &mut selected_list,
        reserve
            .keys()
            .copied()
            .filter(|u| !anchor_map.contains_key(u) && !bridge_nodes.contains_key(u)),
        cap,
        |u| score_of(u).2,
    )?;

    let labels = selected_list.iter().try_fold(0usize, |sum, &u| {
        sum.checked_add(g.node_name(u as usize).map_or(0, str::len))
            .ok_or_else(memory::overflow)
    })?;
    let mut selected = Buffer::with_capacity(g.budget(), selected_list.len(), labels)?;
    let nodes_out = &mut selected.values;
    for &u in selected_list.iter() {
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
            is_bridge: bridge_nodes.contains_key(&u),
        });
    }
    nodes_out.sort_unstable_by(|a, b| {
        b.is_anchor
            .cmp(&a.is_anchor)
            .then_with(|| b.fused_score.total_cmp(&a.fused_score))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    drop((selected_list, anchor_map, bridge_nodes, reserve, hop_dist));
    let nodes_out = selected.finish()?;
    let mut id_to_local = SearchMap::new(&work);
    for (idx, node) in nodes_out.iter().enumerate() {
        id_to_local.insert(node.node_id, idx)?;
    }
    let directed = g.is_directed();
    let edges_out = selection::edges(g, opts, &nodes_out, &id_to_local, &bridge_undir_pairs)?;

    opts.cancellation.check()?;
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

    opts.cancellation.check()?;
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
    opts.cancellation.check()?;
    let mut acc = CatalogAccess::for_context(catalog, opts)?;
    execute_context_subgraph(&mut acc, opts)
}
