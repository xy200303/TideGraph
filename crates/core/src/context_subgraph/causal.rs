//! Temporal causal DAG extraction (`causal_subgraph_*`) with monotonic timestamp ordering.

use super::access::{CsrAccess, DeltaAccess, LocalGraphAccess, SnapshotAccess};
use super::catalog::CatalogAccess;
use super::compact::compact_subgraph;
use super::expansion::node_allowed;
use super::memory::{self, Buffer, SearchMap};
use super::types::{
    CausalNode, CausalSubgraphOpts, CausalSubgraphResult, CausalTimeOrder, ContextEdge,
};
use crate::catalog::DiskGraphCatalog;
use crate::dynamic::DeltaOverlay;
use crate::error::{Error, Result};
use crate::graph::{CsrGraph, type_mask_allows};
use crate::snapshot::GraphSnapshot;
use crate::{ResultBuffer, decode_roaring_bitmap};

use std::cmp::Ordering;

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
    opts.cancellation.check()?;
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

    let work = crate::Workspace::new(g.budget());
    let roaring_bm = match opts.roaring_mask.as_deref() {
        Some(bytes) if !bytes.is_empty() => Some(decode_roaring_bitmap(bytes)?),
        _ => None,
    };

    let mut earliest_ts: SearchMap<u32, Option<i64>> = SearchMap::new(&work);
    let mut min_hop: SearchMap<u32, u32> = SearchMap::new(&work);
    let mut seed_set = SearchMap::new(&work);
    let mut heap = work.priority_queue()?;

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
        if seed_set.len() == opts.max_nodes && !seed_set.contains_key(&u) {
            return Err(Error::InvalidArgument(
                "causal_subgraph has more distinct seeds than max_nodes".into(),
            ));
        }
        seed_set.mark(u)?;
        let better = match (earliest_ts.get(&u), init_ts) {
            (None, _) => true,
            (Some(Some(cur)), Some(cand)) => cand < *cur,
            (Some(Some(_)), None) => true,
            _ => false,
        };
        if better {
            earliest_ts.insert(u, init_ts)?;
            min_hop.insert(u, 0)?;
            heap.reserve(1)?;
            heap.push(CausalState {
                arrival_ts: init_ts,
                hops: 0,
                node: u,
            })?;
        }
    }

    let mut valid_edges = Buffer::with_capacity(g.budget(), 0, 0)?;
    let mut emitted = SearchMap::new(&work);
    let mut orientations = SearchMap::new(&work);
    let directed = g.is_directed();
    while let Some(st) = heap.pop() {
        opts.cancellation.check()?;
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
        let mut visited = 0usize;
        g.visit_outgoing(st.node as usize, |(v, w, ts, et, seq), nt| {
            if visited.is_multiple_of(4096) {
                opts.cancellation.check()?;
            }
            visited += 1;
            let pos = next_pos;
            next_pos += 1;
            if v == st.node || w <= 0.0 || !w.is_finite() {
                return Ok(());
            }
            if !type_mask_allows(et, opts.edge_type_mask) {
                return Ok(());
            }
            let is_seed = seed_set.contains_key(&v);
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
                && (directed || !orientations.contains_key(&(v, st.node, attributes)))
                && emitted.mark((st.node, pos))?
            {
                if !directed {
                    orientations.mark((st.node, v, attributes))?;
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
                earliest_ts.insert(v, ts)?;
                min_hop
                    .entry(v)?
                    .and_modify(|h| {
                        if next_hop < *h {
                            *h = next_hop;
                        }
                    })
                    .or_insert(next_hop);
                heap.reserve(1)?;
                heap.push(CausalState {
                    arrival_ts: ts,
                    hops: next_hop,
                    node: v,
                })?;
            }
            Ok(())
        })?;
    }

    drop((seed_set, heap, emitted, orientations));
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

    drop((earliest_ts, min_hop));
    let nodes = rows.finish()?;
    let mut id_to_local: SearchMap<u32, usize> = SearchMap::new(&work);
    for (idx, nd) in nodes.iter().enumerate() {
        id_to_local.insert(nd.node_id, idx)?;
    }
    let valid_edges = valid_edges.finish()?;

    opts.cancellation.check()?;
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

    opts.cancellation.check()?;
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
    opts.cancellation.check()?;
    let mut acc = CatalogAccess::adaptive(catalog)?;
    execute_causal_subgraph(&mut acc, opts)
}
