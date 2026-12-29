//! Ranking and bridge searches may need the same neighborhood more than once.
//! Keep short rows inline. Large rows are replayed against the pinned snapshot
//! so a single hub or a run of parallel edges cannot size the row scratch.
use super::{
    AHashMap, CausalTimeOrder, ContextSubgraphOpts, DegreeCache, LocalGraphAccess, Result,
    RoaringBitmap, edge_allowed_and_decay, node_allowed,
};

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
        let mut accept = |reverse, (v, w, ts, et, _): super::TypedNeighborEntry, nt| {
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
            degrees.request(edge.id);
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
        mut add: impl FnMut(u32, f32, Option<i64>),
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
                add(edge.id, scale * w, edge.ts);
            }
            Ok(())
        })?;
        Ok(true)
    }
}
