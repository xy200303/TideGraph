//! Active paths over partition-local CSR. Only the producers know which
//! boundary destinations improved. They publish immutable updates, then
//! the owners read just those pages. See TRAFFIC_MODEL_REMOTE_PATHS.
mod kernel;
mod page;
#[cfg(test)]
mod tests;

use crate::{
    GraphPartitionShard, PullStats,
    memory::reserve,
    ops::rank::{Exchange, PAGE_ROWS, PeerSet, Routes, page_range},
};
use kernel::{Kernel, Pending};
pub(crate) use page::{Action, Request, Values, serve};
use serde::{Deserialize, Serialize};
use std::sync::{Mutex, RwLock};
use tg_backend::{Engine, symmetric::column};
use tg_core::{Error, Resident, Result, artifact::Fingerprint};

pub(crate) fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("distributed paths: {reason}"))
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
pub(crate) enum Algorithm {
    Bfs,
    Sssp,
}

impl Algorithm {
    fn unreachable(self) -> u32 {
        match self {
            Self::Bfs => tg_backend::UNREACHABLE_HOP,
            Self::Sssp => f32::INFINITY.to_bits(),
        }
    }

    pub(crate) fn row_bytes(self) -> usize {
        match self {
            Self::Bfs => 4,
            Self::Sssp => 8,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Spec {
    pub job: u64,
    pub algorithm: Algorithm,
    pub source: u32,
    pub snapshot: Option<String>,
    pub nodes: usize,
    pub world: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Notice {
    pub from: usize,
    pub to: usize,
    pub rows: usize,
    pub digest: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Report {
    pub active: usize,
    pub stats: PullStats,
}

struct Group {
    start: usize,
    notice: Notice,
}

#[derive(Default)]
struct Outbox {
    round: u32,
    // Local rows first, followed by unique remote targets in global ID order.
    rows: Vec<(u32, u32)>,
    local: usize,
    groups: Vec<Group>,
}

impl Outbox {
    fn notices(&self) -> Result<Vec<Notice>> {
        tg_core::workspace::staging::map(self.groups.iter().map(|g| g.notice.clone()))
    }
}

struct State {
    round: u32,
    active: Vec<u32>,
    // Owned distances followed by the best proposal ever sent per mirror.
    // For non-negative, canonical f32, unsigned bit order is numeric order.
    distance: Vec<u32>,
    pending: Pending,
    last: Option<(Vec<Notice>, Report)>,
}

pub(crate) struct Worker {
    spec: Spec,
    rank: usize,
    start: usize,
    owned: usize,
    targets: Vec<u32>,
    kernel: Kernel,
    exchange: Exchange,
    owners: Vec<(usize, String)>,
    state: Mutex<State>,
    // Serving peer reads never takes the writer's state lock.
    outbox: RwLock<Outbox>,
    _quota: Resident,
    _columns: Resident,
}

struct Remote<'a> {
    peers: &'a PeerSet,
    token: Option<&'a str>,
    owners: Vec<(usize, String)>,
}

fn fingerprint(route: &str, round: u32) -> Fingerprint {
    let mut h = Fingerprint::new("tg/paths/targets/v1");
    h.bytes(route.as_bytes());
    h.number(u64::from(round));
    h
}

fn record(h: &mut Fingerprint, id: u32, bits: u32) {
    h.number((u64::from(id) << 32) | u64::from(bits));
}

impl Worker {
    pub(crate) fn local(s: &GraphPartitionShard, engine: &Engine, spec: Spec) -> Result<Self> {
        Self::new(s, engine, spec, None)
    }

    fn new(
        s: &GraphPartitionShard,
        engine: &Engine,
        spec: Spec,
        remote: Option<Remote<'_>>,
    ) -> Result<Self> {
        s.validate_shape()?;
        if spec.nodes != s.global_num_nodes
            || spec.source as usize >= spec.nodes
            || spec.world != s.world_size
            || spec.snapshot != s.snapshot
        {
            return Err(invalid("snapshot, source or partition mismatch"));
        }
        if spec.algorithm == Algorithm::Sssp {
            crate::ops::validate_nonneg_weights(s)?;
        }
        let m = s.num_local_nodes;
        let arcs = s
            .out_indices
            .len()
            .saturating_add(s.in_local_or_mirror_srcs.len());
        // Bound the transient sorted CSR, destination sets and both directions
        // of the route index before allocating reusable solver columns.
        let setup = reserve(
            arcs.saturating_mul(20)
                .saturating_add(arcs.min(s.world_size).saturating_mul(1024)),
        )?;
        let (indices, targets) = s.compact_neighbors(&s.out_indices)?;
        let routes = Routes::paths(s, &targets)?;
        let (owners, exchange) = match remote {
            Some(r) => (
                r.owners.clone(),
                Exchange::new(r.peers, r.token, routes, r.owners)?,
            ),
            None => (Default::default(), Exchange::from_routes(routes, None)),
        };
        let slots = m + targets.len();
        let kernel = Kernel::bind(s, engine, indices, &targets)?;
        let route_bytes = exchange
            .routes
            .incoming
            .iter()
            .map(|r| 4 * r.slots.capacity() + r.digest.capacity())
            .sum::<usize>()
            + exchange
                .routes
                .outgoing
                .values()
                .map(|r| 4 * r.indices.capacity() + r.digest.capacity())
                .sum::<usize>();
        let quota = setup.into_resident(
            route_bytes
                + 4 * targets.capacity()
                + kernel.index_bytes()
                + (exchange.routes.incoming.len() + exchange.routes.outgoing.len()) * 384
                + owners.iter().map(|(_, v)| v.capacity()).sum::<usize>(),
        )?;
        let columns = reserve(slots.saturating_mul(20).saturating_add(m.saturating_mul(4)))?;
        let mut active = column(m, 0u32)?;
        active.clear();
        let mut distance = column(slots, spec.algorithm.unreachable())?;
        if (s.start_node..s.start_node + m).contains(&(spec.source as usize)) {
            let id = spec.source as usize - s.start_node;
            distance[id] = 0;
            active.push(id as u32);
        }
        let pending = Pending::new(slots, spec.algorithm)?;
        let rows = tg_core::workspace::staging::column(slots)?;
        let column_bytes =
            4 * (distance.capacity() + active.capacity()) + pending.bytes() + 8 * rows.capacity();
        let groups = tg_core::workspace::staging::column(exchange.routes.outgoing.len())?;
        Ok(Self {
            spec,
            rank: s.rank,
            start: s.start_node,
            owned: m,
            targets,
            kernel,
            exchange,
            owners,
            state: Mutex::new(State {
                round: 0,
                active,
                distance,
                pending,
                last: None,
            }),
            outbox: RwLock::new(Outbox {
                rows,
                groups,
                ..Default::default()
            }),
            _quota: quota,
            _columns: columns.into_resident(column_bytes)?,
        })
    }

    pub(crate) fn produce(&self, s: &GraphPartitionShard, round: u32) -> Result<Vec<Notice>> {
        let mut state = self.state.lock().map_err(|_| invalid("state lock"))?;
        let mut out = self.outbox.write().map_err(|_| invalid("output lock"))?;
        if round == 0 || round as usize > self.spec.nodes {
            return Err(invalid("invalid expansion round"));
        }
        if out.round == round {
            return out.notices();
        }
        if state.round.checked_add(1) != Some(round) || out.round != state.round {
            return Err(invalid("expansion before commit"));
        }
        let State {
            pending,
            active,
            distance,
            ..
        } = &mut *state;
        pending.clear();
        self.kernel.expand(s, active, distance, round, pending)?;
        out.rows.clear();
        out.groups.clear();
        for &i in &pending.touched {
            let index = i as usize;
            if pending.best[index] < distance[index] {
                out.rows.push((i, pending.best[index]));
            }
        }
        // Compact slots put owned rows before sorted mirrors. A local
        // improvement never needs a sort or an IPC representation.
        let mut local = 0;
        for i in 0..out.rows.len() {
            if (out.rows[i].0 as usize) < self.owned {
                out.rows.swap(local, i);
                local += 1;
            }
        }
        out.local = local;
        out.rows[local..].sort_unstable_by_key(|p| p.0);
        let mut at = local;
        while at < out.rows.len() {
            let target = |slot: u32| self.targets[slot as usize - self.owned];
            let to = GraphPartitionShard::owner_of(
                target(out.rows[at].0),
                self.spec.nodes,
                self.spec.world,
            );
            let route = self
                .exchange
                .routes
                .outgoing
                .get(&to)
                .ok_or_else(|| invalid("unknown destination"))?;
            let mut h = fingerprint(&route.digest, round);
            let start = at;
            while at < out.rows.len() {
                let (slot, bits) = out.rows[at];
                let id = target(slot);
                if GraphPartitionShard::owner_of(id, self.spec.nodes, self.spec.world) != to {
                    break;
                }
                record(&mut h, id, bits);
                at += 1;
            }
            let notice = Notice {
                from: self.rank,
                to,
                rows: at - start,
                digest: h.finish(),
            };
            out.groups.push(Group { start, notice });
        }
        for &(slot, bits) in &out.rows[local..] {
            distance[slot as usize] = bits;
        }
        out.round = round;
        out.notices()
    }

    pub(crate) fn consume(
        &self,
        round: u32,
        incoming: &[Notice],
        local: Option<&[Self]>,
    ) -> Result<Report> {
        let mut state = self.state.lock().map_err(|_| invalid("state lock"))?;
        if state.round == round {
            return state
                .last
                .as_ref()
                .filter(|(items, _)| items == incoming)
                .map(|(_, r)| *r)
                .ok_or_else(|| invalid("conflicting commit"));
        }
        if state.round.checked_add(1) != Some(round)
            || incoming.len() > self.exchange.routes.incoming.len()
            || !incoming.windows(2).all(|p| p[0].from < p[1].from)
        {
            return Err(invalid("invalid commit order"));
        }
        let State {
            active,
            distance,
            pending,
            ..
        } = &mut *state;
        pending.clear();
        {
            let out = self.outbox.read().map_err(|_| invalid("output lock"))?;
            if out.round != round {
                return Err(invalid("commit before expansion"));
            }
            for &(id, bits) in &out.rows[..out.local] {
                pending.offer(id, bits);
            }
        }
        let stats = self.receive(round, incoming, local, pending)?;
        // No published distance or frontier changes until the last page
        // has passed validation. A failed read restarts from the local rows.
        active.clear();
        for &id in &pending.touched {
            let i = id as usize;
            if pending.best[i] < distance[i] {
                distance[i] = pending.best[i];
                active.push(id);
            }
        }
        let report = Report {
            active: active.len(),
            stats,
        };
        state.round = round;
        state.last = Some((
            tg_core::workspace::staging::map(incoming.iter().cloned())?,
            report,
        ));
        Ok(report)
    }
}
