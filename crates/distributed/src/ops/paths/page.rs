//! Versioned control messages and bounded Arrow IPC replies. All batches are
//! keyed by job, snapshot, partition layout, source, algorithm and superstep.
use super::{
    Algorithm, Engine, GraphPartitionShard, Notice, PAGE_ROWS, PeerSet, Pending, PullStats, Remote,
    Result, Spec, Worker, fingerprint, invalid, page_range, record, reserve,
};
use crate::protocol::{OP_PATHS, Payload, ipc, lists};
use arrow_array::{ArrayRef, Float32Array, UInt32Array};
use arrow_schema::DataType::{Float32, UInt32};
use bytes::Bytes;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering::Relaxed},
};

const KEY: &str = "tg.paths";
const LIMIT: usize = 8192;
const IDS: ipc::Layout = &[("vertex", UInt32)];
const RELAX: ipc::Layout = &[("vertex", UInt32), ("distance", Float32)];
const HOPS: ipc::Layout = &[("hops", UInt32)];
const COSTS: ipc::Layout = &[("distance", Float32)];

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) enum Action {
    Prepare(Vec<(usize, String)>),
    Produce,
    Consume(Vec<Notice>),
    Read { notice: Notice, page: usize },
    Export(usize),
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    version: u16,
    spec: Spec,
    rank: usize,
    round: u32,
    action: Action,
}

impl Request {
    pub(crate) fn new(spec: &Spec, rank: usize, round: u32, action: Action) -> Self {
        Self {
            version: 1,
            spec: spec.clone(),
            rank,
            round,
            action,
        }
    }
    pub(crate) fn body(&self) -> Result<Bytes> {
        Ok(serde_json::to_vec(self)?.into())
    }

    pub(crate) fn report<T: DeserializeOwned>(&self, data: Bytes) -> Result<T> {
        if data.len() > limit(self.spec.world) {
            return Err(invalid("oversized phase report"));
        }
        let (key, report): (Self, T) = serde_json::from_slice(&data)?;
        if key != *self {
            return Err(invalid("unexpected phase report"));
        }
        Ok(report)
    }

    fn layout(&self) -> Result<ipc::Layout> {
        match (&self.action, self.spec.algorithm) {
            (Action::Read { .. }, Algorithm::Bfs) => Ok(IDS),
            (Action::Read { .. }, Algorithm::Sssp) => Ok(RELAX),
            (Action::Export(_), Algorithm::Bfs) => Ok(HOPS),
            (Action::Export(_), Algorithm::Sssp) => Ok(COSTS),
            _ => Err(invalid("not a column request")),
        }
    }

    pub(crate) fn decode(&self, data: Bytes, rows: usize) -> Result<Values> {
        let layout = self.layout()?;
        if rows > PAGE_ROWS || data.len() > ipc::encoded_bound(rows * 4 * layout.len(), LIMIT) {
            return Err(invalid("oversized path page"));
        }
        let (_, batch) = ipc::read(KEY, LIMIT, data, |key: &Self| {
            if key != self {
                return Err(invalid("wrong page identity"));
            }
            Ok(layout)
        })?;
        let ids = if layout == COSTS {
            None
        } else {
            Some(lists::column::<UInt32Array>(&batch, 0)?.clone())
        };
        let costs = if self.spec.algorithm == Algorithm::Sssp {
            Some(lists::column::<Float32Array>(&batch, layout.len() - 1)?.clone())
        } else {
            None
        };
        if ids.as_ref().is_some_and(|a| a.len() != rows)
            || costs.as_ref().is_some_and(|a| a.len() != rows)
        {
            return Err(invalid("wrong page length"));
        }
        Ok(Values { ids, costs })
    }
}

pub(crate) struct Values {
    ids: Option<UInt32Array>,
    costs: Option<Float32Array>,
}

impl Values {
    pub(super) fn encode(self, req: &Request) -> Result<Bytes> {
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(2);
        if let Some(ids) = self.ids {
            arrays.push(Arc::new(ids));
        }
        if let Some(costs) = self.costs {
            arrays.push(Arc::new(costs));
        }
        ipc::encode(KEY, LIMIT, req, req.layout()?, arrays).map(Payload::into_bytes)
    }
    pub(crate) fn copy_into<T>(
        &self,
        output: &mut [T],
        convert: fn(u32) -> T,
        nodes: usize,
    ) -> Result<()> {
        if let Some(costs) = &self.costs {
            for (dst, &cost) in output.iter_mut().zip(costs.values().iter()) {
                if cost.is_nan() || cost.is_sign_negative() {
                    return Err(invalid("invalid distance"));
                }
                *dst = convert(cost.to_bits());
            }
        } else if let Some(ids) = &self.ids {
            for (dst, &hops) in output.iter_mut().zip(ids.values().iter()) {
                if hops as usize >= nodes && hops != tg_backend::UNREACHABLE_HOP {
                    return Err(invalid("invalid hops"));
                }
                *dst = convert(hops);
            }
        } else {
            return Err(invalid("missing result"));
        }
        Ok(())
    }
}

impl Worker {
    pub(super) fn gather(&self, round: u32, notice: &Notice, page: usize) -> Result<Values> {
        let out = self.outbox.read().map_err(|_| invalid("output lock"))?;
        if round == 0 || round != out.round || notice.from != self.rank {
            return Err(invalid("stale path batch"));
        }
        let group = out
            .groups
            .binary_search_by_key(&notice.to, |g| g.notice.to)
            .ok()
            .and_then(|i| out.groups.get(i))
            .filter(|g| g.notice == *notice)
            .ok_or_else(|| invalid("unknown path batch"))?;
        let range = page_range(notice.rows, page)?;
        let rows = &out.rows[group.start + range.start..group.start + range.end];
        let ids = UInt32Array::from_iter_values(
            rows.iter()
                .map(|&(i, _)| self.targets[i as usize - self.owned]),
        );
        let costs = (self.spec.algorithm == Algorithm::Sssp)
            .then(|| Float32Array::from_iter_values(rows.iter().map(|&(_, d)| f32::from_bits(d))));
        Ok(Values {
            ids: Some(ids),
            costs,
        })
    }

    pub(crate) fn export(&self, round: u32, page: usize) -> Result<Values> {
        let state = self.state.lock().map_err(|_| invalid("state lock"))?;
        if state.round != round || round == 0 || !state.active.is_empty() {
            return Err(invalid("unfinished traversal"));
        }
        let rows = &state.distance[page_range(self.owned, page)?];
        Ok(match self.spec.algorithm {
            Algorithm::Bfs => Values {
                ids: Some(UInt32Array::from_iter_values(rows.iter().copied())),
                costs: None,
            },
            Algorithm::Sssp => Values {
                ids: None,
                costs: Some(Float32Array::from_iter_values(
                    rows.iter().map(|&bits| f32::from_bits(bits)),
                )),
            },
        })
    }

    pub(super) fn receive(
        &self,
        round: u32,
        notices: &[Notice],
        local: Option<&[Self]>,
        pending: &mut Pending,
    ) -> Result<PullStats> {
        let (tx, rx, calls) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
        let mut stats = PullStats::default();
        let width = self.spec.algorithm.row_bytes();
        let incoming = &self.exchange.routes.incoming;
        for item in notices {
            let peer = incoming
                .binary_search_by_key(&item.from, |r| r.owner)
                .map_err(|_| invalid("not an adjacent sender"))?;
            let route = &incoming[peer];
            if item.to != self.rank
                || item.rows == 0
                || item.rows > route.slots.len()
                || item.digest.len() != 64
            {
                return Err(invalid("invalid announcement"));
            }
            let mut h = fingerprint(&route.digest, round);
            let mut remaining = route.slots.as_slice();
            let _scratch = reserve(width * item.rows.min(PAGE_ROWS))?;
            for page in 0..item.rows.div_ceil(PAGE_ROWS) {
                let rows = page_range(item.rows, page)?.len();
                let data = if let Some(peers) = local {
                    peers
                        .get(item.from)
                        .filter(|p| p.spec == self.spec)
                        .ok_or_else(|| invalid("sender mismatch"))?
                        .gather(round, item, page)?
                } else {
                    let req = Request::new(
                        &self.spec,
                        item.from,
                        round,
                        Action::Read {
                            notice: item.clone(),
                            page,
                        },
                    );
                    let pool = self
                        .exchange
                        .pool
                        .as_ref()
                        .ok_or_else(|| invalid("missing peer connection"))?;
                    req.decode(
                        pool.call(peer, OP_PATHS, self.spec.job, req.body()?, &tx, &rx, &calls)?,
                        rows,
                    )?
                };
                let ids = data.ids.ok_or_else(|| invalid("missing destinations"))?;
                for (row, &id) in ids.values().iter().enumerate() {
                    let slot = id
                        .checked_sub(self.start as u32)
                        .ok_or_else(|| invalid("wrong owner"))?;
                    let i = remaining
                        .binary_search(&slot)
                        .map_err(|_| invalid("duplicate, unordered or unrelated destination"))?;
                    remaining = &remaining[i + 1..];
                    let bits = if let Some(costs) = &data.costs {
                        let d = costs.value(row);
                        if !d.is_finite() || d.is_sign_negative() {
                            return Err(invalid("invalid path distance"));
                        }
                        d.to_bits()
                    } else {
                        round
                    };
                    record(&mut h, id, bits);
                    pending.offer(slot, bits);
                }
                stats.boundary_batches += 1;
                stats.boundary_value_bytes += (width * rows) as u64;
            }
            if h.finish() != item.digest {
                return Err(invalid("boundary or contents changed"));
            }
        }
        stats.peer_requests = calls.load(Relaxed);
        stats.peer_tx_bytes = tx.load(Relaxed);
        stats.peer_rx_bytes = rx.load(Relaxed);
        Ok(stats)
    }
}

fn limit(world: usize) -> usize {
    LIMIT.saturating_add(world.saturating_mul(256))
}

pub(crate) fn serve(
    job: u64,
    s: &GraphPartitionShard,
    engine: &Engine,
    peers: &PeerSet,
    token: Option<&str>,
    body: &[u8],
) -> Result<Bytes> {
    if body.len() > limit(s.world_size) {
        return Err(invalid("oversized control"));
    }
    let req: Request = serde_json::from_slice(body)?;
    if req.version != 1 || req.spec.job != job || req.rank != s.rank {
        return Err(invalid("wrong job or rank"));
    }
    if let Action::Prepare(owners) = &req.action {
        if req.round != 0 || owners.len() >= s.world_size {
            return Err(invalid("invalid setup"));
        }
        let worker = s.device_cache.cached(|| {
            Worker::new(
                s,
                engine,
                req.spec.clone(),
                Some(Remote {
                    peers,
                    token,
                    owners: owners.clone(),
                }),
            )
            .map(Arc::new)
        })?;
        if worker.spec != req.spec || worker.owners != *owners {
            return Err(invalid("worker already bound"));
        }
        return Ok(Bytes::new());
    }
    let worker = s
        .device_cache
        .get::<Worker>()
        .filter(|w| w.spec == req.spec)
        .ok_or_else(|| invalid("unprepared path worker"))?;
    match &req.action {
        Action::Produce => Ok(serde_json::to_vec(&(&req, worker.produce(s, req.round)?))?.into()),
        Action::Consume(items) => {
            Ok(serde_json::to_vec(&(&req, worker.consume(req.round, items, None)?))?.into())
        }
        Action::Read { notice, page } => {
            let _scratch = reserve(req.spec.algorithm.row_bytes() * PAGE_ROWS.min(notice.rows))?;
            worker.gather(req.round, notice, *page)?.encode(&req)
        }
        Action::Export(page) => {
            let _scratch = reserve(4 * PAGE_ROWS.min(s.num_local_nodes))?;
            worker.export(req.round, *page)?.encode(&req)
        }
        Action::Prepare(_) => Err(invalid("unexpected preparation")),
    }
}
