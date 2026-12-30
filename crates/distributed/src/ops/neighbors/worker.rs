use super::{
    Algorithm, Report, Values, invalid,
    kernel::Kernel,
    page::{Action, Request},
};
use crate::{
    GraphPartitionShard, PullStats,
    memory::reserve,
    ops::LocalSymShard,
    ops::rank::{Exchange, PAGE_ROWS, PeerSet, Routes, page_range},
    protocol::OP_NEIGHBORS,
};
use arrow_array::{Float64Array, UInt32Array};
use std::sync::{
    Mutex, RwLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};
use tg_backend::Engine;
use tg_core::{Error, Resident, Result};

#[derive(Default)]
struct Columns {
    current: Vec<u32>,
    previous: Vec<u32>,
    votes: Vec<(u32, f32)>,
    peel: super::peel::Peel,
    round: u32,
    last: Report,
    score: Option<Report>,
}

pub(crate) struct Worker {
    pub job: u64,
    pub rank: usize,
    pub directed: bool,
    pub owners: Vec<(usize, String)>,
    pub(super) kernel: Kernel,
    n: usize,
    exchange: Exchange,
    writer: Mutex<()>,
    state: RwLock<Columns>,
    _resident: Resident,
}

pub(crate) struct Remote<'a> {
    pub peers: &'a PeerSet,
    pub token: Option<&'a str>,
    pub owners: Vec<(usize, String)>,
}

fn lock_error<T>(_: std::sync::PoisonError<T>) -> Error {
    Error::Internal("neighbor state lock poisoned".into())
}

impl Worker {
    pub(crate) fn new(
        s: &GraphPartitionShard,
        engine: &Engine,
        job: u64,
        algorithm: Algorithm,
        directed: bool,
        remote: Option<Remote<'_>>,
    ) -> Result<Self> {
        let m = s.num_local_nodes;
        let weighted = algorithm == Algorithm::Labels;
        let incident = s
            .out_indices
            .len()
            .saturating_add(s.in_local_or_mirror_srcs.len());
        // CSR + projected weights, indices during remap, one maximum row,
        // route lists and the owned/mirror generations. No global N term.
        let peak = m
            .saturating_add(1)
            .saturating_mul(64)
            .saturating_add(incident.saturating_mul(if weighted { 64 } else { 44 }))
            .saturating_add(s.world_size.saturating_mul(768));
        let grant = reserve(peak)?;
        let mut sym = LocalSymShard::project(s, weighted, weighted && !directed)?;
        let (indices, mirrors) = s.compact_neighbors(&sym.sym_indices)?;
        let routes = Routes::symmetric(s, &mirrors, &sym.sym_indptr, &sym.sym_indices)?;
        sym.sym_indices = indices;
        sym.num_slots = m + mirrors.len();
        for id in &mut sym.mod_indices {
            let gid = *id as usize;
            *id = if (s.start_node..s.start_node + m).contains(&gid) {
                (gid - s.start_node) as u32
            } else {
                (m + mirrors
                    .binary_search(id)
                    .map_err(|_| invalid("missing modularity mirror"))?) as u32
            };
        }
        let (owners, exchange) = match remote {
            Some(r) => {
                let ex = Exchange::new(r.peers, r.token, routes, r.owners.clone())?;
                (r.owners, ex)
            }
            None => (Default::default(), Exchange::from_routes(routes, None)),
        };
        let device = sym.bind_device(engine)?;
        let mut current = crate::memory::id_column(sym.num_slots)?;
        if weighted {
            for (i, x) in current[..m].iter_mut().enumerate() {
                *x = (s.start_node + i) as u32;
            }
        } else {
            current[..m].copy_from_slice(&sym.simple_deg);
        }
        let previous = crate::memory::id_column(sym.num_slots)?;
        let capacity = if weighted && device.is_none() {
            sym.sym_indptr
                .windows(2)
                .map(|p| p[1] - p[0])
                .max()
                .unwrap_or_default()
        } else {
            0
        };
        let votes = tg_core::workspace::staging::column(capacity)?;
        let peel = if !weighted && device.is_none() {
            super::peel::Peel::new(&sym)?
        } else {
            Default::default()
        };
        let bytes = peel.bytes()
            + (current.capacity()
                + previous.capacity()
                + sym.sym_indices.capacity()
                + sym.sym_weights.capacity()
                + sym.mod_indices.capacity()
                + sym.simple_deg.capacity())
                * 4
            + (sym.mod_weights.capacity()
                + sym.mod_self_loops.capacity()
                + sym.mod_node_strengths.capacity()
                + votes.capacity())
                * 8
            + (sym.sym_indptr.capacity() + sym.mod_indptr.capacity()) * size_of::<usize>()
            + exchange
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
        Ok(Self {
            job,
            rank: s.rank,
            directed,
            owners,
            kernel: Kernel {
                sym,
                device,
                algorithm,
            },
            exchange,
            writer: Mutex::new(()),
            n: s.global_num_nodes,
            state: RwLock::new(Columns {
                current,
                previous,
                votes,
                peel,
                ..Default::default()
            }),
            _resident: grant.into_resident(bytes)?,
        })
    }

    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.kernel.sym.start_node, self.kernel.sym.num_local_nodes)
    }

    pub(super) fn gather(
        &self,
        round: u32,
        destination: usize,
        digest: &str,
        page: usize,
    ) -> Result<UInt32Array> {
        let route = self
            .exchange
            .routes
            .outgoing
            .get(&destination)
            .filter(|r| r.digest == digest)
            .ok_or_else(|| invalid("wrong subscriber or digest"))?;
        let range = page_range(route.indices.len(), page)?;
        let state = self.state.read().map_err(lock_error)?;
        let values = if round == state.round {
            &state.current
        } else if state.round.checked_sub(1) == Some(round) {
            &state.previous
        } else {
            return Err(invalid("unavailable generation"));
        };
        Ok(UInt32Array::from_iter_values(
            route.indices[range].iter().map(|&i| values[i as usize]),
        ))
    }

    fn fetch(&self, round: u32, local: Option<&[Self]>) -> Result<PullStats> {
        let (_, m) = self.shape();
        let ex = &self.exchange;
        let (tx, rx, calls) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
        let _scratch = reserve(
            ex.slots
                .min(PAGE_ROWS * if local.is_some() { 1 } else { 8 })
                * 4,
        )?;
        let read = |peer: usize, page: usize, rows: usize| {
            let route = &ex.routes.incoming[peer];
            if let Some(workers) = local {
                let source = workers
                    .get(route.owner)
                    .ok_or_else(|| invalid("missing owner"))?;
                let data = source.gather(round, self.rank, &route.digest, page)?;
                if data.len() != rows {
                    return Err(invalid("boundary row count"));
                }
                return Ok(data);
            }
            let pool = ex
                .pool
                .as_ref()
                .ok_or_else(|| invalid("missing peer connections"))?;
            let req = Request::new(
                self.job,
                route.owner,
                self.kernel.algorithm,
                round,
                Action::Read {
                    destination: self.rank,
                    digest: route.digest.clone(),
                    page,
                },
            );
            let body = pool.call(peer, OP_NEIGHBORS, self.job, req.body()?, &tx, &rx, &calls)?;
            Ok(req.receive(body, rows, self.n)?.values)
        };
        let batches = ex.pages(read, |slots, values| {
            // Never hold a column lock during a read from another worker.
            let mut state = self.state.write().map_err(lock_error)?;
            for (&slot, &v) in slots.iter().zip(values.values().iter()) {
                state.current[m + slot as usize] = v;
            }
            Ok(())
        })?;
        Ok(PullStats {
            boundary_batches: batches,
            boundary_value_bytes: ex.slots as u64 * 4,
            peer_requests: calls.load(Relaxed),
            peer_tx_bytes: tx.load(Relaxed),
            peer_rx_bytes: rx.load(Relaxed),
            ..Default::default()
        })
    }

    // A retry returns the committed report. A partially filled tail never
    // becomes an owned column. Refill every mirror before retrying a step.
    pub(crate) fn advance(
        &self,
        round: u32,
        score: bool,
        local: Option<&[Self]>,
    ) -> Result<Report> {
        let _serial = self.writer.lock().map_err(lock_error)?;
        let input = if score {
            round
        } else {
            round.checked_sub(1).ok_or_else(|| invalid("zero step"))?
        };
        {
            let state = self.state.read().map_err(lock_error)?;
            if score {
                if self.kernel.algorithm != Algorithm::Labels || round == 0 || state.round != round
                {
                    return Err(invalid("wrong score phase"));
                }
                if let Some(report) = state.score {
                    return Ok(report);
                }
            } else if state.round == round {
                return Ok(state.last);
            }
            if state.round != input || state.score.is_some() {
                return Err(invalid("out-of-order step"));
            }
        }
        let stats = self.fetch(input, local)?;
        let mut state = self.state.write().map_err(lock_error)?;
        if score {
            let report = Report {
                internal: self.kernel.internal(&state.current)?,
                stats,
                ..Default::default()
            };
            state.score = Some(report);
            return Ok(report);
        }
        let (_, m) = self.shape();
        let _readback = if self.kernel.device.is_some() {
            Some(reserve(m * 4)?)
        } else {
            None
        };
        let Columns {
            current,
            previous,
            votes,
            peel,
            ..
        } = &mut *state;
        let changed = self
            .kernel
            .step(input, current, &mut previous[..m], votes, peel)?;
        std::mem::swap(current, previous);
        state.round = round;
        state.last = Report {
            changed,
            stats,
            ..Default::default()
        };
        Ok(state.last)
    }

    pub(crate) fn export(&self, round: u32, page: usize) -> Result<Values> {
        let state = self.state.read().map_err(lock_error)?;
        if round == 0 || state.round != round || (self.kernel.sym.weighted && state.score.is_none())
        {
            return Err(invalid("unfinished result"));
        }
        let range = page_range(self.shape().1, page)?;
        Ok(Values {
            values: UInt32Array::from(tg_core::workspace::staging::copy(
                &state.current[range.clone()],
            )?),
            strength: self
                .kernel
                .sym
                .weighted
                .then(|| {
                    tg_core::workspace::staging::copy(&self.kernel.sym.mod_node_strengths[range])
                        .map(Float64Array::from)
                })
                .transpose()?,
        })
    }
}
