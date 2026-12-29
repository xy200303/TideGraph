//! Propagation keeps a full local input and the previous owned rows.
//! Readers serving another worker never take the writer mutex.
use super::{
    Layout, Program, Step, bind,
    ipc::{self, Scope, invalid},
    transfer::{self, Action, Report, Request},
};
use crate::{
    PullStats,
    device::Device,
    memory::reserve,
    ops::rank::{Exchange, PAGE_ROWS, PeerSet, Routes, page_range},
    partitioner::GraphPartitionShard,
};
use arrow_array::Float32Array;
use bytes::Bytes;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use tg_backend::{Engine, symmetric::column};
use tg_core::{Error, Resident, Result, artifact::Fingerprint};

fn poisoned<T>(_: std::sync::PoisonError<T>) -> Error {
    Error::Internal("propagation lock poisoned".into())
}

struct Published {
    current: Vec<f32>,
    previous: Vec<f32>,
    round: u32,
    report: Option<Report>,
}

struct Running {
    identity: String,
    program: Program<'static>,
    device: Option<Device>,
    exchange: Option<Exchange>,
    states: RwLock<Published>,
    _memory: Resident,
    _rows: Resident,
    _routes: Option<Resident>,
}

pub(crate) struct LocalPropagateJob {
    scope: Scope,
    layout: Layout,
    shard: Arc<GraphPartitionShard>,
    writer: Mutex<()>,
    running: OnceLock<Running>,
}

impl LocalPropagateJob {
    pub fn prepare(scope: Scope, shard: Arc<GraphPartitionShard>) -> Result<Self> {
        scope.check(scope.job, &shard)?;
        shard.validate_shape()?;
        let layout = Layout::new(&shard, scope.direction, true)?;
        Ok(Self {
            scope,
            layout,
            shard,
            writer: Mutex::new(()),
            running: OnceLock::new(),
        })
    }

    pub fn receipt(&self, scope: &Scope, shard: &Arc<GraphPartitionShard>) -> Result<Bytes> {
        if scope != &self.scope || !Arc::ptr_eq(shard, &self.shard) {
            return Err(invalid("layout conflict"));
        }
        self.scope.receipt(&self.layout.boundary)
    }

    pub fn install(
        &self,
        engine: &Engine,
        peers: &PeerSet,
        token: Option<&str>,
        payload: Bytes,
    ) -> Result<Bytes> {
        let _writer = self.writer.lock().map_err(poisoned)?;
        let mut hash = Fingerprint::new("tg.propagate.input.v2");
        hash.bytes(&payload);
        let identity = hash.finish();
        if let Some(job) = self.running.get() {
            if job.identity != identity {
                return Err(invalid("input changed on retry"));
            }
            return Ok(Bytes::new());
        }
        let s = &self.shard;
        let ipc::Installed {
            program,
            memory,
            bytes,
            owners,
        } = ipc::decode(
            &self.scope,
            s.start_node,
            s.num_local_nodes,
            &self.layout.boundary,
            payload,
        )?;
        let spec = &program.spec;
        let c = spec.channels;
        let owned = s.num_local_nodes * c;
        let needs = spec.inputs(spec.init_state.len() / c, false)?;
        let (exchange, routes) = if needs.neighbor_state && spec.max_iters > 1 {
            let rows = self.layout.rows(s);
            let edges = s
                .out_indices
                .len()
                .saturating_add(s.in_local_or_mirror_srcs.len());
            let grant = reserve(
                edges
                    .saturating_mul(16)
                    .saturating_add(edges.min(s.world_size).saturating_mul(1024)),
            )?;
            let routes = Routes::propagation(
                s,
                spec.direction,
                &self.layout.boundary,
                rows.indptr,
                rows.indices,
            )?;
            let live = routes
                .incoming
                .iter()
                .map(|r| 4 * r.slots.capacity() + r.digest.capacity() + 256)
                .sum::<usize>()
                + routes
                    .outgoing
                    .values()
                    .map(|r| 4 * r.indices.capacity() + r.digest.capacity() + 128)
                    .sum::<usize>();
            let exchange = Exchange::new(peers, token, routes, owners)?;
            (Some(exchange), Some(grant.into_resident(live)?))
        } else {
            if !owners.is_empty() {
                return Err(invalid("unnecessary subscriptions"));
            }
            (None, None)
        };
        let device = bind(engine, &program, s, &self.layout)?;
        let rows = reserve(4 * owned)?;
        let previous = column(owned, 0.)?;
        let current = spec.init_state.clone();
        self.running
            .set(Running {
                identity,
                program,
                device,
                exchange,
                states: RwLock::new(Published {
                    current,
                    previous,
                    round: 0,
                    report: None,
                }),
                _memory: memory.into_resident(bytes)?,
                _rows: rows.into_resident(4 * owned)?,
                _routes: routes,
            })
            .map_err(|_| invalid("already installed"))?;
        Ok(Bytes::new())
    }

    pub fn control(&self, payload: &[u8]) -> Result<Bytes> {
        let req = Request::parse(payload)?;
        if req.scope != self.scope {
            return Err(invalid("wrong propagation scope"));
        }
        let job = self
            .running
            .get()
            .ok_or_else(|| invalid("missing input page"))?;
        let c = self.scope.channels;
        let owned = self.shard.num_local_nodes * c;
        match &req.action {
            Action::Advance => {
                let report = self.advance(job, req.round)?;
                Ok(serde_json::to_vec(&(&req, report))?.into())
            }
            Action::Export(page) => {
                let range = page_range(owned, *page)?;
                let _scratch = reserve(4 * range.len())?;
                let states = job.states.read().map_err(poisoned)?;
                if states.round != req.round || req.round == 0 {
                    return Err(invalid("unpublished result"));
                }
                let values = Float32Array::from_iter_values(states.current[range].iter().copied());
                drop(states);
                req.encode(values)
            }
            Action::Boundary {
                destination,
                digest,
                page,
            } => {
                let route = job
                    .exchange
                    .as_ref()
                    .and_then(|ex| ex.routes.outgoing.get(destination))
                    .filter(|r| r.digest == *digest)
                    .ok_or_else(|| invalid("wrong mirror subscription"))?;
                let _scratch = reserve(4 * PAGE_ROWS.min(route.indices.len() * c))?;
                let states = job.states.read().map_err(poisoned)?;
                // Initial mirrors came with the inputs. Only computed
                // generations that can feed another round are transferable.
                if req.round == 0 || req.round >= job.program.spec.max_iters {
                    return Err(invalid("unknown mirror generation"));
                }
                let published = if states.round == req.round {
                    &states.current[..owned]
                } else if req.round.checked_add(1) == Some(states.round) {
                    &states.previous
                } else {
                    return Err(invalid("stale or future mirror generation"));
                };
                let data = transfer::boundary(published, &route.indices, c, *page)?;
                drop(states);
                req.encode(data)
            }
        }
    }

    fn advance(&self, job: &Running, round: u32) -> Result<Report> {
        let _writer = self.writer.lock().map_err(poisoned)?;
        {
            let states = job.states.read().map_err(poisoned)?;
            if states.round == round {
                return states.report.ok_or_else(|| invalid("zero step"));
            }
            if states.round.checked_add(1) != Some(round) || round > job.program.spec.max_iters {
                return Err(invalid("out of order superstep"));
            }
        }
        let c = self.scope.channels;
        let owned = self.shard.num_local_nodes * c;
        let traffic = if round > 1
            && let Some(ex) = &job.exchange
        {
            // No score lock across peer calls. Consumers patch only the
            // private mirror tail, never the current or previous owned rows.
            transfer::fetch(&self.scope, ex, round - 1, |slots, range, values| {
                let mut states = job.states.write().map_err(poisoned)?;
                let tail = &mut states.current[owned..];
                for (i, &v) in range.zip(values.values().iter()) {
                    tail[slots[i / c] as usize * c + i % c] = v;
                }
                Ok(())
            })?
        } else {
            PullStats::default()
        };

        let mut states = job.states.write().map_err(poisoned)?;
        let Published {
            current, previous, ..
        } = &mut *states;
        let step = Step {
            job: &job.program,
            shard: &self.shard,
            layout: &self.layout,
            iter: round - 1,
            cur_states: current,
        };
        let diff = step.run(&job.device, previous)?;
        let report = Report {
            residual_bits: diff.to_bits(),
            traffic,
        };
        report.residual()?;
        current[..owned].swap_with_slice(previous);
        states.round = round;
        states.report = Some(report);
        Ok(report)
    }
}
