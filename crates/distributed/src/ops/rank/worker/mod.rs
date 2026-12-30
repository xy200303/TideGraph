//! Each installed job publishes two score generations. HITS also keeps
//! one private buffer for comparing scores with the same parity. During step r a
//! peer may already have published r, but it can still serve r-1. Step r+1
//! cannot start until the controller has received all reports for r.
mod upload;
use crate::protocol::Payload;
use arrow_buffer::Buffer;
use bytes::Bytes;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, RwLock},
};
use tg_backend::Engine;
use tg_core::{Error, Reservation, Result, artifact::Fingerprint};
use upload::Pending;

use super::{
    Action, BoundPull, Column, Control, Kind, PeerSet, PullInput, PullStepMode, Ready, Report,
    VERSION, batch, exchange::Exchange, hits, invalid, kernel::Forward, reserve, routes::Routes,
};
use crate::GraphPartitionShard;
use tg_core::workspace::staging;

pub(crate) struct Workers {
    pub(crate) peers: PeerSet,
    jobs: RwLock<HashMap<u64, Arc<Worker>>>,
}

impl Default for Workers {
    fn default() -> Self {
        Self {
            peers: PeerSet::configured(),
            jobs: RwLock::default(),
        }
    }
}

fn poisoned<T>(_: T) -> Error {
    Error::Internal("pull worker lock poisoned".into())
}

impl Workers {
    fn lookup(&self, job: u64) -> Result<Arc<Worker>> {
        self.jobs
            .read()
            .map_err(poisoned)?
            .get(&job)
            .cloned()
            .ok_or_else(|| invalid("unknown or released job"))
    }

    pub(crate) fn release(&self, job: u64) -> Result<()> {
        let retired = self.jobs.write().map_err(poisoned)?.remove(&job);
        drop(retired);
        Ok(())
    }

    pub(crate) fn install(
        &self,
        job: u64,
        shard: Arc<GraphPartitionShard>,
        engine: &Engine,
        token: Option<&str>,
        payload: &Bytes,
    ) -> Result<Vec<u8>> {
        if payload.len() > batch::max_encoded_bytes(batch::PAGE_ROWS) {
            return Err(invalid("oversized installation page"));
        }
        // Arrow can borrow the transport owner. Allow a single realignment.
        let _decode_quota = reserve(payload.len())?;
        let (column, values) = batch::decode(Buffer::from(payload.clone()))?;
        if column.version != VERSION || column.job != job || column.rank != shard.rank {
            return Err(invalid("wrong installation identity"));
        }
        if matches!(column.kind, Kind::Restore(_) | Kind::Teleport(_)) {
            let worker = self.lookup(job)?;
            if !Arc::ptr_eq(&worker.shard, &shard) {
                return Err(invalid("shard changed after preparation"));
            }
            return worker.upload(&column, values.values());
        }
        let (mode, alpha, personalized, checkpoint, owners, hub_owners) = match column.kind {
            Kind::Prepare {
                mode,
                alpha,
                personalized,
                checkpoint,
                owners,
            } => (mode, alpha, personalized, checkpoint, owners, None),
            Kind::PrepareHits { owners, hub_owners } => (
                PullStepMode::Eigenvector,
                1.,
                false,
                false,
                owners,
                Some(hub_owners),
            ),
            _ => return Err(invalid("expected a preparation or restore column")),
        };
        if column.round != 0
            || !alpha.is_finite()
            || (personalized && mode != PullStepMode::PageRank)
            || !values.is_empty()
        {
            return Err(invalid("invalid preparation parameters"));
        }
        let mut h = Fingerprint::new("tg/pull-install/v3");
        h.bytes(payload);
        let installation = h.finish();
        let existing = self.jobs.read().map_err(poisoned)?.get(&job).cloned();
        if let Some(worker) = existing {
            return worker.ready(&installation, &shard);
        }

        // Reserve two score generations, optional personalization, mirror
        // arrays, gather indices, responses in flight and one export buffer.
        let rows = shard.num_local_nodes;
        // One owned vertex can contribute at most once per remote rank.
        let max_outgoing = shard
            .out_indices
            .len()
            .min(rows.saturating_mul(shard.world_size.saturating_sub(1)));
        let extra = hub_owners.as_ref().map_or(0, |list| {
            hits::extra_bytes(&shard).saturating_add(list.len().saturating_mul(4096))
        });
        let bound = rows
            .saturating_mul(28)
            .saturating_add(shard.mirror_gids.len().saturating_mul(24))
            .saturating_add(max_outgoing.saturating_mul(8))
            .saturating_add(owners.len().saturating_mul(4096))
            .saturating_add(extra)
            .saturating_add(65536);
        let quota = reserve(bound)?;
        let routes = Routes::new(&shard)?;
        let exchange = Exchange::new(&self.peers, token, routes, owners)?;
        let (kernel, hub) = if let Some(owners) = hub_owners {
            let forward = Forward::new(&shard)?;
            let routes = Routes::forward(&shard, &forward.destinations)?;
            let channel = Exchange::new(&self.peers, token, routes, owners)?;
            let kernel = forward.bind(engine, &shard)?;
            (
                kernel,
                Some(HubPlan {
                    forward,
                    exchange: channel,
                }),
            )
        } else {
            (BoundPull::bind(engine, &shard)?, None)
        };
        let n = shard.global_num_nodes as f32;
        let initial = match mode {
            PullStepMode::PageRank if !personalized => 1. / n,
            PullStepMode::Eigenvector => 1. / n.sqrt(),
            _ => 0.,
        };
        let owned_values = staging::filled(rows, initial)?;
        let owned_teleport = personalized
            .then(|| staging::filled(rows, 0.))
            .transpose()?;
        let ready = if personalized {
            // A header only authorizes the upload. No score can be used yet.
            Default::default()
        } else {
            serde_json::to_vec(&Ready {
                identity: checkpoint.then(|| identity(&shard, kernel.name(), &[])),
                dangling: dangling(&shard, &owned_values),
            })?
        };
        let mut mirror_values = staging::column(
            exchange
                .slots
                .max(hub.as_ref().map_or(0, |h| h.exchange.slots)),
        )?;
        mirror_values.resize(exchange.slots, 0.);
        let lag = hub
            .as_ref()
            .map(|_| staging::filled(rows, 0.))
            .transpose()?;
        let other = if hub.is_some() {
            staging::copy(&owned_values)?
        } else {
            staging::filled(rows, 0.)?
        };
        let input = PullInput {
            mode,
            alpha,
            beta_base: 0.,
            mirror_values,
            owned_values,
            owned_teleport,
        };
        let worker = Arc::new(Worker {
            installation: installation.clone(),
            ready,
            shard: Arc::clone(&shard),
            exchange,
            hub,
            kernel,
            checkpoint,
            writer: Mutex::new(()),
            scores: RwLock::new(Scores {
                input,
                pending: personalized.then_some(Pending::Teleport { next: 0 }),
                other,
                lag,
                round: 0,
                report: None,
                aborted: false,
                normalized: None,
            }),
            _quota: quota,
        });
        let active = self
            .jobs
            .write()
            .map_err(poisoned)?
            .entry(job)
            .or_insert(worker)
            .clone();
        active.ready(&installation, &shard)
    }

    pub(crate) fn control(&self, job: u64, payload: &[u8]) -> Result<Bytes> {
        let command: Control = serde_json::from_slice(payload)?;
        let worker = self.lookup(job)?;
        if command.version != VERSION || command.rank != worker.shard.rank {
            return Err(invalid("wrong version or worker"));
        }
        let round = command.round;
        let scalar = match command.action {
            Action::Read(kind) => {
                return worker.read(Column {
                    version: VERSION,
                    job,
                    rank: command.rank,
                    round,
                    kind,
                });
            }
            Action::CommitRestore => worker.commit_restore(round)?,
            Action::Step { beta } => serde_json::to_vec(&worker.step(job, round, beta)?)?,
            Action::Normalize { norm } => {
                serde_json::to_vec(&worker.normalize(round, norm, false)?)?
            }
            Action::ScaleHits { inverse } => {
                serde_json::to_vec(&worker.normalize(round, inverse, true)?)?
            }
        };
        Payload::admit(scalar.into()).map(Payload::into_bytes)
    }
}

fn dangling(shard: &GraphPartitionShard, values: &[f32]) -> f64 {
    shard
        .local_out_weight_sums
        .iter()
        .zip(values)
        .filter(|(w, _)| **w <= 0.)
        .map(|(_, v)| f64::from(*v))
        .sum()
}

fn identity(shard: &GraphPartitionShard, kernel: &str, teleport: &[f32]) -> String {
    let mut h = Fingerprint::new("tg/pull-shard/v2");
    h.bytes(shard.snapshot.as_deref().unwrap_or_default().as_bytes());
    for item in [
        shard.rank,
        shard.world_size,
        shard.global_num_nodes,
        shard.start_node,
        shard.num_local_nodes,
    ] {
        h.number(item as u64);
    }
    h.bytes(kernel.as_bytes());
    h.bytes(bytemuck::cast_slice(&shard.in_indptr));
    h.bytes(bytemuck::cast_slice(&shard.in_local_or_mirror_srcs));
    h.bytes(bytemuck::cast_slice(&shard.in_norm_weights));
    h.bytes(bytemuck::cast_slice(&shard.in_raw_weights));
    h.bytes(bytemuck::cast_slice(&shard.local_out_weight_sums));
    h.bytes(bytemuck::cast_slice(&shard.mirror_gids));
    h.bytes(bytemuck::cast_slice(teleport));
    h.finish()
}

struct HubPlan {
    forward: Forward,
    exchange: Exchange,
}

struct Worker {
    installation: String,
    ready: Vec<u8>,
    shard: Arc<GraphPartitionShard>,
    exchange: Exchange,
    hub: Option<HubPlan>,
    kernel: BoundPull,
    checkpoint: bool,
    // Serializes mutations. Reads from other peers never take this mutex.
    writer: Mutex<()>,
    scores: RwLock<Scores>,
    _quota: Reservation,
}

struct Scores {
    pending: Option<Pending>,
    input: PullInput,
    lag: Option<Vec<f32>>,
    other: Vec<f32>,
    round: u32,
    report: Option<Report>,
    aborted: bool,
    normalized: Option<(u32, f64)>,
}

impl Scores {
    fn ensure_live(&self) -> Result<()> {
        if self.aborted {
            return Err(invalid("pull kernel failed, release this job"));
        }
        Ok(())
    }

    fn ensure_published(&self) -> Result<()> {
        self.ensure_live()?;
        if self.pending.is_some() {
            return Err(invalid("incomplete score upload"));
        }
        Ok(())
    }

    fn pending_norm(&self) -> bool {
        self.input.mode == PullStepMode::Eigenvector
            && self.report.is_some()
            && self.normalized.is_none()
    }
}

impl Worker {
    fn ready(&self, installation: &str, shard: &Arc<GraphPartitionShard>) -> Result<Vec<u8>> {
        let scores = self.scores.read().map_err(poisoned)?;
        scores.ensure_live()?;
        if self.installation != installation
            || !Arc::ptr_eq(shard, &self.shard)
            || scores.round != 0
        {
            return Err(invalid("conflicting or stale preparation"));
        }
        Ok(self.ready.clone())
    }

    // Even generations hold hubs, sent to owners of their destinations.
    // Odd generations hold authorities, sent back to owners of their sources.
    fn exchange_for(&self, generation: u32) -> &Exchange {
        if generation % 2 == 1
            && let Some(hub) = &self.hub
        {
            &hub.exchange
        } else {
            &self.exchange
        }
    }

    fn read(&self, column: Column) -> Result<Bytes> {
        let scores = self.scores.read().map_err(poisoned)?;
        scores.ensure_published()?;
        let current = column.round == scores.round && !scores.pending_norm();
        let complete_pair = current && column.round > 0 && column.round.is_multiple_of(2);
        let values = match &column.kind {
            Kind::Authorities(page) if self.hub.is_some() && complete_pair => {
                staging::copy(&scores.other[batch::page_range(self.shard.num_local_nodes, *page)?])?
            }
            Kind::Export(page) if current && (self.hub.is_none() || complete_pair) => {
                staging::copy(
                    &scores.input.owned_values
                        [batch::page_range(self.shard.num_local_nodes, *page)?],
                )?
            }
            Kind::Boundary {
                destination,
                slots,
                page,
            } => {
                let route = self
                    .exchange_for(column.round)
                    .routes
                    .outgoing
                    .get(destination)
                    .filter(|r| r.digest == *slots)
                    .ok_or_else(|| invalid("unknown destination or slot order"))?;
                let published = if current {
                    &scores.input.owned_values
                } else if scores.report.is_some()
                    && column.round.checked_add(1) == Some(scores.round)
                {
                    &scores.other
                } else {
                    return Err(invalid("unavailable mirror generation"));
                };
                staging::map(
                    route.indices[batch::page_range(route.indices.len(), *page)?]
                        .iter()
                        .map(|&i| published[i as usize]),
                )?
            }
            _ => return Err(invalid("unexpected column or unpublished generation")),
        };
        drop(scores);
        batch::encode_flight(&column, values).map(Payload::into_bytes)
    }

    fn step(&self, job: u64, round: u32, beta: f32) -> Result<Report> {
        let _guard = self.writer.lock().map_err(poisoned)?;
        {
            let s = self.scores.read().map_err(poisoned)?;
            s.ensure_published()?;
            if round == s.round
                && let Some(report) = s.report
                && s.input.beta_base.to_bits() == beta.to_bits()
            {
                return Ok(report);
            }
            if s.round.checked_add(1) != Some(round)
                || s.pending_norm()
                || !beta.is_finite()
                || (self.hub.is_some() && beta != 0.)
            {
                return Err(invalid("conflicting or out-of-order step"));
            }
        }
        let exchange = self.exchange_for(round - 1);
        // The writer guard serializes steps. Readers only borrow published
        // scores, so lend out the private scratch without holding the score
        // lock across RPCs. A failed page is overwritten on the next attempt.
        let mut mirrors = {
            let mut state = self.scores.write().map_err(poisoned)?;
            std::mem::take(&mut state.input.mirror_values)
        };
        let fetched = exchange.fetch(job, self.shard.rank, round, &mut mirrors);
        let mut state = self.scores.write().map_err(poisoned)?;
        state.input.mirror_values = mirrors;
        let traffic = fetched?;
        // The kernel reuses the older published generation as scratch.
        // On failure neither that buffer nor the new beta can be replayed.
        state.aborted = true;
        let Scores {
            input, other, lag, ..
        } = &mut *state;
        input.beta_base = beta;
        if let Some(prior) = lag {
            // Preserve r-2 until normalization computes the same-vector L1.
            std::mem::swap(prior, other);
        }
        let (l1, l2_sq, dangling) = if let Some(hub) = &self.hub
            && round.is_multiple_of(2)
        {
            (
                0.,
                hub.forward.run(&self.kernel, &self.shard, input, other)?,
                0.,
            )
        } else {
            self.kernel.run(&self.shard, input, other)?
        };
        let report = Report {
            l1,
            l2_sq,
            dangling,
            traffic,
        };
        std::mem::swap(&mut input.owned_values, other);
        state.round = round;
        state.report = Some(report);
        state.normalized = None;
        state.aborted = false;
        Ok(report)
    }

    fn normalize(&self, round: u32, norm: f32, scale_hits: bool) -> Result<f64> {
        let _guard = self.writer.lock().map_err(poisoned)?;
        let mut state = self.scores.write().map_err(poisoned)?;
        state.ensure_published()?;
        if round != state.round
            || self.hub.is_some() != scale_hits
            || state.input.mode != PullStepMode::Eigenvector
            || state.report.is_none()
            || norm < 0.
            || !norm.is_finite()
        {
            return Err(invalid("unexpected normalization"));
        }
        if let Some((prior, l1)) = state.normalized {
            return if norm.to_bits() == prior {
                Ok(l1)
            } else {
                Err(invalid("conflicting norm"))
            };
        }
        state.aborted = true;
        let Scores {
            input, other, lag, ..
        } = &mut *state;
        let l1 = if let Some(prior) = lag {
            hits::scale(&mut input.owned_values, prior, norm)?
        } else {
            let mut diff = 0.;
            for (x, old) in input.owned_values.iter_mut().zip(other.iter()) {
                if norm > 0. {
                    *x /= norm;
                }
                diff += f64::from((*x - *old).abs());
            }
            if !diff.is_finite() {
                return Err(invalid("non-finite normalized pull result"));
            }
            diff
        };
        state.aborted = false;
        state.normalized = Some((norm.to_bits(), l1));
        Ok(l1)
    }
}
