//! The controller sends one scalar step command per worker. Mirror scores
//! never transit the controller. Checkpoints stream owner pages in rank order.
//! Only requested final outputs are gathered. See TRAFFIC_MODEL_REMOTE_PULL.
use bytes::Bytes;
use std::{
    path::Path,
    sync::{Mutex, atomic::AtomicU64},
};
use tg_backend::{HitsResult, PageRankResult};
use tg_core::{Result, artifact::Fingerprint};

use super::{
    Action, Column, Control, Kind, PullStats, PullStepMode, Ready, Report, VERSION, batch,
    checkpoint::Checkpoint, hits, invalid, reserve,
};
use crate::{
    cluster::fanout_peers,
    protocol::{OP_PULL_COLUMN, OP_PULL_CONTROL, Payload, PeerConnectionPool, ShardMeta},
};

pub(crate) struct Job<'a> {
    pub pool: &'a PeerConnectionPool,
    pub job_id: u64,
    pub metas: &'a [ShardMeta],
    pub n: usize,
    pub max_iters: u32,
    pub tol: f32,
    pub tx: &'a AtomicU64,
    pub rx: &'a AtomicU64,
    pub messages: &'a AtomicU64,
    pub stats: &'a Mutex<PullStats>,
}

pub(crate) struct PullSpec<'a> {
    pub mode: PullStepMode,
    pub teleport: Option<&'a super::Seeds>,
    pub alpha: f32,
    pub beta_param: f32,
    pub checkpoint_dir: Option<&'a Path>,
    pub checkpoint_interval: u32,
}

#[derive(Clone, Copy)]
enum Preparation<'a> {
    Single(&'a PullSpec<'a>),
    Hits,
}

// A deterministic pairwise tree avoids order changes from RPC completion.
pub(super) fn reduce(items: &[Report]) -> Report {
    match items {
        [] => Report::default(),
        [single] => *single,
        _ => {
            let (left, right) = items.split_at(items.len() / 2);
            let (mut sum, other) = if items.len() >= 16 {
                rayon::join(|| reduce(left), || reduce(right))
            } else {
                (reduce(left), reduce(right))
            };
            sum.l1 += other.l1;
            sum.l2_sq += other.l2_sq;
            sum.dangling += other.dangling;
            sum.traffic.merge(other.traffic);
            sum
        }
    }
}

impl Job<'_> {
    fn record(&self, delta: PullStats) {
        self.stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .merge(delta);
    }

    fn send(&self, rank: usize, op: u32, payload: Payload) -> Result<Bytes> {
        self.pool.call_prepared(
            rank,
            op,
            self.job_id,
            payload,
            self.tx,
            self.rx,
            self.messages,
        )
    }

    fn command(&self, rank: usize, round: u32, action: Action) -> Result<Bytes> {
        self.send(
            rank,
            OP_PULL_CONTROL,
            Payload::admit(
                serde_json::to_vec(&Control {
                    version: VERSION,
                    rank,
                    round,
                    action,
                })?
                .into(),
            )?,
        )
    }

    fn column(&self, rank: usize, round: u32, kind: Kind) -> Column {
        Column {
            version: VERSION,
            job: self.job_id,
            rank,
            round,
            kind,
        }
    }

    fn prepare(&self, plan: Preparation<'_>) -> Result<Vec<Ready>> {
        let world = self.metas.len();
        let mut reverse = vec![Vec::new(); world];
        for (rank, m) in self.metas.iter().enumerate() {
            m.check(self.job_id, rank, world, self.n)?;
            if matches!(plan, Preparation::Hits) {
                for &source in &m.owners {
                    reverse[source].push(rank);
                }
            }
        }
        let prepare = |rank: usize| {
            let m = &self.metas[rank];
            let address = |&r: &usize| (r, self.pool.peers()[r].clone());
            let owners = m.owners.iter().map(address).collect();
            let (kind, seeds) = match plan {
                Preparation::Hits => (
                    Kind::PrepareHits {
                        owners,
                        hub_owners: reverse[rank].iter().map(address).collect(),
                    },
                    None,
                ),
                Preparation::Single(spec) => (
                    Kind::Prepare {
                        mode: spec.mode,
                        alpha: spec.alpha,
                        personalized: spec.teleport.is_some(),
                        checkpoint: spec.checkpoint_dir.is_some(),
                        owners,
                    },
                    spec.teleport,
                ),
            };
            let request = batch::encode_flight(&self.column(rank, 0, kind), Vec::new())?;
            let mut reply = self.send(rank, OP_PULL_COLUMN, request)?;
            if let Some(seeds) = seeds {
                for page in 0..m.num_local_nodes.div_ceil(batch::PAGE_ROWS).max(1) {
                    if !reply.is_empty() {
                        return Err(invalid("early PPR acknowledgement"));
                    }
                    let range = batch::page_range(m.num_local_nodes, page)?;
                    let _quota = reserve(range.len() * size_of::<f32>())?;
                    let weights = seeds.weights(m.start_node + range.start, range.len())?;
                    let column = self.column(rank, 0, Kind::Teleport(page));
                    reply = self.send(
                        rank,
                        OP_PULL_COLUMN,
                        batch::encode_flight(&column, weights)?,
                    )?;
                }
            }
            Ok(serde_json::from_slice::<Ready>(&reply)?)
        };
        // Limit concurrent encoders while preserving rank order.
        let mut all = Vec::with_capacity(world);
        for start in (0..world).step_by(8) {
            all.extend(fanout_peers((world - start).min(8), |i| {
                prepare(start + i)
            })?);
        }
        Ok(all)
    }

    fn prepare_pull(&self, spec: &PullSpec<'_>) -> Result<(Option<Checkpoint>, f64)> {
        let ready = self.prepare(Preparation::Single(spec))?;
        if spec.teleport.is_some() {
            self.record(PullStats {
                teleport_pages: self
                    .metas
                    .iter()
                    .map(|m| m.num_local_nodes.div_ceil(batch::PAGE_ROWS).max(1) as u64)
                    .sum(),
                teleport_bytes: self.n as u64 * 4,
                ..PullStats::default()
            });
        }
        let dangling = ready.iter().map(|m| m.dangling).sum();
        let Some(dir) = spec.checkpoint_dir else {
            return Ok((None, dangling));
        };
        let mut h = Fingerprint::new("tg/distributed-pull");
        h.number(u64::from(VERSION));
        h.bytes(&serde_json::to_vec(&spec.mode)?);
        h.number(u64::from(spec.alpha.to_bits()));
        h.number(u64::from(spec.beta_param.to_bits()));
        h.number(u64::from(self.tol.to_bits()));
        h.number(spec.teleport.is_some() as u64);
        for report in ready {
            h.bytes(
                report
                    .identity
                    .ok_or_else(|| invalid("missing partition identity"))?
                    .as_bytes(),
            );
        }
        Ok((
            Some(Checkpoint::new(dir, h.finish(), self.n, self.metas.len())?),
            dangling,
        ))
    }

    fn restore(&self, checkpoint: &Checkpoint) -> Result<Option<(u32, f64)>> {
        let Some(round) = checkpoint.load(self.max_iters, |generation, page, values| {
            let column = self.column(page.rank, generation, Kind::Restore(page.index));
            let request = batch::encode_array(&column, values)?;
            if !self.send(page.rank, OP_PULL_COLUMN, request)?.is_empty() {
                return Err(invalid("unexpected restore page response"));
            }
            Ok(())
        })?
        else {
            return Ok(None);
        };
        // All pages and the final digest passed. A failed commit aborts the
        // whole job before the first step and its guard releases every peer.
        let parts = fanout_peers(self.metas.len(), |rank| {
            let reply = self.command(rank, round, Action::CommitRestore)?;
            Ok(serde_json::from_slice::<f64>(&reply)?)
        })?;
        self.record(PullStats {
            restored_pages: checkpoint.page_count(),
            restored_bytes: self.n as u64 * 4,
            ..PullStats::default()
        });
        Ok(Some((round, parts.into_iter().sum())))
    }

    fn fetch_page(
        &self,
        rank: usize,
        round: u32,
        kind: Kind,
        rows: usize,
    ) -> Result<arrow_array::Float32Array> {
        let bytes = self.command(rank, round, Action::Read(kind.clone()))?;
        batch::receive(bytes, &self.column(rank, round, kind), rows)
    }

    fn gather(&self, round: u32, kind: fn(usize) -> Kind) -> Result<Vec<f32>> {
        let mut result = Vec::with_capacity(self.n);
        for (rank, m) in self.metas.iter().enumerate() {
            for page in 0..m.num_local_nodes.div_ceil(batch::PAGE_ROWS).max(1) {
                let rows = batch::page_range(m.num_local_nodes, page)?.len();
                let part = self.fetch_page(rank, round, kind(page), rows)?;
                result.extend_from_slice(part.values());
            }
        }
        Ok(result)
    }

    fn step(&self, round: u32, beta: f32) -> Result<Report> {
        let reports = fanout_peers(self.metas.len(), |rank| {
            let bytes = self.command(rank, round, Action::Step { beta })?;
            Ok(serde_json::from_slice::<Report>(&bytes)?)
        })?;
        Ok(reduce(&reports))
    }

    fn normalize(&self, round: u32, action: Action) -> Result<f64> {
        let normalized = fanout_peers(self.metas.len(), |rank| {
            let bytes = self.command(rank, round, action.clone())?;
            Ok(Report {
                l1: serde_json::from_slice(&bytes)?,
                ..Report::default()
            })
        })?;
        Ok(reduce(&normalized).l1)
    }

    // Only the final two columns visit the coordinator. Each iteration has
    // two owner exchanges and two scalar reductions (TRAFFIC_MODEL_REMOTE_HITS).
    pub(crate) fn execute_hits(&self) -> Result<HitsResult> {
        let _ = crate::TRAFFIC_MODEL_REMOTE_HITS;
        if self.pool.len() != self.metas.len() || self.metas.is_empty() || self.n == 0 {
            return Err(invalid("invalid HITS job"));
        }
        let mut quota = reserve(
            self.n
                .saturating_mul(16)
                .saturating_add(self.metas.len().saturating_mul(65536)),
        )?;
        self.prepare(Preparation::Hits)?;
        let (iterations, residual_l1) =
            hits::iterate(self.stats, self.max_iters, self.tol, |generation| {
                let mut report = self.step(generation, 0.)?;
                let inverse = hits::inverse(report.l2_sq)?;
                report.l1 = self.normalize(generation, Action::ScaleHits { inverse })?;
                Ok(report)
            })?;
        let hubs = self.gather(iterations * 2, Kind::Export)?;
        let authorities = self.gather(iterations * 2, Kind::Authorities)?;
        self.record(PullStats {
            result_bytes: self.n as u64 * 8,
            ..PullStats::default()
        });
        Ok(HitsResult {
            hubs: quota.take_buffer(hubs)?,
            authorities: quota.take_buffer(authorities)?,
            iterations,
            residual_l1,
        })
    }

    pub(crate) fn execute_pull(&self, spec: PullSpec<'_>) -> Result<PageRankResult> {
        let _ = crate::TRAFFIC_MODEL_REMOTE_PULL;
        if self.n == 0
            || self.pool.len() != self.metas.len()
            || self.metas.is_empty()
            || (spec.teleport.is_some() && spec.mode != PullStepMode::PageRank)
            || spec.checkpoint_interval == 0
        {
            return Err(invalid("invalid pull dimensions"));
        }
        // One final output, one receive alignment buffer and per-peer
        // metadata. Checkpoint I/O and personalization are admitted by page.
        let mut quota = reserve(
            self.n
                .saturating_mul(size_of::<f32>())
                .saturating_add(batch::max_encoded_bytes(self.n.min(batch::PAGE_ROWS)))
                .saturating_add(self.metas.len().saturating_mul(65536)),
        )?;
        let (checkpoint, mut dangling) = self.prepare_pull(&spec)?;
        let mut iterations = 0;
        if let Some(cp) = &checkpoint
            && let Some((round, restored_dangling)) = self.restore(cp)?
        {
            dangling = restored_dangling;
            iterations = round;
        }
        let mut residual_l1 = 0.;
        let mut result = None;
        while iterations < self.max_iters {
            iterations += 1;
            let beta = super::base(
                spec.mode,
                spec.alpha,
                spec.beta_param,
                spec.teleport.is_some(),
                self.n,
                dangling,
            );
            let mut report = self.step(iterations, beta)?;
            if spec.mode == PullStepMode::Eigenvector {
                report.l1 = self.normalize(
                    iterations,
                    Action::Normalize {
                        norm: report.norm()?,
                    },
                )?;
            }
            report.traffic.rounds = 1;
            self.record(report.traffic);
            residual_l1 = report.l1 as f32;
            dangling = report.dangling;
            if residual_l1 <= self.tol {
                break;
            }
            if let Some(cp) = &checkpoint
                && iterations.is_multiple_of(spec.checkpoint_interval)
            {
                if iterations == self.max_iters {
                    result = Some(Vec::with_capacity(self.n));
                }
                cp.save(iterations, |page| {
                    let part = self.fetch_page(
                        page.rank,
                        iterations,
                        Kind::Export(page.index),
                        page.rows,
                    )?;
                    if let Some(scores) = &mut result {
                        scores.extend_from_slice(part.values());
                    }
                    Ok(part)
                })?;
                self.record(PullStats {
                    checkpoint_pages: cp.page_count(),
                    checkpoint_bytes: self.n as u64 * 4,
                    ..PullStats::default()
                });
            }
        }
        let scores = if let Some(scores) = result {
            scores
        } else {
            let scores = self.gather(iterations, Kind::Export)?;
            self.record(PullStats {
                result_bytes: self.n as u64 * 4,
                ..PullStats::default()
            });
            scores
        };
        if iterations != 0
            && residual_l1 <= self.tol
            && let Some(cp) = checkpoint
        {
            cp.clear()?;
        }
        Ok(PageRankResult {
            scores: quota.take_buffer(scores)?,
            iterations,
            residual_l1,
        })
    }
}
