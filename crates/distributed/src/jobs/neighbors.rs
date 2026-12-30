//! No vertex column in the step command. Each phase reduces scalar
//! reports. Final columns are consumed in partition order, one page at a time.
use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::{fanout_peers, symmetric_peers};
use crate::{
    PullStats,
    ops::neighbors::{Action, Algorithm, Report, Request, Values, Worker},
    ops::rank::{PAGE_ROWS, page_range},
    protocol::OP_NEIGHBORS,
};
use rayon::prelude::*;
use tg_backend::CommunityResult;
use tg_core::{Error, Result};
use tg_model::GraphView;

impl DistributedClusterPlugin {
    pub(crate) fn run_neighbors(
        &self,
        g: &GraphView<'_>,
        algorithm: Algorithm,
        limit: u32,
    ) -> Result<CommunityResult> {
        let n = g.num_nodes();
        let output = g.resource_budget().reserve_output::<u32>(n)?;
        let mut result = CommunityResult {
            labels: output.into_buffer(crate::memory::id_column(n)?)?,
            num_communities: 0,
            modularity: 0.,
        };
        if n == 0 {
            return Ok(result);
        }
        let mut run = Run {
            algorithm,
            limit,
            result: &mut result,
            stats: PullStats::default(),
        };
        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let workers = self
                    .build_inproc_shards(g)?
                    .into_par_iter()
                    .map(|s| Worker::new(&s, local_engine, 0, algorithm, g.is_directed(), None))
                    .collect::<Result<Vec<_>>>()?;
                run.execute(
                    workers.iter().map(Worker::shape),
                    |round, score| {
                        workers
                            .par_iter()
                            .map(|w| w.advance(round, score, Some(&workers)))
                            .collect()
                    },
                    |rank, round, page, _| workers[rank].export(round, page),
                )?;
            }
            ClusterMode::TcpPeers { pool } => {
                let (job, _guard, metas) = self.install_tcp_shards(pool, g)?;
                let adjacent = symmetric_peers(&metas, job, pool.len(), n)?;
                let call = |rank, req: &Request| {
                    pool.call(
                        rank,
                        OP_NEIGHBORS,
                        job,
                        req.body()?,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )
                };
                fanout_peers(pool.len(), |rank| {
                    let owners = adjacent[rank]
                        .iter()
                        .map(|&id| (id, pool.peers()[id].clone()))
                        .collect();
                    let req = Request::new(
                        job,
                        rank,
                        algorithm,
                        0,
                        Action::Prepare {
                            directed: g.is_directed(),
                            owners,
                        },
                    );
                    if !call(rank, &req)?.is_empty() {
                        return Err(Error::InvalidArgument(
                            "unexpected neighbor setup reply".into(),
                        ));
                    }
                    Ok(())
                })?;
                run.execute(
                    metas.iter().map(|m| (m.start_node, m.num_local_nodes)),
                    |round, score| {
                        fanout_peers(pool.len(), |rank| {
                            let req = Request::new(
                                job,
                                rank,
                                algorithm,
                                round,
                                if score { Action::Score } else { Action::Step },
                            );
                            req.report(call(rank, &req)?)
                        })
                    },
                    |rank, round, page, rows| {
                        let req =
                            Request::new(job, rank, algorithm, round, Action::Export { page });
                        req.receive(call(rank, &req)?, rows, n)
                    },
                )?;
            }
        }
        self.pull_stats
            .lock()
            .map_err(|_| Error::Internal("neighbor stats lock".into()))?
            .merge(run.stats);
        Ok(result)
    }
}

struct Run<'a> {
    algorithm: Algorithm,
    limit: u32,
    result: &'a mut CommunityResult,
    stats: PullStats,
}
impl Run<'_> {
    fn execute(
        &mut self,
        parts: impl Iterator<Item = (usize, usize)>,
        advance: impl Fn(u32, bool) -> Result<Vec<Report>>,
        export: impl Fn(usize, u32, usize, usize) -> Result<Values>,
    ) -> Result<()> {
        let labels = &mut self.result.labels;
        let weighted = self.algorithm == Algorithm::Labels;
        let mut round = 0;
        loop {
            round += 1;
            let mut changed = false;
            for report in advance(round, false)? {
                self.stats.merge(report.stats);
                changed |= report.changed > 0;
            }
            self.stats.rounds += 1;
            if !changed || round == self.limit {
                break;
            }
        }
        // Scoring needs the final generation even after a one-round run.
        let mut internal = 0.;
        if weighted {
            for report in advance(round, true)? {
                self.stats.merge(report.stats);
                internal += report.internal;
            }
        }
        let count = if weighted { labels.len() } else { 0 };
        let _scratch = crate::memory::reserve(
            count
                .saturating_mul(8)
                .saturating_add(PAGE_ROWS.min(labels.len()) * if weighted { 12 } else { 4 }),
        )?;
        let mut strength = Vec::new();
        strength
            .try_reserve_exact(count)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        strength.resize(count, 0f64);
        for (rank, (start, owned)) in parts.enumerate() {
            for page in 0..owned.div_ceil(PAGE_ROWS) {
                let range = page_range(owned, page)?;
                let data = export(rank, round, page, range.len())?;
                let out = &mut labels[start + range.start..start + range.end];
                out.copy_from_slice(data.values.values());
                if let Some(weights) = data.strength {
                    for (&label, &w) in out.iter().zip(weights.values().iter()) {
                        strength[label as usize] += w;
                    }
                }
                self.stats.result_bytes += out.len() as u64 * if weighted { 12 } else { 4 };
            }
        }
        if weighted {
            let total = strength.iter().sum::<f64>();
            if total > 0. {
                self.result.modularity =
                    internal / total - strength.iter().map(|s| (s / total).powi(2)).sum::<f64>();
            }
            drop(strength);
            // Compact in global first-occurrence order under the same grant.
            let mut map = crate::memory::id_column(count)?;
            map.fill(u32::MAX);
            for label in labels {
                let id = &mut map[*label as usize];
                if *id == u32::MAX {
                    *id = self.result.num_communities as u32;
                    self.result.num_communities += 1;
                }
                *label = *id;
            }
        }
        Ok(())
    }
}
