//! Two worker barriers. The coordinator reduces paged final counts and
//! verifies the independent sum of each worker's triangle contributions.
use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::{fanout_peers, symmetric_peers};
use crate::{
    PullStats,
    ops::rank::{PAGE_ROWS, page_range},
    ops::triangles::{Action, Export, Report, Request, Worker},
    protocol::OP_TRIANGLES,
};
use rayon::prelude::*;
use tg_backend::{TriangleResult, symmetric::column, triangles::summary};
use tg_core::{Error, Result};
use tg_model::GraphView;

impl DistributedClusterPlugin {
    pub(crate) fn run_triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        let n = g.num_nodes();
        let budget = g.resource_budget();
        let output = budget.reserve_output::<[u32; 3]>(n)?;
        if n == 0 {
            return summary(Vec::new(), &[], output);
        }
        let _degrees = budget.reserve_output::<u32>(n)?;
        let mut run = Run {
            degrees: column(n, 0u32)?,
            counts: column(n, 0u64)?,
            stats: PullStats::default(),
            total: 0,
        };
        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let workers = self
                    .build_inproc_shards(g)?
                    .into_par_iter()
                    .map(|s| Worker::local(&s, local_engine))
                    .collect::<Result<Vec<_>>>()?;
                run.execute(
                    workers.iter().map(Worker::shape),
                    |count| {
                        workers
                            .par_iter()
                            .map(|w| {
                                if count {
                                    w.count(Some(&workers))
                                } else {
                                    w.orient(Some(&workers))
                                }
                            })
                            .collect()
                    },
                    |rank, mirror, page, _| workers[rank].export(mirror, page),
                )?;
            }
            ClusterMode::TcpPeers { pool } => {
                let (job, _guard, metas) = self.install_tcp_shards(pool, g)?;
                let adjacent = symmetric_peers(&metas, job, pool.len(), n)?;
                let call = |rank, req: &Request| {
                    pool.call(
                        rank,
                        OP_TRIANGLES,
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
                    let req = Request::new(job, rank, Action::Prepare { owners });
                    if !call(rank, &req)?.is_empty() {
                        return Err(Error::InvalidArgument(
                            "unexpected triangle setup response".into(),
                        ));
                    }
                    Ok(())
                })?;
                run.execute(
                    metas.iter().map(|m| (m.start_node, m.num_local_nodes)),
                    |count| {
                        fanout_peers(pool.len(), |rank| {
                            let req = Request::new(
                                job,
                                rank,
                                if count { Action::Count } else { Action::Orient },
                            );
                            req.report(call(rank, &req)?)
                        })
                    },
                    |rank, mirror, page, rows| {
                        let req = Request::new(job, rank, Action::Export { mirror, page });
                        req.receive(call(rank, &req)?, rows)
                    },
                )?;
            }
        }
        let result = summary(run.counts, &run.degrees, output)?;
        if run.total != u128::from(result.total_triangles) {
            return Err(Error::InvalidArgument("inconsistent triangle total".into()));
        }
        self.pull_stats
            .lock()
            .map_err(|_| Error::Internal("triangle stats lock".into()))?
            .merge(run.stats);
        Ok(result)
    }
}

struct Run {
    degrees: Vec<u32>,
    counts: Vec<u64>,
    total: u128,
    stats: PullStats,
}

impl Run {
    fn execute(
        &mut self,
        parts: impl ExactSizeIterator<Item = (usize, usize)>,
        phase: impl Fn(bool) -> Result<Vec<Report>>,
        read: impl Fn(usize, bool, usize, usize) -> Result<Export>,
    ) -> Result<()> {
        for report in phase(false)? {
            self.stats.merge(report.stats);
        }
        let reports = phase(true)?;
        if reports.len() != parts.len() {
            return Err(Error::InvalidArgument("missing triangle reports".into()));
        }
        self.stats.rounds = 2;
        let n = self.counts.len();
        let _scratch = crate::memory::reserve(12 * n.min(PAGE_ROWS))?;
        for (rank, ((start, m), report)) in parts.zip(reports).enumerate() {
            self.stats.merge(report.stats);
            if report.increments > n - m {
                return Err(Error::InvalidArgument("too many mirror counts".into()));
            }
            let mut sum = 0u128;
            let mut previous = None;
            for (mirror, rows) in [(false, m), (true, report.increments)] {
                for page in 0..rows.div_ceil(PAGE_ROWS) {
                    let range = page_range(rows, page)?;
                    let data = read(rank, mirror, page, range.len())?;
                    self.stats.result_bytes += 12 * range.len() as u64;
                    for ((i, &key), &count) in range
                        .zip(data.keys.values().iter())
                        .zip(data.counts.values().iter())
                    {
                        if key as usize >= n {
                            return Err(Error::InvalidArgument(
                                "triangle key outside snapshot".into(),
                            ));
                        }
                        let id = if mirror {
                            if previous.is_some_and(|x| x >= key)
                                || count == 0
                                || (start..start + m).contains(&(key as usize))
                            {
                                return Err(Error::InvalidArgument(
                                    "invalid mirror contribution".into(),
                                ));
                            }
                            previous = Some(key);
                            key as usize
                        } else {
                            self.degrees[start + i] = key;
                            start + i
                        };
                        self.counts[id] = self.counts[id].checked_add(count).ok_or_else(|| {
                            Error::InvalidArgument("triangle count overflow".into())
                        })?;
                        sum += u128::from(count);
                    }
                }
            }
            if sum != 3 * u128::from(report.total) {
                return Err(Error::InvalidArgument(
                    "incomplete triangle contributions".into(),
                ));
            }
            self.total += u128::from(report.total);
        }
        Ok(())
    }
}
