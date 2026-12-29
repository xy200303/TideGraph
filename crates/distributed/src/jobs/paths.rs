//! The controller routes nonempty batch receipts and reduces activity.
//! Vertex IDs and distances cross the controller only in the final export.
use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::fanout_peers;
use crate::{
    PullStats,
    memory::reserve,
    ops::paths::{Action, Algorithm, Notice, Report, Request, Spec, Values, Worker, invalid},
    ops::rank::{PAGE_ROWS, page_range},
    protocol::OP_PATHS,
};
use rayon::prelude::*;
use tg_core::{Error, Result};
use tg_model::GraphView;

impl DistributedClusterPlugin {
    pub(crate) fn run_paths<T>(
        &self,
        g: &GraphView<'_>,
        source: u32,
        algorithm: Algorithm,
        convert: fn(u32) -> T,
    ) -> Result<Vec<T>> {
        let nodes = g.num_nodes();
        if source as usize >= nodes || nodes > u32::MAX as usize {
            return Err(invalid("source or graph size out of range"));
        }
        let world = self.world_size();
        let mut spec = Spec {
            job: 0,
            algorithm,
            source,
            nodes,
            world,
            snapshot: None,
        };
        let (result, stats) = match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                spec.snapshot = shards.first().and_then(|s| s.snapshot.clone());
                let workers = shards
                    .par_iter()
                    .map(|s| Worker::local(s, local_engine, spec.clone()))
                    .collect::<Result<Vec<_>>>()?;
                execute(
                    g,
                    &spec,
                    convert,
                    |round| {
                        workers
                            .par_iter()
                            .zip(&shards)
                            .map(|(w, s)| w.produce(s, round))
                            .collect()
                    },
                    |round, incoming| {
                        workers
                            .par_iter()
                            .zip(incoming)
                            .map(|(w, items)| w.consume(round, items, Some(&workers)))
                            .collect()
                    },
                    |rank, round, page, _| workers[rank].export(round, page),
                )?
            }
            ClusterMode::TcpPeers { pool } => {
                let (job, _guard, metas) = self.install_tcp_shards(pool, g)?;
                spec.job = job;
                spec.snapshot = metas.first().and_then(|m| m.snapshot.clone());
                let call = |rank, req: &Request| {
                    pool.call(
                        rank,
                        OP_PATHS,
                        job,
                        req.body()?,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )
                };
                fanout_peers(world, |rank| {
                    let meta = &metas[rank];
                    meta.check(job, rank, world, nodes)?;
                    if meta.snapshot != spec.snapshot {
                        return Err(invalid("partition snapshot mismatch"));
                    }
                    let owners = meta
                        .owners
                        .iter()
                        .map(|&owner| (owner, pool.peers()[owner].clone()))
                        .collect();
                    let req = Request::new(&spec, rank, 0, Action::Prepare(owners));
                    if !call(rank, &req)?.is_empty() {
                        return Err(invalid("unexpected prepare reply"));
                    }
                    Ok(())
                })?;
                execute(
                    g,
                    &spec,
                    convert,
                    |round| {
                        fanout_peers(world, |rank| {
                            let req = Request::new(&spec, rank, round, Action::Produce);
                            req.report(call(rank, &req)?)
                        })
                    },
                    |round, incoming| {
                        fanout_peers(world, |rank| {
                            let req = Request::new(
                                &spec,
                                rank,
                                round,
                                Action::Consume(incoming[rank].clone()),
                            );
                            req.report(call(rank, &req)?)
                        })
                    },
                    |rank, round, page, rows| {
                        let req = Request::new(&spec, rank, round, Action::Export(page));
                        req.decode(call(rank, &req)?, rows)
                    },
                )?
            }
        };
        self.pull_stats
            .lock()
            .map_err(|_| Error::Internal("path stats lock".into()))?
            .merge(stats);
        Ok(result)
    }
}

fn execute<T>(
    g: &GraphView<'_>,
    spec: &Spec,
    convert: fn(u32) -> T,
    produce: impl Fn(u32) -> Result<Vec<Vec<Notice>>>,
    consume: impl Fn(u32, &[Vec<Notice>]) -> Result<Vec<Report>>,
    export: impl Fn(usize, u32, usize, usize) -> Result<Values>,
) -> Result<(Vec<T>, PullStats)> {
    let mut stats = PullStats::default();
    let mut incoming = vec![Vec::new(); spec.world];
    let width = spec.nodes.div_ceil(spec.world);
    let owned = |rank: usize| width.min(spec.nodes.saturating_sub(rank.saturating_mul(width)));
    let mut round = 0;
    loop {
        if round as usize >= spec.nodes {
            return Err(invalid("traversal failed to converge"));
        }
        round += 1;
        incoming.iter_mut().for_each(Vec::clear);
        let notices = produce(round)?;
        if notices.len() != spec.world {
            return Err(invalid("missing sender"));
        }
        for (rank, groups) in notices.into_iter().enumerate() {
            if !groups.windows(2).all(|p| p[0].to < p[1].to) {
                return Err(invalid("duplicate or unordered group"));
            }
            for item in groups {
                if item.from != rank
                    || item.to == rank
                    || item.to >= spec.world
                    || item.rows == 0
                    || item.rows > owned(item.to)
                    || item.digest.len() != 64
                {
                    return Err(invalid("bad destination group"));
                }
                incoming[item.to].push(item);
            }
        }
        let reports = consume(round, &incoming)?;
        if reports.len() != spec.world {
            return Err(invalid("missing owner"));
        }
        let mut active = false;
        for (rank, report) in reports.into_iter().enumerate() {
            let batches = incoming[rank]
                .iter()
                .map(|n| n.rows.div_ceil(PAGE_ROWS) as u64)
                .sum::<u64>();
            let bytes = incoming[rank]
                .iter()
                .map(|n| n.rows as u64 * spec.algorithm.row_bytes() as u64)
                .sum::<u64>();
            if report.active > owned(rank)
                || report.stats.boundary_batches != batches
                || report.stats.boundary_value_bytes != bytes
            {
                return Err(invalid("invalid activity or traffic report"));
            }
            active |= report.active > 0;
            stats.merge(report.stats);
        }
        if !active {
            break;
        }
    }
    stats.rounds = u64::from(round);
    let _output = g.resource_budget().reserve_output::<u32>(spec.nodes)?;
    let _scratch = reserve(4 * width.min(PAGE_ROWS))?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(spec.nodes)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    output.resize_with(spec.nodes, || convert(0));
    for (rank, part) in output.chunks_mut(width).enumerate() {
        for page in 0..part.len().div_ceil(PAGE_ROWS) {
            let range = page_range(part.len(), page)?;
            let data = export(rank, round, page, range.len())?;
            data.copy_into(&mut part[range], convert, spec.nodes)?;
        }
    }
    stats.result_bytes = 4 * spec.nodes as u64;
    Ok((output, stats))
}
