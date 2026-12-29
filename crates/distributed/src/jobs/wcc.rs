//! One concurrent fan-out after installation. Each worker transfers at
//! most one 65,536-slot result page at a time. Across all workers, N
//! owned nodes and M mirror copies cost 4*N + 8*M raw value bytes.
//! There is no global label broadcast or iteration over network diameter.
use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::fanout_peers;
use crate::ops::wcc::{Request, WccStats, forest, merge, singleton};
use crate::protocol::OP_WCC_FOREST;
use rayon::prelude::*;
use std::sync::Mutex;
use tg_core::{Error, Result};
use tg_model::GraphView;

fn poisoned() -> Error {
    Error::Internal("WCC coordinator lock".into())
}

impl DistributedClusterPlugin {
    pub(crate) fn run_wcc(&self, graph: &GraphView<'_>) -> Result<Vec<u32>> {
        let n = graph.num_nodes();
        if n == 0 {
            return Ok(Vec::new());
        }
        // The facade has already reserved this entire output. Reuse it
        // as the merge forest. No per-worker global column is retained.
        let parents = Mutex::new(singleton(n)?);
        let parts = match &self.mode {
            ClusterMode::InProc { local_engine, .. } => self
                .build_inproc_shards(graph)?
                .into_par_iter()
                .map(|shard| {
                    let part = forest(&shard, local_engine)?;
                    let mut data = parents.lock().map_err(|_| poisoned())?;
                    merge(
                        &mut data,
                        shard.start_node,
                        shard.num_local_nodes,
                        0,
                        part.leaders.values(),
                        &shard.mirror_gids,
                    )?;
                    Ok(WccStats {
                        partitions: 1,
                        owned_nodes: shard.num_local_nodes as u64,
                        mirror_nodes: shard.mirror_gids.len() as u64,
                        ..Default::default()
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            ClusterMode::TcpPeers { pool } => {
                let (job, _guard, metas) = self.install_tcp_shards(pool, graph)?;
                fanout_peers(pool.len(), |rank| {
                    let meta = &metas[rank];
                    meta.check(job, rank, pool.len(), n)?;
                    let mut req = Request::new(job, rank);
                    let mut mirrors = None;
                    let mut pages = 0;
                    loop {
                        let reply = pool.call(
                            rank,
                            OP_WCC_FOREST,
                            job,
                            req.body()?,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        pages += 1;
                        if req.receive(meta, &mut mirrors, reply, &parents)? {
                            break;
                        }
                    }
                    let owned = meta.num_local_nodes as u64;
                    let mirrors =
                        mirrors.ok_or_else(|| Error::Internal("missing WCC page".into()))? as u64;
                    Ok(WccStats {
                        partitions: 1,
                        owned_nodes: owned,
                        mirror_nodes: mirrors,
                        result_pages: pages,
                        value_bytes: 4 * owned + 8 * mirrors,
                    })
                })?
            }
        };
        let mut labels = parents.into_inner().map_err(|_| poisoned())?;
        tg_backend::wcc::compact(&mut labels, &Default::default())?;
        let mut total = self.wcc_stats.lock().map_err(|_| poisoned())?;
        for part in parts {
            total.add(part);
        }
        Ok(labels)
    }
}
