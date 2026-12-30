//! A sampler owns an immutable remote installation across batches. Group
//! sorted roots by owner, then page even a single long row. Sampling is
//! deterministic because the normal count/draw passes see the same order.
use crate::{
    cluster::{ClusterHandle, ClusterMode, DistributedClusterPlugin},
    coordinator::RemoteJobGuard,
    partitioner::GraphPartitionShard,
    protocol::{OP_SAMPLE_ROWS, Payload, ipc, lists},
};
use arrow_array::{Float32Array, UInt32Array};
use arrow_schema::DataType;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tg_core::{Error, Result};
use tg_runtime::{Graph, NeighborSampler, RemoteNeighborRows, SampleDirection, SampleOptions};

const ROOTS: usize = 128;
const EDGES: usize = 4096;
const KEY: &str = "tg.neighbor-rows";
const HEADER: usize = 8192;
const COLUMNS: ipc::Layout = &[
    ("root_index", DataType::UInt32),
    ("neighbor", DataType::UInt32),
    ("weight", DataType::Float32),
];

fn invalid() -> Error {
    Error::InvalidArgument("invalid neighbor page or owner".into())
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Query {
    version: u16,
    job: u64,
    incoming: bool,
    roots: Vec<u32>,
    row: usize,
    skip: usize,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    query: Query,
    next_row: usize,
    next_skip: usize,
}

pub(crate) fn serve(job: u64, s: &GraphPartitionShard, raw: &[u8]) -> Result<Bytes> {
    if raw.len() > 4096 {
        return Err(invalid());
    }
    let q: Query = serde_json::from_slice(raw)?;
    if q.job != job
        || q.version != 1
        || q.roots.len() > ROOTS
        || q.row >= q.roots.len()
        || q.roots.windows(2).any(|w| w[0] >= w[1])
        || q.roots
            .iter()
            .any(|&v| !(s.start_node..s.start_node + s.num_local_nodes).contains(&(v as usize)))
    {
        return Err(invalid());
    }
    let (ptr, ids, weights) = if q.incoming {
        (&s.in_indptr, &s.in_local_or_mirror_srcs, &s.in_raw_weights)
    } else {
        (&s.out_indptr, &s.out_indices, &s.out_weights)
    };
    let _page = crate::memory::reserve(EDGES * 12)?;
    let mut indices = Vec::with_capacity(EDGES);
    let mut neighbors = Vec::with_capacity(EDGES);
    let mut values = Vec::with_capacity(EDGES);
    let (mut row, mut skip) = (q.row, q.skip);
    while row < q.roots.len() && indices.len() < EDGES {
        let local = q.roots[row] as usize - s.start_node;
        let end = ptr[local + 1] as usize;
        let start = (ptr[local] as usize)
            .checked_add(skip)
            .ok_or_else(invalid)?;
        if start > end || (skip > 0 && start == end) {
            return Err(invalid());
        }
        let take = (end - start).min(EDGES - indices.len());
        for pos in start..start + take {
            let id = ids[pos] as usize;
            let neighbor = if !q.incoming {
                id as u32
            } else if id < s.num_local_nodes {
                (s.start_node + id) as u32
            } else {
                *s.mirror_gids
                    .get(id - s.num_local_nodes)
                    .ok_or_else(invalid)?
            };
            indices.push(row as u32);
            neighbors.push(neighbor);
            values.push(weights[pos]);
        }
        if start + take == end {
            row += 1;
            skip = 0;
        } else {
            skip += take;
        }
    }
    let reply = Reply {
        query: q,
        next_row: row,
        next_skip: skip,
    };
    Ok(ipc::encode(
        KEY,
        HEADER,
        &reply,
        COLUMNS,
        vec![
            Arc::new(UInt32Array::from(indices)),
            Arc::new(UInt32Array::from(neighbors)),
            Arc::new(Float32Array::from(values)),
        ],
    )?
    .into_bytes())
}

struct RemoteRows {
    plugin: Arc<DistributedClusterPlugin>,
    job: u64,
    nodes: usize,
}

impl Drop for RemoteRows {
    fn drop(&mut self) {
        if let ClusterMode::TcpPeers { pool } = &self.plugin.mode {
            drop(RemoteJobGuard::new(&self.plugin, pool, self.job));
        }
    }
}

impl ClusterHandle {
    /// Explicit remote sampling. Recreate the sampler after a lost worker
    /// to install a fresh job. The graph snapshot and RNG remain caller-owned.
    pub fn neighbor_sampler(
        &self,
        graph: &Graph,
        options: SampleOptions,
    ) -> Result<NeighborSampler> {
        let plugin = &self.plugin;
        match &plugin.mode {
            ClusterMode::InProc { world_size, .. } => {
                crate::RangePartitioner.neighbor_sampler(graph, *world_size, options)
            }
            ClusterMode::TcpPeers { .. } => {
                self.install_sampler(graph, graph.neighbor_sampler(options)?)
            }
        }
    }

    /// Explicit recovery at a batch boundary, including on a replacement
    /// cluster. Retry only the unacknowledged seeds after dropping old readers.
    pub fn resume_neighbor_sampler(
        &self,
        graph: &Graph,
        previous: &NeighborSampler,
    ) -> Result<NeighborSampler> {
        self.install_sampler(graph, previous.remote_retry_source(graph)?)
    }

    fn install_sampler(&self, graph: &Graph, source: NeighborSampler) -> Result<NeighborSampler> {
        let plugin = &self.plugin;
        let ClusterMode::TcpPeers { pool } = &plugin.mode else {
            return Err(Error::BackendUnsupported {
                backend: "inproc".into(),
                algorithm: "resume_neighbor_sampler".into(),
                reason: "a Flight worker pool is required".into(),
            });
        };
        source.remote_static(|| {
            let (_, guard, _) = plugin.install_tcp_shards(pool, &graph.view()?)?;
            Ok(Arc::new(RemoteRows {
                plugin: plugin.clone(),
                nodes: graph.num_nodes(),
                job: guard.transfer(),
            }))
        })
    }
}

impl RemoteNeighborRows for RemoteRows {
    fn visit(
        &self,
        roots: &[u32],
        opts: &SampleOptions,
        emit: &mut dyn FnMut(usize, u32, u32, f32) -> Result<()>,
    ) -> Result<()> {
        let _ = crate::transport::TRAFFIC_MODEL_SAMPLING;
        let plugin = &self.plugin;
        let ClusterMode::TcpPeers { pool } = &plugin.mode else {
            return Err(invalid());
        };
        let owner = |id| GraphPartitionShard::owner_of(id, self.nodes, pool.len());
        let mut start = 0;
        while start < roots.len() {
            let rank = owner(roots[start]);
            let end = start
                + roots[start..roots.len().min(start + ROOTS)]
                    .partition_point(|&id| owner(id) == rank);
            let mut query = Query {
                version: 1,
                job: self.job,
                incoming: opts.direction == SampleDirection::Incoming,
                roots: roots[start..end].to_vec(),
                row: 0,
                skip: 0,
            };
            while query.row < query.roots.len() {
                opts.cancellation.check()?;
                let body = Payload::admit(serde_json::to_vec(&query)?.into())?;
                let reply = pool.call_prepared(
                    rank,
                    OP_SAMPLE_ROWS,
                    self.job,
                    body,
                    &plugin.tx_bytes,
                    &plugin.rx_bytes,
                    &plugin.messages_sent,
                )?;
                if reply.len() > EDGES * 16 + HEADER {
                    return Err(invalid());
                }
                let _alignment = crate::memory::reserve(reply.len())?;
                let (meta, batch) = ipc::read(KEY, HEADER, reply, |meta: &Reply| {
                    if meta.query != query
                        || meta.next_row > query.roots.len()
                        || (meta.next_row, meta.next_skip) <= (query.row, query.skip)
                        || (meta.next_row == query.roots.len() && meta.next_skip != 0)
                    {
                        return Err(invalid());
                    }
                    Ok(COLUMNS)
                })?;
                let indices = lists::column::<UInt32Array>(&batch, 0)?.values();
                let ids = lists::column::<UInt32Array>(&batch, 1)?.values();
                let weights = lists::column::<Float32Array>(&batch, 2)?.values();
                if indices.len() > EDGES
                    || ids.len() != indices.len()
                    || weights.len() != indices.len()
                    || indices.windows(2).any(|w| w[0] > w[1])
                {
                    return Err(invalid());
                }
                let consumed = indices
                    .iter()
                    .rev()
                    .take_while(|&&i| i as usize == meta.next_row)
                    .count();
                let expected_skip = if meta.next_row == query.row {
                    query.skip.checked_add(consumed).ok_or_else(invalid)?
                } else {
                    consumed
                };
                if expected_skip != meta.next_skip
                    || (meta.next_row < query.roots.len() && indices.len() != EDGES)
                {
                    return Err(invalid());
                }
                opts.cancellation.check()?;
                for ((&index, &v), &weight) in indices.iter().zip(ids).zip(weights) {
                    let i = index as usize;
                    let root = *query.roots.get(i).ok_or_else(invalid)?;
                    if i < query.row || i > meta.next_row || v as usize >= self.nodes {
                        return Err(invalid());
                    }
                    let (src, dst) = if query.incoming { (v, root) } else { (root, v) };
                    emit(start + i, src, dst, weight)?;
                }
                query.row = meta.next_row;
                query.skip = meta.next_skip;
            }
            start = end;
        }
        Ok(())
    }
}
