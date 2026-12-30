//! A triangle is counted by the owner of its minimum (degree, global ID).
//! Workers exchange simple degrees once, then request only forward rows
//! needed as right operands. See TRAFFIC_MODEL_REMOTE_TRIANGLES.
mod join;
mod page;
mod rows;
#[cfg(test)]
mod tests;

use crate::{
    GraphPartitionShard, PullStats,
    memory::reserve,
    ops::LocalSymShard,
    ops::rank::{Exchange, PAGE_ROWS, PeerSet, Routes, page_range},
    protocol::OP_TRIANGLES,
};
use arrow_array::{UInt32Array, UInt64Array};
use bytes::Bytes;
pub(crate) use page::{Action, Request, serve};
pub(crate) use rows::serve_rows;
use serde::{Deserialize, Serialize};
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};
use tg_backend::{Engine, ShardComputePlugin, symmetric::column};
use tg_core::{Error, Resident, Result};

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("distributed triangles: {reason}"))
}

#[derive(Default, Clone, Copy, Serialize, Deserialize, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Report {
    pub total: u64,
    pub increments: usize,
    pub stats: PullStats,
}

pub(crate) struct Export {
    // Degree for an owned row, global ID for a sparse mirror increment.
    pub keys: UInt32Array,
    pub counts: UInt64Array,
}

struct Csr {
    indptr: Vec<usize>,
    indices: Vec<u32>,
}

impl Csr {
    fn row(&self, i: usize) -> &[u32] {
        &self.indices[self.indptr[i]..self.indptr[i + 1]]
    }
}

struct Dag {
    rows: Csr,
    remote_degrees: Vec<u32>,
    stats: PullStats,
    _quota: Resident,
}

struct Output {
    counts: Vec<u64>,
    increments: Vec<u32>,
    report: Report,
    _quota: Resident,
}

pub(crate) struct Worker {
    job: u64,
    rank: usize,
    n: usize,
    start: usize,
    // Compact IDs preserve global order: lower mirrors | owned | upper mirrors.
    cut: usize,
    mirrors: Vec<u32>,
    degrees: Vec<u32>,
    exchange: Exchange,
    owners: Vec<(usize, String)>,
    plugin: Option<Arc<dyn ShardComputePlugin>>,
    // Only phase writers serialize. Peer reads never acquire this mutex.
    projection: Mutex<Option<Csr>>,
    dag: OnceLock<Dag>,
    output: OnceLock<Output>,
    _quota: Resident,
}

#[derive(Default)]
struct Traffic {
    tx: AtomicU64,
    rx: AtomicU64,
    calls: AtomicU64,
}
impl Traffic {
    fn stats(&self, batches: u64, bytes: u64) -> PullStats {
        PullStats {
            boundary_batches: batches,
            boundary_value_bytes: bytes,
            peer_requests: self.calls.load(Relaxed),
            peer_tx_bytes: self.tx.load(Relaxed),
            peer_rx_bytes: self.rx.load(Relaxed),
            ..Default::default()
        }
    }
}

struct Remote<'a> {
    peers: &'a PeerSet,
    token: Option<&'a str>,
    owners: Vec<(usize, String)>,
}

impl Worker {
    pub(crate) fn local(s: &GraphPartitionShard, engine: &Engine) -> Result<Self> {
        Self::new(s, engine, 0, None)
    }

    fn new(
        s: &GraphPartitionShard,
        engine: &Engine,
        job: u64,
        remote: Option<Remote<'_>>,
    ) -> Result<Self> {
        let m = s.num_local_nodes;
        let arcs = s
            .out_indices
            .len()
            .saturating_add(s.in_local_or_mirror_srcs.len());
        let plugin = tg_runtime::global_registry().resolve_shard_plugin(engine, arcs)?;
        let grant = reserve(
            (m + 1)
                .saturating_mul(16)
                .saturating_add(arcs.saturating_mul(48))
                .saturating_add(s.world_size.saturating_mul(768)),
        )?;
        let sym = LocalSymShard::project(s, false, false)?;
        let (mut indices, mirrors) = s.compact_neighbors(&sym.sym_indices)?;
        let routes = Routes::symmetric(s, &mirrors, &sym.sym_indptr, &sym.sym_indices)?;
        let cut = mirrors.partition_point(|&v| (v as usize) < s.start_node);
        for x in &mut indices {
            let i = *x as usize;
            *x = if i < m {
                i + cut
            } else if i < m + cut {
                i - m
            } else {
                i
            } as u32;
        }
        let (owners, exchange) = match remote {
            Some(r) => {
                let ex = Exchange::new(r.peers, r.token, routes, r.owners.clone())?;
                (r.owners, ex)
            }
            None => (Default::default(), Exchange::from_routes(routes, None)),
        };
        let bytes = 4 * (mirrors.capacity() + sym.simple_deg.capacity())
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
                .sum::<usize>()
            + owners.iter().map(|(_, a)| a.capacity()).sum::<usize>();
        let rows = Csr {
            indptr: sym.sym_indptr,
            indices,
        };
        let row_bytes = rows.indices.capacity() * 4 + rows.indptr.capacity() * size_of::<usize>();
        Ok(Self {
            job,
            rank: s.rank,
            n: s.global_num_nodes,
            start: s.start_node,
            cut,
            mirrors,
            degrees: sym.simple_deg,
            exchange,
            owners,
            plugin,
            projection: Mutex::new(Some(rows)),
            dag: OnceLock::new(),
            output: OnceLock::new(),
            _quota: grant.into_resident(bytes + row_bytes)?,
        })
    }

    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.start, self.degrees.len())
    }

    fn mirror_slot(&self, i: usize) -> usize {
        if i < self.cut {
            i
        } else {
            i + self.degrees.len()
        }
    }
    fn remote_index(&self, slot: usize) -> Option<usize> {
        if slot < self.cut {
            Some(slot)
        } else if slot >= self.cut + self.degrees.len() {
            Some(slot - self.degrees.len())
        } else {
            None
        }
    }
    fn global(&self, slot: usize) -> u32 {
        match self.remote_index(slot) {
            Some(i) => self.mirrors[i],
            None => (self.start + (slot - self.cut)) as u32,
        }
    }
    fn slot(&self, id: u32) -> Option<u32> {
        if (self.start..self.start + self.degrees.len()).contains(&(id as usize)) {
            Some((id as usize - self.start + self.cut) as u32)
        } else {
            self.mirrors
                .binary_search(&id)
                .ok()
                .map(|i| self.mirror_slot(i) as u32)
        }
    }

    fn degree(&self, slot: usize, remote: &[u32]) -> u32 {
        match self.remote_index(slot) {
            Some(i) => remote[i],
            None => self.degrees[slot - self.cut],
        }
    }

    fn route(&self, destination: usize, digest: &str) -> Result<&[u32]> {
        self.exchange
            .routes
            .outgoing
            .get(&destination)
            .filter(|r| r.digest == digest)
            .map(|r| r.indices.as_slice())
            .ok_or_else(|| invalid("wrong boundary subscription"))
    }
    fn gather(&self, destination: usize, digest: &str, page: usize) -> Result<UInt32Array> {
        let ids = self.route(destination, digest)?;
        let range = page_range(ids.len(), page)?;
        Ok(UInt32Array::from_iter_values(
            ids[range].iter().map(|&x| self.degrees[x as usize]),
        ))
    }

    fn call(&self, peer: usize, op: u32, body: Bytes, t: &Traffic) -> Result<Bytes> {
        self.exchange
            .pool
            .as_ref()
            .ok_or_else(|| invalid("missing peer connections"))?
            .call(peer, op, self.job, body, &t.tx, &t.rx, &t.calls)
    }

    pub(crate) fn orient(&self, local: Option<&[Self]>) -> Result<Report> {
        let mut projection = self
            .projection
            .lock()
            .map_err(|_| invalid("phase lock poisoned"))?;
        if let Some(dag) = self.dag.get() {
            return Ok(Report {
                stats: dag.stats,
                ..Default::default()
            });
        }
        let ex = &self.exchange;
        let grant = reserve(4 * ex.slots)?;
        let _pages = reserve(4 * ex.slots.min(PAGE_ROWS * 8))?;
        let mut degrees = column(ex.slots, 0u32)?;
        let t = Traffic::default();
        let batches = ex.pages(
            |peer, page, rows| {
                let route = &ex.routes.incoming[peer];
                let data = if let Some(workers) = local {
                    workers
                        .get(route.owner)
                        .ok_or_else(|| invalid("missing degree owner"))?
                        .gather(self.rank, &route.digest, page)?
                } else {
                    let req = Request::new(
                        self.job,
                        route.owner,
                        Action::Degree {
                            destination: self.rank,
                            digest: route.digest.clone(),
                            page,
                        },
                    );
                    req.degree(self.call(peer, OP_TRIANGLES, req.body()?, &t)?, rows)?
                };
                if data.len() != rows
                    || data
                        .values()
                        .iter()
                        .any(|&d| d == 0 || d as usize >= self.n)
                {
                    return Err(invalid("invalid boundary degree"));
                }
                Ok(data)
            },
            |slots, values| {
                for (&i, &d) in slots.iter().zip(values.values().iter()) {
                    degrees[i as usize] = d;
                }
                Ok(())
            },
        )?;
        let quota = grant.into_resident(4 * degrees.capacity())?;
        let stats = t.stats(batches, 4 * ex.slots as u64);
        // All fallible peer reads have completed. Compact the sorted adjacency
        // in place without allocating a second edge list.
        let mut rows = projection
            .take()
            .ok_or_else(|| invalid("missing projection"))?;
        let mut end = 0;
        for (u, &degree) in self.degrees.iter().enumerate() {
            let start = rows.indptr[u];
            rows.indptr[u] = end;
            for p in start..rows.indptr[u + 1] {
                let v = rows.indices[p] as usize;
                let d = self.degree(v, &degrees);
                if (degree, u + self.cut) < (d, v) {
                    rows.indices[end] = v as u32;
                    end += 1;
                }
            }
        }
        rows.indptr[self.degrees.len()] = end;
        rows.indices.truncate(end);
        self.dag
            .set(Dag {
                rows,
                remote_degrees: degrees,
                stats,
                _quota: quota,
            })
            .map_err(|_| invalid("dag already published"))?;
        Ok(Report {
            stats,
            ..Default::default()
        })
    }
}
