//! A CSC partition contains every arc ending in its owned range. WCC
//! ignores orientation, so one local spanning forest per partition covers
//! all arcs. Identifying copies of each mirror reconnects the global graph.
mod page;
#[cfg(test)]
mod tests;
pub(crate) use page::{Request, serve};

use crate::GraphPartitionShard;
use arrow_array::UInt32Array;
use std::sync::Arc;
use tg_backend::Engine;
use tg_core::{Error, Result, process_budget};

/// Cumulative logical traffic for completed WCC jobs. ClusterHandle::stats
/// independently tracks Flight bytes, retries, installation and cleanup.
#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct WccStats {
    pub partitions: u64,
    pub owned_nodes: u64,
    pub mirror_nodes: u64,
    pub result_pages: u64,
    pub value_bytes: u64,
}

impl WccStats {
    pub(crate) fn add(&mut self, other: Self) {
        self.partitions += other.partitions;
        self.owned_nodes += other.owned_nodes;
        self.mirror_nodes += other.mirror_nodes;
        self.result_pages += other.result_pages;
        self.value_bytes += other.value_bytes;
    }
}

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("WCC partition: {reason}"))
}

pub(crate) use crate::memory::id_column as singleton;

fn root(parents: &mut [u32], mut x: u32) -> u32 {
    while parents[x as usize] != x {
        let p = parents[x as usize];
        let gp = parents[p as usize];
        parents[x as usize] = gp;
        x = gp;
    }
    x
}

#[inline]
fn join(parents: &mut [u32], a: u32, b: u32) {
    if a != b {
        let a = root(parents, a);
        let b = root(parents, b);
        parents[a.max(b) as usize] = a.min(b);
    }
}

fn wcc_forest_cpu(shard: &GraphPartitionShard, slots: usize) -> Result<Vec<u32>> {
    let mut parents = singleton(slots)?;
    for (v, row) in shard.in_indptr.windows(2).enumerate() {
        let sources = &shard.in_local_or_mirror_srcs[row[0] as usize..row[1] as usize];
        for &u in sources {
            join(&mut parents, v as u32, u);
        }
    }
    Ok(parents)
}

pub(crate) struct Forest {
    // One globally addressable representative per owned or mirrored node.
    pub(crate) leaders: UInt32Array,
}

pub(crate) fn forest(shard: &GraphPartitionShard, engine: &Engine) -> Result<Arc<Forest>> {
    let device = shard.bind_device(engine)?;
    shard.device_cache.cached(|| {
        let owned = shard.num_local_nodes;
        let slots = owned + shard.mirror_gids.len();
        let grant = process_budget().reserve_output::<u32>(slots)?;
        let mut parents = match device {
            Some((plugin, handle)) => plugin.wcc_forest(&handle)?,
            None => wcc_forest_cpu(shard, slots)?,
        };
        if parents.len() != slots {
            return Err(invalid("wrong number of parent slots"));
        }
        // A mirror is incident to at least one owned destination. Owned
        // slots precede mirrors, hence every minimum root must be owned.
        for i in 0..slots {
            let p = parents[i] as usize;
            parents[i] = if p == i && i < owned {
                (shard.start_node + i) as u32
            } else if p < i {
                parents[p]
            } else {
                return Err(invalid("invalid local forest"));
            };
        }
        Ok(Arc::new(Forest {
            leaders: grant.into_buffer(parents)?.into_arrow(),
        }))
    })
}

/// Only representatives and remote IDs cross the worker boundary. The
/// preceding page need not remain live while this one is joined.
pub(crate) fn merge(
    parents: &mut [u32],
    start: usize,
    owned: usize,
    first: usize,
    leaders: &[u32],
    mirrors: &[u32],
) -> Result<()> {
    let end = start
        .checked_add(owned)
        .filter(|&e| e <= parents.len())
        .ok_or_else(|| invalid("invalid owner range"))?;
    let local = owned.saturating_sub(first).min(leaders.len());
    if mirrors.len() != leaders.len() - local {
        return Err(invalid("invalid mirror count"));
    }
    for (i, &leader) in leaders.iter().enumerate() {
        if !(start..end).contains(&(leader as usize)) {
            return Err(invalid("leader outside owner range"));
        }
        let id = if i < local {
            let id = (start + first + i) as u32;
            if leader > id {
                return Err(invalid("non-monotone owner label"));
            }
            id
        } else {
            let id = mirrors[i - local];
            if id as usize >= parents.len() || (start..end).contains(&(id as usize)) {
                return Err(invalid("invalid mirror ID"));
            }
            id
        };
        join(parents, id, leader);
    }
    Ok(())
}
