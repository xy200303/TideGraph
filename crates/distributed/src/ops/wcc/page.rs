//! A retry requests the same immutable Arrow IPC page. No graph-sized
//! column is sent to workers. The enclosing Flight job owns the forest.
use crate::{
    GraphPartitionShard,
    protocol::{Payload, ShardMeta, ipc, lists},
};
use arrow_array::UInt32Array;
use arrow_schema::DataType::UInt32;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tg_backend::Engine;
use tg_core::Result;

use super::{forest, invalid, merge};

const ROWS: usize = 1 << 16;
const LIMIT: usize = 8192;
const KEY: &str = "tg.wcc";
const LAYOUT: ipc::Layout = &[("leaders", UInt32), ("mirror_ids", UInt32)];

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    version: u16,
    job: u64,
    rank: usize,
    first: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Page {
    request: Request,
    mirrors: usize,
}

impl Request {
    pub(crate) fn new(job: u64, rank: usize) -> Self {
        Self {
            version: 1,
            job,
            rank,
            first: 0,
        }
    }

    pub(crate) fn body(&self) -> Result<Bytes> {
        Ok(serde_json::to_vec(self)?.into())
    }

    fn len(&self, slots: usize) -> Result<usize> {
        if !self.first.is_multiple_of(ROWS) || self.first >= slots.max(1) {
            return Err(invalid("page outside forest"));
        }
        Ok((slots - self.first).min(ROWS))
    }

    /// Reads a bounded reply and validates job, rank, order and total
    /// length before letting any values index the coordinator's column.
    pub(crate) fn receive(
        &mut self,
        meta: &ShardMeta,
        expected: &mut Option<usize>,
        bytes: Bytes,
        parents: &std::sync::Mutex<Vec<u32>>,
    ) -> Result<bool> {
        if bytes.len() > 2 * LIMIT + ROWS * 9 {
            return Err(invalid("oversized page"));
        }
        let owned = meta.num_local_nodes;
        let (page, batch) = ipc::read(KEY, LIMIT, bytes, |p: &Page| {
            if p.request != *self
                || p.mirrors > meta.global_num_nodes - owned
                || expected.is_some_and(|n| n != p.mirrors)
                || (p.mirrors == 0) != meta.owners.is_empty()
            {
                return Err(invalid("wrong page identity or shape"));
            }
            Ok(LAYOUT)
        })?;
        let leaders = lists::column::<UInt32Array>(&batch, 0)?.values();
        let mirrors = lists::column::<UInt32Array>(&batch, 1)?.values();
        let slots = owned + page.mirrors;
        if leaders.len() != self.len(slots)? {
            return Err(invalid("wrong page length"));
        }
        {
            let mut labels = parents.lock().map_err(|_| invalid("coordinator lock"))?;
            merge(
                &mut labels,
                meta.start_node,
                owned,
                self.first,
                leaders,
                mirrors,
            )?;
        }
        *expected = Some(page.mirrors);
        self.first += leaders.len();
        Ok(self.first == slots)
    }
}

pub(crate) fn serve(
    job: u64,
    shard: &GraphPartitionShard,
    engine: &Engine,
    body: &[u8],
) -> Result<Bytes> {
    if body.len() > 256 {
        return Err(invalid("oversized request"));
    }
    let request: Request = serde_json::from_slice(body)?;
    if request.version != 1 || request.job != job || request.rank != shard.rank {
        return Err(invalid("job or rank mismatch"));
    }
    let owned = shard.num_local_nodes;
    let mirrors = shard.mirror_gids.len();
    let first = request.first;
    let len = request.len(owned + mirrors)?;
    let ids = &shard.mirror_gids[first.saturating_sub(owned)..(first + len).saturating_sub(owned)];
    let forest = forest(shard, engine)?;
    let _scratch = crate::memory::reserve(size_of_val(ids))?;
    ipc::encode(
        KEY,
        LIMIT,
        &Page { request, mirrors },
        LAYOUT,
        vec![
            Arc::new(forest.leaders.slice(first, len)),
            Arc::new(UInt32Array::from(ids.to_vec())),
        ],
    )
    .map(Payload::into_bytes)
}
