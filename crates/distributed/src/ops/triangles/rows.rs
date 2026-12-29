//! An ordinal identifies a row only within one authenticated subscription.
//! The consumer groups selections by the simple-degree upper bound. Only a
//! single oversized row can span replies. Pages carry the full row lengths.
use super::{Traffic, Worker, invalid};
use crate::{
    GraphPartitionShard,
    ops::rank::PAGE_ROWS,
    protocol::{OP_TRIANGLE_ROWS, Payload, ipc, lists},
};
use arrow_array::UInt32Array;
use arrow_schema::DataType::UInt32;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tg_core::{Result, artifact::Fingerprint};

const KEY: &str = "tg.triangles.rows";
const LIMIT: usize = 8192;
const SELECT: ipc::Layout = &[("ordinals", UInt32)];
const ROWS: ipc::Layout = &[("lengths", UInt32), ("indices", UInt32)];

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Key {
    version: u16,
    job: u64,
    owner: usize,
    destination: usize,
    digest: String,
    selection: String,
    offset: usize,
}
fn selection(ordinals: &[u32]) -> String {
    let mut fp = Fingerprint::new("tg/triangles/selection/v1");
    for &i in ordinals {
        fp.number(u64::from(i));
    }
    fp.finish()
}

pub(super) struct Rows {
    pub lengths: UInt32Array,
    pub indices: UInt32Array,
    _staging: Option<tg_core::Reservation>,
}
impl Rows {
    fn encode(self, key: &Key) -> Result<Bytes> {
        ipc::encode(
            KEY,
            LIMIT,
            key,
            ROWS,
            vec![Arc::new(self.lengths), Arc::new(self.indices)],
        )
        .map(Payload::into_bytes)
    }
    fn decode(key: &Key, data: Bytes, rows: usize) -> Result<Self> {
        if data.len() > ipc::encoded_bound(4 * (rows + PAGE_ROWS), LIMIT) {
            return Err(invalid("oversized row response"));
        }
        let (_, batch) = ipc::read(KEY, LIMIT, data, |k: &Key| {
            if k != key {
                return Err(invalid("wrong row selection"));
            }
            Ok(ROWS)
        })?;
        Ok(Self {
            lengths: lists::column::<UInt32Array>(&batch, 0)?.clone(),
            indices: lists::column::<UInt32Array>(&batch, 1)?.clone(),
            _staging: None, // Decoded columns retain the incoming message.
        })
    }

    pub fn validate(&self, rows: usize, offset: usize) -> Result<()> {
        if rows == 0 || self.lengths.len() != rows || (offset != 0 && rows != 1) {
            return Err(invalid("wrong row count"));
        }
        let total = self
            .lengths
            .values()
            .iter()
            .try_fold(0usize, |len, &x| len.checked_add(x as usize))
            .ok_or_else(|| invalid("row length overflow"))?;
        if (offset != 0 && offset >= total)
            || (rows > 1 && total > PAGE_ROWS)
            || self.indices.len() != (total - offset).min(PAGE_ROWS)
        {
            return Err(invalid("truncated or oversized forward rows"));
        }
        Ok(())
    }
}

impl Worker {
    fn gather_rows(
        &self,
        destination: usize,
        digest: &str,
        ordinals: &[u32],
        offset: usize,
    ) -> Result<Rows> {
        let dag = self
            .dag
            .get()
            .ok_or_else(|| invalid("missing orientation"))?;
        let route = self.route(destination, digest)?;
        if ordinals.is_empty()
            || ordinals.len() > PAGE_ROWS
            || ordinals.windows(2).any(|p| p[0] >= p[1])
            || ordinals.last().is_some_and(|&v| v as usize >= route.len())
            || (offset != 0 && ordinals.len() != 1)
        {
            return Err(invalid("invalid row selection"));
        }
        let rows = ordinals
            .iter()
            .map(|&i| dag.rows.row(route[i as usize] as usize));
        let total = rows.clone().map(<[u32]>::len).sum::<usize>();
        if (offset > 0 && offset >= total) || (ordinals.len() > 1 && total > PAGE_ROWS) {
            return Err(invalid("unbounded row selection"));
        }
        let count = (total - offset).min(PAGE_ROWS);
        let staging = crate::memory::reserve(4 * (ordinals.len() + count))?;
        let lengths = UInt32Array::from_iter_values(rows.clone().map(|r| r.len() as u32));
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(count)
            .map_err(|e| tg_core::Error::Runtime(e.to_string()))?;
        for row in rows {
            let end = row.len().min(offset + PAGE_ROWS);
            indices.extend(
                row[offset..end]
                    .iter()
                    .map(|&slot| self.global(slot as usize)),
            );
        }
        Ok(Rows {
            lengths,
            indices: indices.into(),
            _staging: Some(staging),
        })
    }

    pub(super) fn pull_rows(
        &self,
        peer: usize,
        ordinals: &[u32],
        offset: usize,
        local: Option<&[Worker]>,
        t: &Traffic,
    ) -> Result<Rows> {
        let route = &self.exchange.routes.incoming[peer];
        if let Some(workers) = local {
            return workers
                .get(route.owner)
                .ok_or_else(|| invalid("missing row owner"))?
                .gather_rows(self.rank, &route.digest, ordinals, offset);
        }
        let key = Key {
            version: 1,
            job: self.job,
            owner: route.owner,
            destination: self.rank,
            digest: route.digest.clone(),
            selection: selection(ordinals),
            offset,
        };
        let body = ipc::encode(
            KEY,
            LIMIT,
            &key,
            SELECT,
            vec![Arc::new(UInt32Array::from_iter_values(
                ordinals.iter().copied(),
            ))],
        )?;
        Rows::decode(
            &key,
            self.call(peer, OP_TRIANGLE_ROWS, body.into_bytes(), t)?,
            ordinals.len(),
        )
    }
}

pub(crate) fn serve_rows(job: u64, s: &GraphPartitionShard, body: Bytes) -> Result<Bytes> {
    if body.len() > ipc::encoded_bound(4 * PAGE_ROWS, LIMIT) {
        return Err(invalid("oversized selection"));
    }
    let worker = s
        .device_cache
        .get::<Worker>()
        .filter(|w| w.job == job)
        .ok_or_else(|| invalid("unprepared row owner"))?;
    let (key, batch) = ipc::read(KEY, LIMIT, body, |k: &Key| {
        if k.version != 1
            || k.job != job
            || k.owner != s.rank
            || !k.offset.is_multiple_of(PAGE_ROWS)
        {
            return Err(invalid("wrong row request identity"));
        }
        Ok(SELECT)
    })?;
    let ids = lists::column::<UInt32Array>(&batch, 0)?.values();
    if ids.len() > PAGE_ROWS || selection(ids) != key.selection {
        return Err(invalid("row selection mismatch"));
    }
    worker
        .gather_rows(key.destination, &key.digest, ids, key.offset)?
        .encode(&key)
}

#[cfg(test)]
#[test]
fn row_identity_and_split_tail_are_mandatory() -> Result<()> {
    let mut key = Key {
        version: 1,
        job: 15,
        owner: 1,
        destination: 2,
        digest: "route".into(),
        selection: selection(&[2]),
        offset: PAGE_ROWS,
    };
    let data = Rows {
        lengths: vec![PAGE_ROWS as u32 + 1].into(),
        indices: vec![27].into(),
        _staging: None,
    }
    .encode(&key)?;
    let page = Rows::decode(&key, data.clone(), 1)?;
    page.validate(1, PAGE_ROWS)?;
    assert!(page.validate(1, 0).is_err());
    assert!(page.validate(2, PAGE_ROWS).is_err());
    assert!(page.validate(1, PAGE_ROWS + 1).is_err());
    key.selection = selection(&[3]);
    assert!(Rows::decode(&key, data.clone(), 1).is_err());
    key.selection = selection(&[2]);
    key.offset = 0;
    assert!(Rows::decode(&key, data.clone(), 1).is_err());
    key.offset = PAGE_ROWS;
    key.job += 1;
    assert!(Rows::decode(&key, data.clone(), 1).is_err());
    key.job -= 1;
    assert!(Rows::decode(&key, data.slice(..data.len() - 1), 1).is_err());
    Ok(())
}
