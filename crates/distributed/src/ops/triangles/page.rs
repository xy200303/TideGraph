use super::{Export, Remote, Report, Worker, invalid};
use crate::{
    GraphPartitionShard,
    ops::rank::{PAGE_ROWS, PeerSet, page_range},
    protocol::{Payload, ipc, lists},
};
use arrow_array::{UInt32Array, UInt64Array};
use arrow_schema::DataType::{UInt32, UInt64};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tg_backend::Engine;
use tg_core::Result;

const KEY: &str = "tg.triangles";
const LIMIT: usize = 8192;
const DEGREE: ipc::Layout = &[("degree", UInt32)];
const OWNED: ipc::Layout = &[("degree", UInt32), ("counts", UInt64)];
const INCREMENTS: ipc::Layout = &[("vertex", UInt32), ("counts", UInt64)];

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) enum Action {
    Prepare {
        owners: Vec<(usize, String)>,
    },
    Degree {
        destination: usize,
        digest: String,
        page: usize,
    },
    Orient,
    Count,
    Export {
        mirror: bool,
        page: usize,
    },
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    version: u16,
    job: u64,
    rank: usize,
    action: Action,
}
impl Request {
    pub(crate) fn new(job: u64, rank: usize, action: Action) -> Self {
        Self {
            version: 1,
            job,
            rank,
            action,
        }
    }
    pub(crate) fn body(&self) -> Result<Bytes> {
        Ok(serde_json::to_vec(self)?.into())
    }
    pub(crate) fn report(&self, data: Bytes) -> Result<Report> {
        if data.len() > LIMIT {
            return Err(invalid("oversized phase report"));
        }
        let (key, report): (Self, Report) = serde_json::from_slice(&data)?;
        if key != *self {
            return Err(invalid("wrong phase report"));
        }
        Ok(report)
    }
    fn layout(&self) -> Result<ipc::Layout> {
        match self.action {
            Action::Degree { .. } => Ok(DEGREE),
            Action::Export { mirror: true, .. } => Ok(INCREMENTS),
            Action::Export { mirror: false, .. } => Ok(OWNED),
            _ => Err(invalid("unexpected column response")),
        }
    }
    fn read(&self, data: Bytes, rows: usize) -> Result<arrow_array::RecordBatch> {
        let layout = self.layout()?;
        if rows > PAGE_ROWS
            || data.len() > ipc::encoded_bound(rows * if layout.len() == 1 { 4 } else { 12 }, LIMIT)
        {
            return Err(invalid("oversized column response"));
        }
        let (_, batch) = ipc::read(KEY, LIMIT, data, |key: &Self| {
            if key != self {
                return Err(invalid("wrong column identity"));
            }
            Ok(layout)
        })?;
        if lists::column::<UInt32Array>(&batch, 0)?.len() != rows {
            return Err(invalid("wrong key length"));
        }
        Ok(batch)
    }

    pub(super) fn degree(&self, data: Bytes, rows: usize) -> Result<UInt32Array> {
        Ok(lists::column::<UInt32Array>(&self.read(data, rows)?, 0)?.clone())
    }

    pub(crate) fn receive(&self, data: Bytes, rows: usize) -> Result<Export> {
        let batch = self.read(data, rows)?;
        let counts = lists::column::<UInt64Array>(&batch, 1)?;
        if counts.len() != rows {
            return Err(invalid("wrong count length"));
        }
        Ok(Export {
            keys: lists::column::<UInt32Array>(&batch, 0)?.clone(),
            counts: counts.clone(),
        })
    }
}

impl Worker {
    pub(crate) fn export(&self, mirror: bool, page: usize) -> Result<Export> {
        let out = self
            .output
            .get()
            .ok_or_else(|| invalid("export before count"))?;
        if mirror {
            let ids = &out.increments[page_range(out.increments.len(), page)?];
            Ok(Export {
                keys: UInt32Array::from_iter_values(ids.iter().map(|&v| self.global(v as usize))),
                counts: UInt64Array::from_iter_values(ids.iter().map(|&v| out.counts[v as usize])),
            })
        } else {
            let range = page_range(self.degrees.len(), page)?;
            Ok(Export {
                keys: UInt32Array::from_iter_values(self.degrees[range.clone()].iter().copied()),
                counts: UInt64Array::from_iter_values(
                    out.counts[self.cut + range.start..self.cut + range.end]
                        .iter()
                        .copied(),
                ),
            })
        }
    }
}

pub(crate) fn serve(
    job: u64,
    s: &GraphPartitionShard,
    engine: &Engine,
    peers: &PeerSet,
    token: Option<&str>,
    body: &[u8],
) -> Result<Bytes> {
    if body.len() > LIMIT.saturating_add(s.world_size.saturating_mul(128)) {
        return Err(invalid("oversized control"));
    }
    let req: Request = serde_json::from_slice(body)?;
    if req.version != 1 || req.job != job || req.rank != s.rank {
        return Err(invalid("wrong partition"));
    }
    if let Action::Prepare { owners } = &req.action {
        if owners.len() >= s.world_size {
            return Err(invalid("invalid owner count"));
        }
        let worker = s.device_cache.cached(|| {
            Worker::new(
                s,
                engine,
                job,
                Some(Remote {
                    peers,
                    token,
                    owners: owners.clone(),
                }),
            )
            .map(Arc::new)
        })?;
        if worker.job != job || worker.owners != *owners {
            return Err(invalid("partition already bound"));
        }
        return Ok(Bytes::new());
    }
    let worker = s
        .device_cache
        .get::<Worker>()
        .filter(|w| w.job == job)
        .ok_or_else(|| invalid("unprepared worker"))?;
    let report = match &req.action {
        Action::Orient => worker.orient(None)?,
        Action::Count => worker.count(None)?,
        Action::Degree {
            destination,
            digest,
            page,
        } => {
            let slots = worker.route(*destination, digest)?.len();
            let _scratch = crate::memory::reserve(4 * page_range(slots, *page)?.len())?;
            let data = worker.gather(*destination, digest, *page)?;
            return ipc::encode(KEY, LIMIT, &req, DEGREE, vec![Arc::new(data)])
                .map(Payload::into_bytes);
        }
        Action::Export { mirror, page } => {
            let _scratch = crate::memory::reserve(
                12 * PAGE_ROWS.min(if *mirror {
                    worker.mirrors.len()
                } else {
                    s.num_local_nodes
                }),
            )?;
            let data = worker.export(*mirror, *page)?;
            return ipc::encode(
                KEY,
                LIMIT,
                &req,
                req.layout()?,
                vec![Arc::new(data.keys), Arc::new(data.counts)],
            )
            .map(Payload::into_bytes);
        }
        Action::Prepare { .. } => return Err(invalid("unexpected preparation")),
    };
    Ok(serde_json::to_vec(&(&req, report))?.into())
}
