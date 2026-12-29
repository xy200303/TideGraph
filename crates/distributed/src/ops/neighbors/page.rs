//! Flight control messages are bounded independently of graph size. Each
//! Arrow response repeats the exact job, route, generation and page key.
use super::{Algorithm, Report, Worker, invalid, worker::Remote};
use crate::{
    GraphPartitionShard,
    ops::rank::{PAGE_ROWS, PeerSet},
    protocol::{Payload, ipc, lists},
};
use arrow_array::{ArrayRef, Float64Array, UInt32Array};
use arrow_schema::DataType::{Float64, UInt32};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tg_backend::Engine;
use tg_core::Result;

const KEY: &str = "tg.neighbors";
const LIMIT: usize = 8192;
const COLUMN: ipc::Layout = &[("values", UInt32)];
const RESULT: ipc::Layout = &[("values", UInt32), ("strength", Float64)];

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) enum Action {
    Prepare {
        directed: bool,
        owners: Vec<(usize, String)>,
    },
    Step,
    Score,
    Read {
        destination: usize,
        digest: String,
        page: usize,
    },
    Export {
        page: usize,
    },
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    version: u16,
    job: u64,
    rank: usize,
    algorithm: Algorithm,
    round: u32,
    action: Action,
}

pub(crate) struct Values {
    pub values: UInt32Array,
    pub strength: Option<Float64Array>,
}

impl Request {
    pub(crate) fn new(
        job: u64,
        rank: usize,
        algorithm: Algorithm,
        round: u32,
        action: Action,
    ) -> Self {
        Self {
            version: 1,
            job,
            rank,
            algorithm,
            round,
            action,
        }
    }
    pub(crate) fn body(&self) -> Result<Bytes> {
        Ok(serde_json::to_vec(self)?.into())
    }

    pub(crate) fn report(&self, data: Bytes) -> Result<Report> {
        if data.len() > LIMIT {
            return Err(invalid("oversized step report"));
        }
        let (key, report): (Request, Report) = serde_json::from_slice(&data)?;
        if key != *self || !report.internal.is_finite() || report.internal < 0. {
            return Err(invalid("invalid step report"));
        }
        Ok(report)
    }

    pub(crate) fn receive(&self, body: Bytes, rows: usize, n: usize) -> Result<Values> {
        let weighted =
            self.algorithm == Algorithm::Labels && matches!(self.action, Action::Export { .. });
        if rows > PAGE_ROWS
            || body.len() > ipc::encoded_bound(rows * if weighted { 12 } else { 4 }, LIMIT)
        {
            return Err(invalid("oversized page"));
        }
        let (_, batch) = ipc::read(KEY, LIMIT, body, |key: &Request| {
            if key != self {
                return Err(invalid("page identity mismatch"));
            }
            Ok(if weighted { RESULT } else { COLUMN })
        })?;
        let values = lists::column::<UInt32Array>(&batch, 0)?;
        if values.len() != rows || values.values().iter().any(|&x| x as usize >= n) {
            return Err(invalid("invalid integer column"));
        }
        let strength = if weighted {
            let s = lists::column::<Float64Array>(&batch, 1)?;
            if s.len() != rows || s.values().iter().any(|&x| !x.is_finite() || x < 0.) {
                return Err(invalid("invalid strength column"));
            }
            Some(s.clone())
        } else {
            None
        };
        Ok(Values {
            values: values.clone(),
            strength,
        })
    }

    fn encode(&self, data: Values) -> Result<Bytes> {
        let mut arrays: Vec<ArrayRef> = vec![Arc::new(data.values)];
        let layout = if let Some(s) = data.strength {
            arrays.push(Arc::new(s));
            RESULT
        } else {
            COLUMN
        };
        ipc::encode(KEY, LIMIT, self, layout, arrays).map(Payload::into_bytes)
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
    if let Action::Prepare { directed, owners } = &req.action {
        if req.round != 0 || owners.len() >= s.world_size {
            return Err(invalid("invalid preparation"));
        }
        let worker = s.device_cache.cached(|| {
            Worker::new(
                s,
                engine,
                job,
                req.algorithm,
                *directed,
                Some(Remote {
                    peers,
                    token,
                    owners: owners.clone(),
                }),
            )
            .map(Arc::new)
        })?;
        if worker.job != job
            || worker.directed != *directed
            || worker.owners != *owners
            || worker.kernel.algorithm != req.algorithm
        {
            return Err(invalid("partition already bound"));
        }
        return Ok(Bytes::new());
    }
    let worker = s
        .device_cache
        .get::<Worker>()
        .filter(|w| w.job == job && w.kernel.algorithm == req.algorithm)
        .ok_or_else(|| invalid("unprepared worker"))?;
    match &req.action {
        Action::Step | Action::Score => {
            let report = worker.advance(req.round, req.action == Action::Score, None)?;
            Payload::admit(serde_json::to_vec(&(req, report))?.into()).map(Payload::into_bytes)
        }
        Action::Read {
            destination,
            digest,
            page,
        } => {
            let _quota = crate::memory::reserve(PAGE_ROWS.min(s.num_local_nodes) * 4)?;
            req.encode(Values {
                values: worker.gather(req.round, *destination, digest, *page)?,
                strength: None,
            })
        }
        Action::Export { page } => {
            let _quota = crate::memory::reserve(
                PAGE_ROWS.min(s.num_local_nodes)
                    * if req.algorithm == Algorithm::Labels {
                        12
                    } else {
                        4
                    },
            )?;
            req.encode(worker.export(req.round, *page)?)
        }
        Action::Prepare { .. } => Err(invalid("unexpected preparation")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partitioner::{Partitioner, RangePartitioner};
    use tg_core::CsrGraph;

    #[test]
    fn control_retries_and_early_exports_do_not_change_generation() -> Result<()> {
        let g = CsrGraph::from_edges(Some(3), &[(1, 0, 4.), (2, 0, 2.)], true)?;
        let shard = RangePartitioner.partition_csr(&g, 1)?.remove(0);
        let peers = PeerSet::configured();
        let call = |round, action| {
            let req = Request::new(71, 0, Algorithm::Labels, round, action);
            serve(71, &shard, &Engine::Cpu, &peers, None, &req.body()?)
        };
        assert!(call(1, Action::Step).is_err());
        let setup = |directed| {
            call(
                0,
                Action::Prepare {
                    owners: vec![],
                    directed,
                },
            )
        };
        setup(true)?;
        setup(true)?;
        assert!(setup(false).is_err());
        assert!(call(2, Action::Step).is_err());
        let report = call(1, Action::Step)?;
        assert_eq!(report, call(1, Action::Step)?);
        assert!(call(1, Action::Export { page: 0 }).is_err());
        assert!(call(0, Action::Score).is_err());
        let score = call(1, Action::Score)?;
        assert_eq!(score, call(1, Action::Score)?);
        assert!(call(2, Action::Step).is_err());
        let data = call(1, Action::Export { page: 0 })?;
        let key = |round| Request::new(71, 0, Algorithm::Labels, round, Action::Export { page: 0 });
        assert!(key(2).receive(data.clone(), 3, 3).is_err());
        assert!(key(1).receive(data.clone(), 2, 3).is_err());
        let page = key(1).receive(data, 3, 3)?;
        assert_eq!(page.values.values().as_ref(), &[1, 0, 0]);
        assert_eq!(
            page.strength
                .ok_or_else(|| invalid("missing strengths"))?
                .values()
                .as_ref(),
            &[3., 2., 1.]
        );
        Ok(())
    }

    #[test]
    fn labels_remain_exact_above_float_precision_and_corrupt_pages_fail() -> Result<()> {
        let key = Request::new(
            2,
            1,
            Algorithm::Labels,
            5,
            Action::Read {
                destination: 0,
                digest: "x".into(),
                page: 1,
            },
        );
        let value = (1 << 24) + 1;
        let data = key.encode(Values {
            values: UInt32Array::from(vec![value]),
            strength: None,
        })?;
        assert_eq!(
            key.receive(data.clone(), 1, 1 << 25)?.values.value(0),
            value
        );
        assert!(key.receive(data.clone(), 1, value as usize).is_err());
        assert!(
            key.receive(data.slice(..data.len() - 1), 1, 1 << 25)
                .is_err()
        );
        Ok(())
    }
}
