//! Control replies contain only the residual and counters. Flat Float32
//! pages are keyed by the complete job scope, generation and column.
use super::ipc::{Scope, invalid};
use crate::{
    PullStats,
    memory::reserve,
    ops::rank::{Exchange, PAGE_ROWS, page_range},
    protocol::{OP_PROPAGATE_CONTROL, Payload, ipc, lists},
};
use arrow_array::Float32Array;
use arrow_schema::DataType::Float32;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering::Relaxed},
};
use tg_core::Result;

const KEY: &str = "tg.propagation.states";
const LIMIT: usize = 8192;
const VALUES: ipc::Layout = &[("states", Float32)];

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) enum Action {
    Advance,
    Boundary {
        destination: usize,
        digest: String,
        page: usize,
    },
    Export(usize),
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    pub scope: Scope,
    pub round: u32,
    pub action: Action,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Report {
    // Min/max propagation can carry infinite states. Preserve infinite
    // residuals and the exact f64 representation on the control channel.
    pub residual_bits: u64,
    pub traffic: PullStats,
}

impl Report {
    pub fn residual(self) -> Result<f64> {
        let diff = f64::from_bits(self.residual_bits);
        if diff.is_nan() || diff < 0. {
            return Err(invalid("invalid residual"));
        }
        Ok(diff)
    }
}

impl Request {
    pub fn new(scope: Scope, round: u32, action: Action) -> Self {
        Self {
            scope,
            round,
            action,
        }
    }
    pub fn body(&self) -> Result<Bytes> {
        Ok(serde_json::to_vec(self)?.into())
    }
    pub fn parse(body: &[u8]) -> Result<Self> {
        if body.len() > LIMIT {
            return Err(invalid("oversized command"));
        }
        Ok(serde_json::from_slice(body)?)
    }

    pub fn report(&self, data: Bytes) -> Result<Report> {
        if data.len() > LIMIT {
            return Err(invalid("oversized step receipt"));
        }
        let (key, report): (Self, Report) = serde_json::from_slice(&data)?;
        if key != *self || !matches!(self.action, Action::Advance) {
            return Err(invalid("wrong step receipt"));
        }
        report.residual()?;
        Ok(report)
    }

    pub(super) fn encode(&self, values: Float32Array) -> Result<Bytes> {
        ipc::encode(KEY, LIMIT, self, VALUES, vec![Arc::new(values)]).map(Payload::into_bytes)
    }

    pub fn decode(&self, data: Bytes, count: usize) -> Result<Float32Array> {
        if count > PAGE_ROWS
            || data.len() > ipc::encoded_bound(4 * count, LIMIT)
            || matches!(self.action, Action::Advance)
        {
            return Err(invalid("unexpected state page"));
        }
        let (_, batch) = ipc::read(KEY, LIMIT, data, |key: &Self| {
            if key != self {
                return Err(invalid("wrong state identity"));
            }
            Ok(VALUES)
        })?;
        let values = lists::column::<Float32Array>(&batch, 0)?;
        if values.len() != count {
            return Err(invalid("wrong state length"));
        }
        Ok(values.clone())
    }
}

// B distinct requested remote rows, C channels. Q = sum ceil(b_ij*C /
// PAGE_ROWS) over directed subscriptions. The initial mirrors are already
// installed. Each subsequent dependent round reads 4*B*C value bytes in Q
// peer requests. See TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY.
pub(super) fn fetch(
    scope: &Scope,
    exchange: &Exchange,
    round: u32,
    apply: impl FnMut(&[u32], std::ops::Range<usize>, Float32Array) -> Result<()>,
) -> Result<PullStats> {
    let c = scope.channels;
    let words = exchange
        .slots
        .checked_mul(c)
        .ok_or_else(|| invalid("mirror size overflow"))?;
    let _scratch = reserve(4 * words.min(8 * PAGE_ROWS))?;
    let (tx, rx, calls) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let batches = exchange.pages_scaled(
        c,
        |peer, page, count| {
            let route = &exchange.routes.incoming[peer];
            let req = Request::new(
                scope.owner(route.owner),
                round,
                Action::Boundary {
                    destination: scope.rank,
                    digest: route.digest.clone(),
                    page,
                },
            );
            let pool = exchange
                .pool
                .as_ref()
                .ok_or_else(|| invalid("missing subscription"))?;
            let body = pool.call(
                peer,
                OP_PROPAGATE_CONTROL,
                scope.job,
                req.body()?,
                &tx,
                &rx,
                &calls,
            )?;
            req.decode(body, count)
        },
        apply,
    )?;
    Ok(PullStats {
        boundary_batches: batches,
        boundary_value_bytes: 4 * words as u64,
        peer_requests: calls.load(Relaxed),
        peer_tx_bytes: tx.load(Relaxed),
        peer_rx_bytes: rx.load(Relaxed),
        ..Default::default()
    })
}

pub(super) fn boundary(
    values: &[f32],
    indices: &[u32],
    channels: usize,
    page: usize,
) -> Result<Float32Array> {
    let len = indices
        .len()
        .checked_mul(channels)
        .ok_or_else(|| invalid("boundary size overflow"))?;
    let range = page_range(len, page)?;
    Ok(Float32Array::from_iter_values(range.map(|i| {
        let row = indices[i / channels] as usize;
        values[row * channels + i % channels]
    })))
}
