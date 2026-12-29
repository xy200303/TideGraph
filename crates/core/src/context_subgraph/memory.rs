//! Reserve on growth, outside the per-edge fast path. Only the final vectors
//! and compact graph keep a charge after the query returns.
use crate::ResultBuffer;
use crate::{Error, Headroom, Reservation, Resource, ResourceBudget, Result};
use std::sync::Arc;

pub(super) fn overflow() -> Error {
    Error::InvalidArgument("subgraph workspace size overflow".into())
}

pub(super) fn reserve(budget: &Arc<ResourceBudget>, bytes: usize) -> Result<Reservation> {
    if bytes == 0 {
        return budget.reserve(&[]);
    }
    budget.reserve_measured(&[(Resource::Host, bytes)], Headroom::measure_host)
}

pub(super) struct Buffer<T> {
    pub values: Vec<T>,
    quota: Reservation,
}

impl<T> Buffer<T> {
    pub fn with_capacity(budget: &Arc<ResourceBudget>, len: usize, labels: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .and_then(|v| v.checked_add(labels))
            .ok_or_else(overflow)?;
        let quota = reserve(budget, bytes)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        if values.capacity() != len {
            return Err(Error::Internal(
                "unexpected subgraph buffer capacity".into(),
            ));
        }
        Ok(Self { values, quota })
    }

    pub fn push(&mut self, value: T, limit: usize) -> Result<()> {
        if self.values.len() == self.values.capacity() {
            let old = self.values.len();
            let next = old.saturating_mul(2).max(4).min(limit);
            if next <= old {
                return Err(overflow());
            }
            // The allocator may have to keep both the old and new allocation.
            let bytes = next.checked_mul(size_of::<T>()).ok_or_else(overflow)?;
            self.quota
                .grow_measured(&[(Resource::Host, bytes)], Headroom::measure_host)?;
            self.values
                .try_reserve_exact(next - old)
                .map_err(|e| Error::Runtime(e.to_string()))?;
            if self.values.capacity() != next {
                return Err(Error::Internal(
                    "unexpected subgraph buffer capacity".into(),
                ));
            }
            let retained = self.quota.held_bytes(Resource::Host) - old * size_of::<T>();
            self.quota.shrink_host_to(retained)?;
        }
        self.values.push(value);
        Ok(())
    }

    pub fn finish(self) -> Result<ResultBuffer<T>> {
        let bytes = self.quota.held_bytes(Resource::Host);
        ResultBuffer::with_owned_bytes(self.values, self.quota, bytes)
    }
}

/// Preflight temporary ordered tuples, sort keys and the compact output CSR.
/// Each undirected non-loop contributes two slots. Optional origin IDs take
/// one i64 only when at least one input edge carries a nonzero sequence.
pub(super) fn compact_bytes(
    nodes: usize,
    labels: Option<usize>,
    edges: &[super::ContextEdge],
    directed: bool,
    temporal: bool,
) -> Result<usize> {
    let n = nodes as u128;
    let e = edges.len() as u128;
    let slots = if directed {
        e
    } else {
        e + edges.iter().filter(|e| e.src != e.dst).count() as u128
    };
    let stamp = if temporal { 8 } else { 0 };
    let origin = if edges.iter().any(|e| e.edge_seq_id != 0) {
        8
    } else {
        0
    };
    let labels = labels.map_or(0, |b| b as u128 + n * size_of::<String>() as u128);
    let tuples = e * (size_of::<(u32, u32, f32, u16, i64)>() as u128 + stamp);
    let fixed = labels + tuples + 8 * (n + 1) + 2 * n;
    let sort = slots * size_of::<(u32, usize)>() as u128;
    let columns = slots * (10 + stamp + origin);
    let work = (sort + n * size_of::<usize>() as u128)
        .max(sort + columns)
        .max(columns + 4 * n);
    usize::try_from(fixed + work).map_err(|_| overflow())
}
