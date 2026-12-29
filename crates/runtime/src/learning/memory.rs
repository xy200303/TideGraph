use std::sync::Arc;
use tg_core::{Error, Headroom, Reservation, Resource::Host, ResourceBudget, Result, ResultBuffer};

pub(super) fn overflow() -> Error {
    Error::InvalidArgument("sample workspace size overflow".into())
}

/// One quota for the decode slot, per-hop scratch and final output columns.
/// Only growth and ownership transfers touch the worker's shared counters.
pub(super) struct Workspace {
    quota: Reservation,
    limit: usize,
    live: usize,
    pub peak_bytes: usize,
    pub chunk_reads: usize,
}

impl Workspace {
    pub fn new(budget: &Arc<ResourceBudget>, limit: usize, window: usize) -> Result<Self> {
        let mut work = Self {
            quota: budget.reserve(&[])?,
            limit,
            live: 0,
            peak_bytes: 0,
            chunk_reads: 0,
        };
        work.reserve(window)?;
        Ok(work)
    }

    pub(super) fn reserve(&mut self, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.limit - self.live {
            return Err(Error::BudgetExceeded {
                worker: "neighbor sample".into(),
                resource: Host,
                requested_bytes: bytes,
                available_bytes: Some(self.limit - self.live),
            });
        }
        self.quota
            .grow_measured(&[(Host, bytes)], Headroom::measure_host)?;
        self.live += bytes;
        self.peak_bytes = self.peak_bytes.max(self.live);
        Ok(())
    }

    pub fn vector<T>(&mut self, len: usize) -> Result<Vec<T>> {
        self.reserve(len.checked_mul(size_of::<T>()).ok_or_else(overflow)?)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|err| Error::Runtime(err.to_string()))?;
        if values.capacity() != len {
            return Err(Error::Internal("unexpected sample vector capacity".into()));
        }
        Ok(values)
    }

    pub fn release<T>(&mut self, scratch: Vec<T>) -> Result<()> {
        let bytes = scratch.capacity() * size_of::<T>();
        drop(scratch);
        if bytes > 0 {
            drop(self.quota.split(Host, bytes)?);
            self.live -= bytes;
        }
        Ok(())
    }

    pub fn output<T: Copy>(&mut self, column: Vec<T>) -> Result<ResultBuffer<T>> {
        self.quota.take_buffer(column)
    }
}
