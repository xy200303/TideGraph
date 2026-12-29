//! One reclaimable incoming index per immutable CSR. Readers pin its arrays.
//! A warm read never acquires the build lock or probes physical memory.
use super::CsrGraph;
use crate::{Error, Headroom, Reservation, Resident, Resource, Result};
use arc_swap::ArcSwapOption;
use std::sync::{Arc, Mutex};

/// The shared owner holds the quota until the last reader releases the arrays.
#[derive(Debug)]
pub struct IncomingCscIndex {
    pub indptr: Vec<usize>,
    pub srcs: Vec<u32>,
    /// Original CSR position. Parallel edges remain distinct.
    pub edge_ids: Vec<usize>,
    pub in_degrees: Vec<u32>,
    _quota: Resident,
}

impl IncomingCscIndex {
    pub fn storage_bytes(&self) -> usize {
        (self.indptr.capacity() + self.edge_ids.capacity()) * size_of::<usize>()
            + (self.srcs.capacity() + self.in_degrees.capacity()) * size_of::<u32>()
    }
}

#[derive(Debug)]
pub(crate) struct CscCache {
    current: ArcSwapOption<IncomingCscIndex>,
    // Serializes first build, registration and removal. Never lock the budget
    // while waiting for this gate. Reclaim skips any build in progress.
    registered: Mutex<bool>,
}

impl CscCache {
    fn new() -> Self {
        Self {
            current: ArcSwapOption::empty(),
            registered: Mutex::new(false),
        }
    }
}

impl crate::budget::Reclaimable for CscCache {
    fn idle_bytes(&self) -> usize {
        self.current
            .load_full()
            .filter(|value| Arc::strong_count(value) == 2)
            .map_or(0, |value| value.storage_bytes())
    }

    fn release_idle(&self, _target_bytes: usize) -> Result<usize> {
        let Ok(_guard) = self.registered.try_lock() else {
            return Ok(0);
        };
        let Some(owner) = self.current.swap(None) else {
            return Ok(0);
        };
        // A concurrent reader either has a strong reference, or waits for
        // this gate and rechecks the slot. Never rebuild behind a pinned copy.
        Ok(match Arc::try_unwrap(owner) {
            Ok(index) => index.storage_bytes(),
            Err(active) => {
                self.current.store(Some(active));
                0
            }
        })
    }
}

fn zeros<T: Copy + Default>(count: usize) -> Result<Vec<T>> {
    let mut array = Vec::new();
    array
        .try_reserve_exact(count)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    array.resize(count, T::default());
    Ok(array)
}

fn dimensions_error() -> Error {
    Error::InvalidArgument("incoming CSC requires square, u32-addressable CSR rows".into())
}

impl CsrGraph {
    /// Byte size of the four arrays, also the construction peak. Counting and
    /// placement reuse the final degree and indptr arrays.
    pub fn incoming_csc_bytes(&self) -> Result<usize> {
        let word = size_of::<usize>();
        self.num_nodes
            .checked_add(self.indices.len())
            .and_then(|n| n.checked_mul(word + size_of::<u32>()))
            .and_then(|bytes| bytes.checked_add(word))
            .ok_or_else(dimensions_error)
    }

    /// Inspect a published layout without allocating or building it.
    pub fn cached_incoming_csc(&self) -> Option<Arc<IncomingCscIndex>> {
        self.csc_cache.get()?.current.load_full()
    }

    pub fn incoming_csc(&self) -> Result<Arc<IncomingCscIndex>> {
        if let Some(value) = self.cached_incoming_csc() {
            return Ok(value);
        }
        Ok(self.incoming_csc_with_workspace(0)?.0)
    }

    /// Admit private arrays and any missing index in one decision. A caller
    /// must keep both owners alive while using their respective allocations.
    pub fn incoming_csc_with_workspace(
        &self,
        workspace_bytes: usize,
    ) -> Result<(Arc<IncomingCscIndex>, Reservation)> {
        let budget = self.resource_budget();
        let reserve = |index_bytes| {
            budget.reserve_measured(
                &[
                    (Resource::Host, index_bytes),
                    (Resource::Host, workspace_bytes),
                ],
                Headroom::measure_host,
            )
        };
        let slot = self.csc_cache.get_or_init(|| Arc::new(CscCache::new()));
        if let Some(existing) = slot.current.load_full() {
            return Ok((existing, reserve(0)?));
        }
        let mut registered = slot
            .registered
            .lock()
            .map_err(|_| Error::Internal("CSC build lock poisoned".into()))?;
        if let Some(existing) = slot.current.load_full() {
            return Ok((existing, reserve(0)?));
        }
        let bytes = self.incoming_csc_bytes()?;
        let mut quota = reserve(bytes)?;
        let index = Arc::new(self.build_csc(quota.split(Resource::Host, bytes)?)?);
        if !*registered {
            budget.register_csc(slot)?;
            *registered = true;
        }
        slot.current.store(Some(Arc::clone(&index)));
        Ok((index, quota))
    }

    fn build_csc(&self, quota: Reservation) -> Result<IncomingCscIndex> {
        crate::ExecutionWork::build_csc();
        let n = self.num_nodes;
        let edges = self.indices.len();
        if n > u32::MAX as usize
            || self.indptr.len() != n + 1
            || self.indptr.first() != Some(&0)
            || self
                .indptr
                .last()
                .copied()
                .and_then(|v| usize::try_from(v).ok())
                != Some(edges)
            || self.weights.len() != edges
        {
            return Err(dimensions_error());
        }
        let mut in_degrees = zeros::<u32>(n)?;
        for &v in &self.indices {
            let count = in_degrees
                .get_mut(v as usize)
                .ok_or_else(dimensions_error)?;
            *count = count.checked_add(1).ok_or_else(dimensions_error)?;
        }
        let mut indptr = zeros::<usize>(n + 1)?;
        for (v, &degree) in in_degrees.iter().enumerate() {
            indptr[v + 1] = indptr[v] + degree as usize;
        }
        let mut srcs = zeros::<u32>(edges)?;
        let mut edge_ids = zeros::<usize>(edges)?;
        for (u, range) in self.indptr.windows(2).enumerate() {
            let (start, end) = (range[0] as usize, range[1] as usize);
            let row = self.indices.get(start..end).ok_or_else(dimensions_error)?;
            for (i, &v) in row.iter().enumerate() {
                let cursor = &mut indptr[v as usize];
                srcs[*cursor] = u as u32;
                edge_ids[*cursor] = start + i;
                *cursor += 1;
            }
        }
        // Each cursor now holds the end of its column, including empty columns.
        indptr.copy_within(..n, 1);
        indptr[0] = 0;
        let bytes = self.incoming_csc_bytes()?;
        Ok(IncomingCscIndex {
            indptr,
            srcs,
            edge_ids,
            in_degrees,
            _quota: quota.into_resident(bytes)?,
        })
    }
}

#[cfg(test)]
mod tests;
