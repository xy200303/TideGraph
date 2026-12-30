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

/// Append-only table. A growth lease covers buckets, control bytes and
/// alignment while the old table is still live. Access within capacity is
/// local. No mutable deref: callers cannot accidentally grow without admission.
pub(super) struct SearchMap<K, V> {
    values: ahash::AHashMap<K, V>,
    lease: Option<crate::WorkspaceLease>,
    work: crate::Workspace,
}

impl<K, V> std::ops::Deref for SearchMap<K, V> {
    type Target = ahash::AHashMap<K, V>;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl<K: Eq + std::hash::Hash, V> SearchMap<K, V> {
    pub fn new(work: &crate::Workspace) -> Self {
        Self {
            values: ahash::AHashMap::new(),
            lease: None,
            work: work.clone(),
        }
    }

    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.values.get_mut(key)
    }

    #[cold]
    fn grow(&mut self) -> Result<()> {
        // Hash tables keep at least one empty bucket, then 1/8 slack.
        // Reserve for a power-of-two group including the control tail.
        let required = self.values.len().checked_add(1).ok_or_else(overflow)?;
        let buckets = required
            .checked_mul(8)
            .ok_or_else(overflow)?
            .div_ceil(7)
            .max(4)
            .checked_next_power_of_two()
            .ok_or_else(overflow)?;
        let bytes = buckets
            .checked_mul(size_of::<(K, V)>() + 1)
            .and_then(|v| v.checked_add(32 + align_of::<(K, V)>()))
            .ok_or_else(overflow)?;
        let next = self.work.lease_bytes(bytes)?;
        self.values
            .try_reserve(1)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        if self.values.capacity() >= buckets {
            return Err(Error::Internal("unexpected search table capacity".into()));
        }
        self.lease = Some(next);
        Ok(())
    }

    pub fn entry(&mut self, key: K) -> Result<std::collections::hash_map::Entry<'_, K, V>> {
        if self.values.len() == self.values.capacity() && !self.values.contains_key(&key) {
            self.grow()?;
        }
        Ok(self.values.entry(key))
    }

    pub fn insert(&mut self, key: K, value: V) -> Result<()> {
        match self.entry(key)? {
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                slot.insert(value);
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(value);
            }
        }
        Ok(())
    }
}

impl<K: Eq + std::hash::Hash> SearchMap<K, ()> {
    pub fn mark(&mut self, key: K) -> Result<bool> {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.entry(key)? {
            slot.insert(());
            return Ok(true);
        }
        Ok(false)
    }
}

pub(super) struct Frontier {
    queue: std::collections::VecDeque<u32>,
    lease: Option<crate::WorkspaceLease>,
    work: crate::Workspace,
}

impl Frontier {
    pub fn new(work: &crate::Workspace) -> Self {
        Self {
            queue: Default::default(),
            lease: None,
            work: work.clone(),
        }
    }
    pub fn pop_front(&mut self) -> Option<u32> {
        self.queue.pop_front()
    }
    pub fn push_back(&mut self, id: u32) -> Result<()> {
        let n = self.queue.len();
        if n == self.queue.capacity() {
            let target = n.checked_mul(2).ok_or_else(overflow)?.max(4);
            let next = self
                .work
                .lease_bytes(target.checked_mul(size_of::<u32>()).ok_or_else(overflow)?)?;
            self.queue
                .try_reserve_exact(target - n)
                .map_err(|e| Error::Runtime(e.to_string()))?;
            self.lease = Some(next);
        }
        self.queue.push_back(id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frontier_replacement_needs_both_buffers_and_keeps_fifo_on_failure() -> Result<()> {
        let budget = ResourceBudget::new("frontier", [(Resource::Host, 60)]);
        let mut queue = Frontier::new(&crate::Workspace::new(&budget));
        for id in 0..4 {
            queue.push_back(id)?;
        }
        // Four old plus eight new u32 slots. Floor(0.8 * 59) is one byte short.
        budget.set_limit(Resource::Host, Some(59))?;
        assert!(matches!(
            queue.push_back(4),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 16);
        budget.set_limit(Resource::Host, Some(60))?;
        queue.push_back(4)?;
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 32);
        for id in 0..5 {
            assert_eq!(queue.pop_front(), Some(id));
        }
        drop(queue);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn concurrent_growth_failure_preserves_entries_and_releases_capacity() -> Result<()> {
        let budget = ResourceBudget::new("search", [(Resource::Host, 4096)]);
        let work = crate::Workspace::new(&budget);
        let mut ids = SearchMap::new(&work);
        for id in 0u32..3 {
            ids.insert(id, id)?;
        }
        let used = budget.usage(Resource::Host)?.reserved_bytes;
        let other = work.lease_bytes(4096 * 4 / 5 - used)?;
        ids.insert(1, 42)?;
        assert!(matches!(
            ids.insert(3, 3),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(ids.len(), 3);
        assert_eq!(ids.get(&1), Some(&42));
        drop(other);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, used);
        ids.insert(3, 3)?;
        drop(ids);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        Ok(())
    }
}
