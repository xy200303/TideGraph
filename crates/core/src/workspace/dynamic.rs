//! Task-scoped dynamic operator workspace and owned growable buffers.
//!
//! Operators allocate, grow, clear, shrink, and hand off large buffers at phase or batch
//! boundaries through [`Workspace`] and [`WorkspaceBuffer`]. Inner node and edge loops borrow
//! plain slices (`&[T]` / `&mut [T]`) without taking budget locks or probing host memory.

use crate::{
    CancellationToken, Error, Headroom, Reservation, Resource, ResourceBudget, Result,
    ResultBuffer, workspace::PAGE_NODES, workspace::PriorityQueue,
};
use std::{
    ops::{Deref, DerefMut},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

fn overflow() -> Error {
    Error::InvalidArgument("workspace buffer capacity overflow".into())
}

/// Task-level resource handle passed to compute kernels by the runtime or storage view.
///
/// Creating a [`Workspace`] performs zero heap allocations. Each [`WorkspaceBuffer`] or
/// [`PriorityQueue`] acquired from it tracks its own [`Reservation`] against the shared
/// worker [`ResourceBudget`] and releases quota automatically on drop.
#[derive(Debug, Clone)]
pub struct Workspace {
    budget: Arc<ResourceBudget>,
    cancellation: CancellationToken,
    counter: Option<Arc<AtomicUsize>>,
}

impl crate::CsrGraph {
    pub fn workspace(&self) -> Workspace {
        Workspace::new(self.resource_budget())
    }
}

impl crate::DiskGraphCatalog {
    pub fn workspace(&self) -> Workspace {
        Workspace::new(self.resource_budget())
    }
}

impl Workspace {
    /// Standalone builders use the process worker. Mounted graphs supply
    /// their own workspace so a worker's limits are preserved.
    pub fn local() -> Self {
        Self::new(crate::process_budget())
    }

    /// Bind a dynamic workspace to `budget` with an uncancelled default token.
    pub fn new(budget: &Arc<ResourceBudget>) -> Self {
        Self {
            budget: Arc::clone(budget),
            cancellation: CancellationToken::default(),
            counter: None,
        }
    }

    /// Bind a dynamic workspace to `budget` and an explicit task [`CancellationToken`].
    pub fn with_cancellation(
        budget: &Arc<ResourceBudget>,
        cancellation: CancellationToken,
    ) -> Self {
        Self {
            budget: Arc::clone(budget),
            cancellation,
            counter: None,
        }
    }

    /// Opt in for one call. Nested jobs have independent counters even if
    /// they share a worker. Only capacity changes touch the counter.
    pub fn observed(&self) -> Self {
        Self {
            counter: Some(Arc::new(AtomicUsize::new(0))),
            ..self.clone()
        }
    }

    pub fn capacity_growths(&self) -> usize {
        self.counter
            .as_ref()
            .map_or(0, |n| n.load(Ordering::Relaxed))
    }

    /// Check whether the owning task has been cancelled.
    #[inline]
    pub fn check_cancelled(&self) -> Result<()> {
        self.cancellation.check()
    }

    /// Borrow the task [`CancellationToken`].
    #[inline]
    pub fn cancellation(&self) -> &CancellationToken {
        &self.cancellation
    }

    /// Create an empty growable [`WorkspaceBuffer`] holding zero reserved bytes initially.
    pub fn buffer<T>(&self) -> Result<WorkspaceBuffer<T>> {
        self.cancellation.check()?;
        Ok(WorkspaceBuffer {
            values: Vec::new(),
            quota: self.budget.reserve(&[])?,
            counter: self.counter.clone(),
        })
    }

    /// Create an empty [`WorkspaceBuffer`] with exact pre-admitted capacity for `capacity` items.
    pub fn with_capacity<T>(&self, capacity: usize) -> Result<WorkspaceBuffer<T>> {
        let mut buf = self.buffer::<T>()?;
        buf.try_reserve_exact(capacity)?;
        Ok(buf)
    }

    /// Allocate and initialize `len` elements with `value`, checking cancellation across pages.
    pub fn alloc_filled<T: Copy>(&self, len: usize, value: T) -> Result<WorkspaceBuffer<T>> {
        let mut buf = self.with_capacity::<T>(len)?;
        while buf.values.len() < len {
            self.cancellation.check()?;
            let next = buf.values.len().saturating_add(64 * PAGE_NODES).min(len);
            buf.values.resize(next, value);
        }
        Ok(buf)
    }

    /// Prefer exact-size iterators. Unknown lengths use the normal growth policy.
    pub fn collect<T>(&self, items: impl IntoIterator<Item = T>) -> Result<WorkspaceBuffer<T>> {
        let iter = items.into_iter();
        let mut out = self.with_capacity(iter.size_hint().0)?;
        for item in iter {
            out.push(item)?;
        }
        Ok(out)
    }

    /// Indexed Rayon producers report an exact length. Rayon writes directly
    /// into the preallocated slots, preserving input order and the capacity grant.
    pub fn parallel<T: Send>(
        &self,
        iter: impl rayon::iter::IndexedParallelIterator<Item = T>,
    ) -> Result<WorkspaceBuffer<T>> {
        let mut out = self.with_capacity(iter.len())?;
        iter.collect_into_vec(&mut out.values);
        Ok(out)
    }

    pub fn copy<T: Copy>(&self, source: &[T]) -> Result<WorkspaceBuffer<T>> {
        let mut out = self.with_capacity(source.len())?;
        out.extend_from_slice(source)?;
        Ok(out)
    }

    pub fn deque<T>(&self, capacity: usize) -> Result<super::Queue<T>> {
        self.check_cancelled()?;
        super::Queue::new(&self.budget, capacity)
    }

    /// Create a budget-tracked [`PriorityQueue`] bound to the same shared worker budget.
    pub fn priority_queue<T: Ord>(&self) -> Result<PriorityQueue<T>> {
        self.cancellation.check()?;
        PriorityQueue::new(&self.budget)
    }

    /// Allocate optional scratch only from spare capacity. A refused allocation
    /// releases the lease and allows the algorithm to run without this optimization.
    pub fn try_alloc_spare<T: Copy>(
        &self,
        len: usize,
        value: T,
    ) -> Result<Option<WorkspaceBuffer<T>>> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(overflow)?;
        let Some(mut lease) = self.try_lease_spare_bytes(bytes)? else {
            return Ok(None);
        };
        let Some(mut buf) = lease.try_buffer(len)? else {
            return Ok(None);
        };
        while buf.len() < len {
            self.check_cancelled()?;
            let end = buf.len().saturating_add(64 * PAGE_NODES).min(len);
            buf.resize(end, value)?;
        }
        Ok(Some(buf))
    }

    fn lease(&self, quota: Reservation) -> WorkspaceLease {
        WorkspaceLease {
            quota,
            counter: self.counter.clone(),
        }
    }

    /// Acquire a scoped host-byte reservation for bounded decode or I/O windows without
    /// allocating a duplicate scratch `Vec`.
    pub fn lease_bytes(&self, bytes: usize) -> Result<WorkspaceLease> {
        self.cancellation.check()?;
        let quota = self
            .budget
            .reserve_measured(&[(Resource::Host, bytes)], Headroom::measure_host)?;
        Ok(self.lease(quota))
    }

    /// Try to acquire a scoped host-byte reservation using only currently available spare headroom,
    /// returning `Ok(None)` without evicting clean caches when headroom is insufficient.
    pub fn try_lease_spare_bytes(&self, bytes: usize) -> Result<Option<WorkspaceLease>> {
        self.cancellation.check()?;
        let mut quota = self.budget.reserve(&[])?;
        match quota.grow_spare(&[(Resource::Host, bytes)], Headroom::measure_host) {
            Ok(()) => Ok(Some(self.lease(quota))),
            Err(Error::BudgetExceeded { .. }) => Ok(None),
            Err(err) => Err(err),
        }
    }
}

/// Scoped host-byte reservation for bounded decode or I/O windows managed by [`Workspace`]
/// without allocating a duplicate scratch `Vec`.
#[derive(Debug)]
pub struct WorkspaceLease {
    pub(super) quota: Reservation,
    counter: Option<Arc<AtomicUsize>>,
}

impl From<Reservation> for WorkspaceLease {
    fn from(quota: Reservation) -> Self {
        Self {
            quota,
            counter: None,
        }
    }
}

impl WorkspaceLease {
    /// Split a group locally. No further shared admission or probing.
    pub fn buffer<T>(&mut self, capacity: usize) -> Result<WorkspaceBuffer<T>> {
        self.try_buffer(capacity)?
            .ok_or_else(|| Error::Runtime("workspace allocation failed".into()))
    }

    pub fn filled<T: Copy>(&mut self, len: usize, value: T) -> Result<WorkspaceBuffer<T>> {
        let mut buf = self.buffer(len)?;
        buf.values.resize(len, value);
        Ok(buf)
    }

    pub fn init<T>(&mut self, len: usize, init: impl FnMut() -> T) -> Result<WorkspaceBuffer<T>> {
        let mut buf = self.buffer(len)?;
        buf.values.resize_with(len, init);
        Ok(buf)
    }

    /// Carve a typed buffer from an already admitted group. Allocation refusal
    /// leaves the lease untouched, so an optional group can be dropped as a unit.
    pub fn try_buffer<T>(&mut self, capacity: usize) -> Result<Option<WorkspaceBuffer<T>>> {
        let width = size_of::<T>();
        let bytes = capacity
            .checked_mul(width)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(overflow)?;
        if bytes > self.reserved_bytes() {
            return Err(Error::InvalidArgument(
                "buffer exceeds workspace lease".into(),
            ));
        }
        let mut values = Vec::new();
        if values.try_reserve_exact(capacity).is_err() {
            return Ok(None);
        }
        let actual = values.capacity().checked_mul(width).ok_or_else(overflow)?;
        // Allocator slack belongs to this buffer, never to its siblings.
        if actual > bytes {
            match self
                .quota
                .grow_spare(&[(Resource::Host, actual - bytes)], Headroom::measure_host)
            {
                Err(Error::BudgetExceeded { .. }) => return Ok(None),
                result => result?,
            }
        }
        let quota = if actual == 0 {
            self.quota.budget().reserve(&[])?
        } else {
            self.quota.split(Resource::Host, actual)?
        };
        if actual != 0
            && let Some(n) = &self.counter
        {
            n.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(WorkspaceBuffer {
            counter: self.counter.clone(),
            values,
            quota,
        }))
    }

    /// Host bytes currently held by this lease.
    #[inline]
    pub fn reserved_bytes(&self) -> usize {
        self.quota.held_bytes(Resource::Host)
    }
}

/// Owned dynamic buffer whose [`ResourceBudget`] reservation always matches its live heap capacity.
#[derive(Debug)]
pub struct WorkspaceBuffer<T> {
    values: Vec<T>,
    quota: Reservation,
    counter: Option<Arc<AtomicUsize>>,
}

impl<T> WorkspaceBuffer<T> {
    /// Current initialized element count.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// True when `len() == 0` (even if reusable capacity is retained).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Total admitted element capacity currently owned by this buffer.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    /// Remaining element slots available without touching [`ResourceBudget`].
    #[inline]
    pub fn spare_capacity(&self) -> usize {
        self.values.capacity() - self.values.len()
    }

    /// Host bytes currently reserved by this buffer's underlying [`Reservation`].
    #[inline]
    pub fn reserved_bytes(&self) -> usize {
        self.quota.held_bytes(Resource::Host)
    }

    /// Borrow initialized elements as a slice for hot-loop computation.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    /// Mutably borrow initialized elements as a slice for hot-loop computation.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.values
    }

    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        self.values.pop()
    }

    pub fn retain(&mut self, keep: impl FnMut(&T) -> bool) {
        self.values.retain(keep);
    }

    pub fn dedup(&mut self)
    where
        T: PartialEq,
    {
        self.values.dedup();
    }

    pub fn swap_remove(&mut self, index: usize) -> T {
        self.values.swap_remove(index)
    }

    pub fn drain(&mut self) -> std::vec::Drain<'_, T> {
        self.values.drain(..)
    }

    /// Consume the buffer at an API boundary whose caller owns the returned column.
    pub fn into_column(self) -> Vec<T> {
        self.values
    }

    /// Clear all elements while retaining allocated heap capacity and its host reservation.
    #[inline]
    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// Truncate to `len` elements while retaining allocated heap capacity and its host reservation.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        self.values.truncate(len);
    }

    /// Reserve space for at least `additional` more elements, trying optional geometric doubling
    /// first and falling back to the exact required capacity when headroom is tight.
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
        self.reserve_internal(additional, true)
    }

    /// Reserve exact space for at least `additional` more elements without speculative doubling.
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<()> {
        self.reserve_internal(additional, false)
    }

    /// Append one element, growing geometrically only when `spare_capacity() == 0`.
    #[inline]
    pub fn push(&mut self, value: T) -> Result<()> {
        if self.values.len() == self.values.capacity() {
            self.grow(1, true)?;
        }
        self.values.push(value);
        Ok(())
    }

    /// Best-effort compaction. A full handoff never needs a second allocation.
    /// Keep the original buffer if there is no spare space for a smaller one.
    pub fn shrink_to_fit(&mut self) -> Result<()> {
        let width = size_of::<T>();
        if width == 0 || self.values.capacity() == self.values.len() {
            return Ok(());
        }
        if self.values.is_empty() {
            return self.release();
        }
        let len = self.values.len();
        let bytes = len.checked_mul(width).ok_or_else(overflow)?;
        let before = self.reserved_bytes();
        match self
            .quota
            .grow_spare(&[(Resource::Host, bytes)], Headroom::measure_host)
        {
            Err(Error::BudgetExceeded { .. }) => return Ok(()),
            Err(err) => return Err(err),
            Ok(()) => {}
        }
        let mut compact = Vec::new();
        if compact.try_reserve_exact(len).is_err() || compact.capacity() != len {
            drop(compact);
            self.quota.shrink_host_to(before)?;
            return Ok(());
        }
        compact.append(&mut self.values);
        self.values = compact;
        self.quota.shrink_host_to(bytes)?;
        Ok(())
    }

    /// Drop all elements, free the underlying heap allocation, and return its entire reservation.
    pub fn release(&mut self) -> Result<()> {
        self.values = Vec::new();
        if self.quota.held_bytes(Resource::Host) > 0 {
            self.quota.shrink_host_to(0)?;
        }
        Ok(())
    }

    #[inline]
    fn reserve_internal(&mut self, additional: usize, geometric: bool) -> Result<()> {
        if additional <= self.spare_capacity() {
            return Ok(());
        }
        self.grow(additional, geometric)
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, additional: usize, geometric: bool) -> Result<()> {
        let width = size_of::<T>();
        if width == 0 {
            self.values
                .try_reserve_exact(additional)
                .map_err(|e| Error::Runtime(format!("workspace allocation failed: {e}")))?;
            return Ok(());
        }
        let max_elems = (isize::MAX as usize) / width;
        let required_elems = self
            .values
            .len()
            .checked_add(additional)
            .filter(|&n| n <= max_elems)
            .ok_or_else(overflow)?;

        // If the buffer currently holds zero live elements, release its old allocation first
        // so resizing does not pay a transient old+new overlap peak.
        if self.values.is_empty() && self.values.capacity() > 0 {
            self.values = Vec::new();
            self.quota.shrink_host_to(0)?;
        }

        let old_cap = self.values.capacity();
        let preferred = if geometric {
            if old_cap == 0 {
                16.min(max_elems)
            } else {
                old_cap.saturating_mul(2).min(max_elems)
            }
        } else {
            required_elems
        };
        let values = &mut self.values;
        super::growth::reserve(
            &mut self.quota,
            width,
            required_elems,
            preferred,
            |target| {
                values.try_reserve_exact(target - values.len())?;
                Ok(values.capacity())
            },
        )?;
        if let Some(n) = &self.counter {
            n.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
}

impl<T: Copy> WorkspaceBuffer<T> {
    /// Resize to `new_len`, admitting additional capacity first when `new_len > capacity()`.
    pub fn resize(&mut self, new_len: usize, value: T) -> Result<()> {
        if new_len > self.values.len() {
            self.try_reserve_exact(new_len - self.values.len())?;
        }
        self.values.resize(new_len, value);
        Ok(())
    }

    /// Append a slice, admitting additional capacity once for the batch when needed.
    pub fn extend_from_slice(&mut self, items: &[T]) -> Result<()> {
        self.try_reserve(items.len())?;
        self.values.extend_from_slice(items);
        Ok(())
    }

    /// Move the allocation and its entire capacity grant together. Consumers
    /// may hold a short slice of a larger buffer, including through Arrow.
    pub fn into_result(self) -> Result<ResultBuffer<T>> {
        self.quota.into_buffer(self.values)
    }
}

impl<'a, T> IntoIterator for &'a WorkspaceBuffer<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut WorkspaceBuffer<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.values.iter_mut()
    }
}

impl<T> Deref for WorkspaceBuffer<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        &self.values
    }
}

impl<T> DerefMut for WorkspaceBuffer<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CsrGraph;
    use std::sync::{
        Barrier,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn empty_capacity_skips_probe_and_grouped_buffers_transfer_once() -> Result<()> {
        use crate::Resource::Host;
        let budget = ResourceBudget::new("group", [(Host, 50)]);
        let empty = budget.reserve_measured(&[(Host, 0)], || -> [(Resource, usize); 0] {
            panic!("empty probe")
        })?;
        drop(empty);
        let ws = Workspace::new(&budget).observed();
        let mut group = ws.lease_bytes(40)?;
        let mut first = group.filled(4, 7_u32)?;
        let second = group.init(3, || 9_u64)?;
        assert_eq!(group.reserved_bytes(), 0);
        assert!(group.buffer::<u8>(1).is_err());
        assert_eq!(ws.capacity_growths(), 2);
        first.clear();
        first.extend_from_slice(&[1, 2, 3, 4])?;
        assert_eq!(ws.capacity_growths(), 2);
        assert_eq!(budget.usage(Host)?.peak_bytes, 40);
        drop((second, group));
        let result = first.into_result()?;
        assert_eq!(budget.usage(Host)?.reserved_bytes, 16);
        assert_eq!(&*result, &[1, 2, 3, 4]);
        drop(result);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn deque_and_set_keep_data_after_denial() -> Result<()> {
        use crate::Resource::Host;
        let budget = ResourceBudget::new("bounded", [(Host, 4096)]);
        let ws = Workspace::new(&budget);
        let mut queue = ws.deque::<u32>(2)?;
        queue.push_back(3)?;
        queue.push_front(2)?;
        let mut set = ws.set::<u32>(3)?;
        for n in 0..3 {
            assert!(set.mark(n)?);
        }
        let held = budget.usage(Host)?.reserved_bytes;
        let other = ws.lease_bytes(4096 * 4 / 5 - held)?;
        assert!(!set.mark(1)?);
        assert!(matches!(set.mark(3), Err(Error::BudgetExceeded { .. })));
        assert!(matches!(
            queue.push_back(8),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(queue.pop_front(), Some(2));
        assert_eq!(queue.pop_back(), Some(3));
        assert_eq!(set.len(), 3);
        drop(other);
        assert_eq!(budget.usage(Host)?.reserved_bytes, held);
        assert!(set.mark(3)?);
        drop((queue, set));
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn two_4096_stages_handoff_release_regrant_and_zero_on_drop() -> Result<()> {
        // 10,240 B limit * 80% default watermark = 8,192 B usable ceiling.
        let budget = ResourceBudget::new("ws-8192", [(Resource::Host, 10_240)]);
        let ws = Workspace::new(&budget);

        // 1. First 4,096 B allocation succeeds.
        let out_buf = ws.alloc_filled::<u32>(1024, 7)?;
        assert_eq!(out_buf.len(), 1024);
        assert_eq!(out_buf.reserved_bytes(), 4096);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 4096);

        // 2. Growing workspace by a second 4,096 B scratch buffer succeeds (total = 8,192 B).
        let mut scratch = ws.buffer::<u32>()?;
        assert_eq!(scratch.reserved_bytes(), 0);
        scratch.resize(1024, 3)?;
        assert_eq!(scratch.reserved_bytes(), 4096);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 8192);

        // 3. Adding even 1 more byte is rejected cleanly without corrupting existing buffers.
        let mut extra = ws.buffer::<u8>()?;
        assert!(matches!(
            extra.try_reserve_exact(1),
            Err(Error::BudgetExceeded {
                resource: Resource::Host,
                requested_bytes: 1,
                available_bytes: Some(0),
                ..
            })
        ));
        assert_eq!(extra.len(), 0);
        assert_eq!(extra.reserved_bytes(), 0);
        assert_eq!(out_buf[0], 7);
        assert_eq!(scratch[1023], 3);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 8192);

        // 4. Hand off 4,096 B result and release 4,096 B temporary workspace.
        let delivered = out_buf.into_result()?;
        drop(scratch);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 4096);
        assert_eq!(budget.usage(Resource::Host)?.resident_bytes, 4096);

        // 5. Re-allocating 4,096 B now succeeds, and dropping all owners returns to 0 B.
        let second = ws.alloc_filled::<u32>(1024, 9)?;
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 8192);
        drop(second);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 4096);
        drop(delivered);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        assert_eq!(budget.usage(Resource::Host)?.resident_bytes, 0);
        Ok(())
    }

    #[test]
    fn nonempty_growth_accounts_overlap_preserves_data_and_supports_clear_and_shrink() -> Result<()>
    {
        // Usable ceiling = 80% of 30 = 24 B.
        // Initial 2 u32s = 8 B. Growing non-empty to 4 u32s (16 B) needs 8 + 16 = 24 B transient
        // peak, then settles at 16 B. Growing non-empty from 16 B to 20 B needs 16 + 20 = 36 B > 24 B.
        let budget = ResourceBudget::new("ws-overlap", [(Resource::Host, 30)]);
        let ws = Workspace::new(&budget).observed();
        let mut buf = ws.buffer::<u32>()?;
        buf.try_reserve_exact(2)?;
        buf.push(11)?;
        buf.push(22)?;
        assert_eq!(ws.capacity_growths(), 1);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 8);

        // Within approved capacity after clear(): zero extra growth or budget charge.
        buf.clear();
        assert_eq!(buf.capacity(), 2);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 8);
        buf.push(33)?;
        buf.push(44)?;
        assert_eq!(ws.capacity_growths(), 1);

        // Non-empty growth 2 -> 4 elements: transient peak = 8 + 16 = 24 B, settled = 16 B.
        buf.try_reserve_exact(2)?;
        buf.push(55)?;
        buf.push(66)?;
        assert_eq!(buf.as_slice(), &[33, 44, 55, 66]);
        assert_eq!(budget.usage(Resource::Host)?.peak_bytes, 24);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 16);

        // Non-empty growth 4 -> 5 elements fails (16 + 20 = 36 B > 24 B), preserving data & quota.
        assert!(matches!(
            buf.try_reserve_exact(1),
            Err(Error::BudgetExceeded {
                resource: Resource::Host,
                ..
            })
        ));
        assert_eq!(buf.as_slice(), &[33, 44, 55, 66]);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 16);

        // Truncate keeps capacity until shrink_to_fit actually releases memory.
        buf.truncate(1);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 16);
        buf.shrink_to_fit()?;
        assert_eq!(buf.as_slice(), &[33]);
        assert!(budget.usage(Resource::Host)?.reserved_bytes < 16);

        // If cleared first, growing to 6 elements (24 B) has zero live elements to copy and fits!
        buf.clear();
        buf.try_reserve_exact(6)?;
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 24);
        buf.release()?;
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn overflow_cancellation_early_return_reclaim_retry_and_concurrency() -> Result<()> {
        // 1. Integer overflow protection.
        let budget = ResourceBudget::new("ws-edge", [(Resource::Host, 1 << 20)]);
        let ws = Workspace::new(&budget);
        let mut buf = ws.buffer::<u64>()?;
        assert!(matches!(
            buf.try_reserve_exact(usize::MAX),
            Err(Error::InvalidArgument(_))
        ));
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);

        // 2. Cancellation before & during page-chunked initialization releases partial reservation.
        let cancel = CancellationToken::default();
        let ws_cancel = Workspace::with_cancellation(&budget, cancel.clone());
        cancel.cancel();
        assert!(matches!(
            ws_cancel.alloc_filled::<u32>(2048, 1),
            Err(Error::Cancelled)
        ));
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);

        // 3. Clean cache (idle IncomingCscIndex) reclaim retry succeeds when sufficient,
        // and exits boundedly without infinite retry when still insufficient.
        let edges: Vec<_> = (1..256u32).map(|u| (u - 1, u, 1.0)).collect();
        let csr = CsrGraph::from_edges(Some(256), &edges, true)?;
        let base = csr.estimated_heap_bytes();
        let csc_bytes = csr.incoming_csc_bytes()?;
        let reclaim_budget = ResourceBudget::new(
            "ws-reclaim",
            [(Resource::Host, ((base + csc_bytes) * 5).div_ceil(4))],
        );
        let csr = csr.retain_import_quota(reclaim_budget.reserve(&[(Resource::Host, base)])?)?;
        let csc = csr.incoming_csc()?;
        assert_eq!(
            reclaim_budget.usage(Resource::Host)?.reserved_bytes,
            base + csc_bytes
        );
        // Drop active Arc borrow so CSC becomes an idle evictable cache entry.
        drop(csc);
        assert!(csr.cached_incoming_csc().is_some());

        let ws_reclaim = Workspace::new(&reclaim_budget);
        // Requesting more than `csc_bytes` cannot fit even after eviction: leaves warm CSC intact!
        assert!(matches!(
            ws_reclaim.with_capacity::<u8>(csc_bytes + 64),
            Err(Error::BudgetExceeded { .. })
        ));
        assert!(csr.cached_incoming_csc().is_some());

        // Requesting `csc_bytes` triggers clean cache eviction once and succeeds!
        let reclaimed_buf = ws_reclaim.alloc_filled::<u8>(csc_bytes, 0xAB)?;
        assert!(csr.cached_incoming_csc().is_none());
        assert_eq!(reclaimed_buf.len(), csc_bytes);
        drop(reclaimed_buf);
        assert_eq!(reclaim_budget.usage(Resource::Host)?.reserved_bytes, base);
        drop(csr);
        assert_eq!(reclaim_budget.usage(Resource::Host)?.reserved_bytes, 0);

        // 4. Concurrent independent tasks competing on one shared budget.
        let shared = ResourceBudget::new("ws-concurrent", [(Resource::Host, 10_240)]);
        let workers = 4usize;
        let barrier = Barrier::new(workers);
        let admitted = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    let task_ws = Workspace::new(&shared);
                    barrier.wait();
                    let hold = task_ws.alloc_filled::<u32>(1024, 1);
                    if hold.is_ok() {
                        admitted.fetch_add(1, Ordering::Relaxed);
                    }
                    barrier.wait();
                    drop(hold);
                });
            }
        });
        // 8,192 B usable admits at most 2 concurrent 4,096 B buffers.
        assert_eq!(admitted.into_inner(), 2);
        assert_eq!(shared.usage(Resource::Host)?.peak_bytes, 8192);
        assert_eq!(shared.usage(Resource::Host)?.reserved_bytes, 0);
        Ok(())
    }
}
