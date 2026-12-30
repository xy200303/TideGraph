//! Job-local priority queue. Growth accounts for overlapping allocations
//! before replacing the old storage. The required size is always tried
//! separately from optional geometric growth.
use crate::{Error, Reservation, ResourceBudget, Result};
use std::{collections::BinaryHeap, sync::Arc};

pub struct PriorityQueue<T> {
    heap: BinaryHeap<T>,
    quota: Reservation,
}

fn overflow() -> Error {
    Error::InvalidArgument("priority queue capacity overflow".into())
}

impl<T: Ord> PriorityQueue<T> {
    pub fn new(budget: &Arc<ResourceBudget>) -> Result<Self> {
        Ok(Self {
            heap: BinaryHeap::new(),
            quota: budget.reserve(&[])?,
        })
    }

    pub fn spare(&self) -> usize {
        self.heap.capacity() - self.heap.len()
    }

    pub fn reserve(&mut self, extra: usize) -> Result<()> {
        if extra <= self.spare() {
            return Ok(());
        }
        let required = self.heap.len().checked_add(extra).ok_or_else(overflow)?;
        let old = self.heap.capacity();
        if old != 0 && self.heap.is_empty() {
            // No entries to copy. Release this allocation before requesting the next one.
            self.heap = BinaryHeap::new();
            self.quota.shrink_host_to(0)?;
        }
        let width = size_of::<T>();
        let heap = &mut self.heap;
        super::growth::reserve(
            &mut self.quota,
            width,
            required,
            old.saturating_mul(2),
            |target| {
                heap.try_reserve_exact(target - heap.len())?;
                Ok(heap.capacity())
            },
        )
    }

    pub fn len(&self) -> usize {
        self.heap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    pub fn clear(&mut self) {
        self.heap.clear();
    }

    /// A producer prepares enough slots before mutating distances.
    #[inline]
    pub fn push(&mut self, entry: T) -> Result<()> {
        if self.spare() == 0 {
            return Err(Error::Internal("priority queue slots exhausted".into()));
        }
        self.heap.push(entry);
        Ok(())
    }

    /// For irregular relaxations with no exact count in advance.
    #[inline]
    pub fn try_push(&mut self, entry: T) -> Result<()> {
        if self.spare() == 0 {
            self.reserve(1)?;
        }
        self.heap.push(entry);
        Ok(())
    }

    pub fn pop(&mut self) -> Option<T> {
        self.heap.pop()
    }

    pub fn peek(&self) -> Option<&T> {
        self.heap.peek()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Resource::Host;

    #[test]
    fn growth_keeps_live_entries_and_retries_exact_capacity() -> Result<()> {
        let budget = ResourceBudget::new("queue", [(Host, 29)]);
        let mut q = PriorityQueue::<u32>::new(&budget)?;
        q.reserve(2)?;
        q.push(3)?;
        q.push(1)?;
        assert!(matches!(q.reserve(2), Err(Error::BudgetExceeded { .. })));
        assert_eq!(q.peek(), Some(&3));
        assert_eq!(budget.usage(Host)?.reserved_bytes, 8);
        // At 80%, 20 bytes fit for two old and three new slots, but 24 do not.
        q.reserve(1)?;
        assert_eq!(budget.usage(Host)?.peak_bytes, 20);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 12);
        q.push(9)?;
        assert_eq!([q.pop(), q.pop(), q.pop()], [Some(9), Some(3), Some(1)]);
        q.reserve(5)?;
        assert_eq!(budget.usage(Host)?.reserved_bytes, 20);
        drop(q);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        Ok(())
    }
}
