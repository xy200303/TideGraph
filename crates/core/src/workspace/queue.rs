//! FIFO / double-ended worklists. Pop reuses head slots without shifting the tail.
use crate::{Error, Reservation, ResourceBudget, Result};
use std::{collections::VecDeque, sync::Arc};

pub struct Queue<T> {
    data: VecDeque<T>,
    quota: Reservation,
}

impl<T> Queue<T> {
    pub(super) fn new(budget: &Arc<ResourceBudget>, capacity: usize) -> Result<Self> {
        let mut queue = Self {
            data: VecDeque::new(),
            quota: budget.reserve(&[])?,
        };
        queue.reserve(capacity)?;
        Ok(queue)
    }

    #[inline]
    pub fn reserve(&mut self, extra: usize) -> Result<()> {
        let data = &mut self.data;
        if data.capacity() - data.len() >= extra {
            return Ok(());
        }
        let required = data
            .len()
            .checked_add(extra)
            .ok_or_else(|| Error::InvalidArgument("queue capacity overflow".into()))?;
        super::growth::reserve(
            &mut self.quota,
            size_of::<T>(),
            required,
            data.capacity().saturating_mul(2),
            |n| {
                data.try_reserve_exact(n - data.len())?;
                Ok(data.capacity())
            },
        )
    }
    #[inline]
    pub fn push_front(&mut self, v: T) -> Result<()> {
        self.reserve(1)?;
        self.data.push_front(v);
        Ok(())
    }
    #[inline]
    pub fn push_back(&mut self, v: T) -> Result<()> {
        self.reserve(1)?;
        self.data.push_back(v);
        Ok(())
    }
    pub fn clear(&mut self) {
        self.data.clear();
    }
    pub fn front(&self) -> Option<&T> {
        self.data.front()
    }
    pub fn pop_front(&mut self) -> Option<T> {
        self.data.pop_front()
    }
    pub fn pop_back(&mut self) -> Option<T> {
        self.data.pop_back()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}
