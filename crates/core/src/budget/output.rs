//! A result follows its allocation, independently of the producing task and source graph.
use super::{Error, Reservation, Resident, Resource, ResourceBudget, Result};
use crate::Headroom;
use serde::Serialize;
use std::{
    ops::{Deref, DerefMut},
    sync::Arc,
};

/// Owned result rows. Borrow the slice to keep TG's host reservation, or
/// transfer the vector to caller-managed memory with `into_vec`.
#[derive(Debug, Serialize)]
#[serde(transparent)]
pub struct ResultBuffer<T> {
    values: Vec<T>,
    #[serde(skip)]
    _quota: Option<Resident>,
}

impl<T> Default for ResultBuffer<T> {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            _quota: None,
        }
    }
}

impl<T> ResultBuffer<T> {
    /// Detach the underlying `Vec<T>` as caller-managed memory and release TideGraph's
    /// `ResourceBudget` host reservation immediately without copying elements.
    pub fn into_vec(self) -> Vec<T> {
        self.values
    }
}

impl<T> Deref for ResultBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.values
    }
}

/// Keep the entire allocation charged until the consuming iterator is dropped.
pub struct ResultIntoIter<T> {
    values: std::vec::IntoIter<T>,
    _quota: Option<Resident>,
}

impl<T> Iterator for ResultIntoIter<T> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        self.values.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.values.size_hint()
    }
}
impl<T> ExactSizeIterator for ResultIntoIter<T> {}

impl<T> IntoIterator for ResultBuffer<T> {
    type Item = T;
    type IntoIter = ResultIntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        ResultIntoIter {
            values: self.values.into_iter(),
            _quota: self._quota,
        }
    }
}

impl<'a, T> IntoIterator for &'a ResultBuffer<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut ResultBuffer<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.values.iter_mut()
    }
}

impl<T> ResultBuffer<T> {
    pub(crate) fn with_owned_bytes(
        values: Vec<T>,
        quota: Reservation,
        bytes: usize,
    ) -> Result<Self> {
        if bytes < values.capacity() * size_of::<T>() {
            return Err(Error::Internal(
                "result capacity exceeds owned bytes".into(),
            ));
        }
        Ok(Self {
            values,
            _quota: if bytes == 0 {
                None
            } else {
                Some(quota.into_resident(bytes)?)
            },
        })
    }

    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    pub fn as_slice(&self) -> &[T] {
        &self.values
    }
}

impl<T: Copy> DerefMut for ResultBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

impl<T: PartialEq, R: AsRef<[T]>> PartialEq<R> for ResultBuffer<T> {
    fn eq(&self, other: &R) -> bool {
        self.as_slice() == other.as_ref()
    }
}

impl<T> AsRef<[T]> for ResultBuffer<T> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

macro_rules! numeric_column {
    ($native:ty, $array:ty) => {
        impl ResultBuffer<$native> {
            /// Transfer the allocation and its host grant to an immutable Arrow column.
            pub fn into_arrow(self) -> $array {
                use arrow_buffer::{Buffer, ScalarBuffer};
                use std::ptr::NonNull;
                let owner = Arc::new(self);
                let len = owner.len();
                let ptr = NonNull::from(owner.as_slice()).cast::<u8>();
                // SAFETY: the immutable slice stays aligned and live until the last
                // Arrow buffer, including any consumer slice, releases this Arc.
                let buffer = unsafe {
                    Buffer::from_custom_allocation(ptr, len * size_of::<$native>(), owner)
                };
                <$array>::new(ScalarBuffer::new(buffer, 0, len), None)
            }
        }
    };
}

numeric_column!(u8, arrow_array::UInt8Array);
numeric_column!(u32, arrow_array::UInt32Array);
numeric_column!(u64, arrow_array::UInt64Array);
numeric_column!(f32, arrow_array::Float32Array);
numeric_column!(f64, arrow_array::Float64Array);

impl ResourceBudget {
    /// Fixed-size projections are built while the input tuples are still live.
    /// Reserve before allocation, then move the same grant into the Arrow owner.
    pub fn allocate_output<T: Copy + Default>(
        self: &Arc<Self>,
        elements: usize,
    ) -> Result<ResultBuffer<T>> {
        crate::Workspace::new(self)
            .alloc_filled(elements, T::default())?
            .into_result()
    }

    /// Admit the capacity before allocating an independent fixed-width output.
    /// If the workspace already includes it, transfer that reservation instead.
    pub(crate) fn reserve_output<T: Copy>(
        self: &Arc<Self>,
        elements: usize,
    ) -> Result<Reservation> {
        let bytes = elements
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::InvalidArgument("result byte size overflow".into()))?;
        if bytes == 0 {
            return self.reserve(&[]);
        }
        self.reserve_measured(&[(Resource::Host, bytes)], Headroom::measure_host)
    }
    /// Adopt a foreign column at its actual capacity. TG-owned buffers
    /// transfer their grant directly instead of entering through this path.
    pub fn adopt_column<T: Copy>(
        self: &Arc<Self>,
        rows: usize,
        values: Vec<T>,
    ) -> Result<ResultBuffer<T>> {
        if values.len() != rows {
            return Err(Error::InvalidArgument(format!(
                "plugin returned the wrong node count: expected {rows}, got {}",
                values.len()
            )));
        }
        self.reserve_output::<T>(values.capacity())?
            .into_buffer(values)
    }
}

impl Reservation {
    /// Detach one output without returning quota still required by the producer.
    pub fn take_buffer<T: Copy>(&mut self, values: Vec<T>) -> Result<ResultBuffer<T>> {
        let bytes = values.capacity() * size_of::<T>();
        if bytes == 0 {
            return Ok(ResultBuffer::default());
        }
        self.split(Resource::Host, bytes)?.into_buffer(values)
    }

    /// Retain only the returned array. Drop scratch allocations before consuming their reservation.
    pub fn into_buffer<T: Copy>(self, values: Vec<T>) -> Result<ResultBuffer<T>> {
        let bytes = values.capacity() * size_of::<T>();
        ResultBuffer::with_owned_bytes(values, self, bytes)
    }
}

impl Resident {
    /// Transfer part of a resident workspace without briefly freeing or recharging it.
    /// No global counter changes. The producer keeps its scratch bytes until drop.
    pub fn take_buffer<T: Copy>(&mut self, values: Vec<T>) -> Result<ResultBuffer<T>> {
        let bytes = values.capacity() * size_of::<T>();
        self.bytes = self
            .bytes
            .checked_sub(bytes)
            .ok_or_else(|| Error::Internal("result exceeds resident workspace".into()))?;
        let quota = (bytes != 0).then(|| Resident {
            budget: self.budget.clone(),
            bytes,
        });
        Ok(ResultBuffer {
            values,
            _quota: quota,
        })
    }
}
