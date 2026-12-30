//! Fixed columns covered by an enclosing transfer, batch or solver grant.
//! No second admission here. Use Workspace for independent or growing state.
//! Only the host allocator and the transfer owner need to know about Vec.
use crate::{Error, Result};

fn overflow() -> Error {
    Error::InvalidArgument("staging column capacity overflow".into())
}

/// Allocate the exact number of slots promised by the owner.
pub fn column<T>(len: usize) -> Result<Vec<T>> {
    if len
        .checked_mul(size_of::<T>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(overflow());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| Error::Runtime(format!("staging allocation failed: {e}")))?;
    if size_of::<T>() != 0 && out.capacity() != len {
        return Err(Error::Internal("staging column exceeded its grant".into()));
    }
    Ok(out)
}

pub fn filled<T: Copy>(len: usize, value: T) -> Result<Vec<T>> {
    let mut out = column(len)?;
    out.resize(len, value);
    Ok(out)
}

pub fn copy<T: Copy>(slice: &[T]) -> Result<Vec<T>> {
    let mut out = column(slice.len())?;
    out.extend_from_slice(slice);
    Ok(out)
}

/// Convert host columns in one pass, with no unbounded iterator growth.
pub fn map<T>(items: impl ExactSizeIterator<Item = T>) -> Result<Vec<T>> {
    let len = items.len();
    let mut out = column(len)?;
    for item in items {
        if out.len() == len {
            return Err(overflow());
        }
        out.push(item);
    }
    if out.len() != len {
        return Err(overflow());
    }
    Ok(out)
}
